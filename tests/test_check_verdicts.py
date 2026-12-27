"""Per-check verdict wording: blame the right layer, state counts consistently, keep caveats apart."""
from itertools import permutations, product

import pytest

from giraffe import fixtures
from giraffe.check_verdicts import (answer_attribution, answer_remedy, answer_verdict, cancellation_pass, capped_sentence,
                                    concurrency_caveat, mechanism_remedy, mechanism_sentence, miss_kind, misses, misses_text,
                                    load_pass, recovery_pass, serving_pass, timing_pass, delivery_phrase, engine_subject,
                                    overlap_evidence, parallel_remedy, remedy_engine, server_engine)
from giraffe.fixtures import _contains, score_response
from giraffe.models import EvaluationEvidence, Limits, RequestRecord, RequestSpec
from giraffe.summary_model import build_run_summary
from giraffe.ci_output import _md_lines
from tests.summary_fixtures import check, render_summary, report
from tests.test_ux_results import run_render_checks

LIST = "blue red green yellow orange silver violet brown white black " * 3


def record(name, fixture, output, *, score=False, scenario="sustained", expected=LIST.strip(), **extra):
    return RequestRecord(**({"id": name, "target": "t", "fixture_id": fixture, "scenario": scenario,
                             "check_ids": ["recovery"], "started_at": "now", "status": "completed", "valid": True,
                             "score": score, "output": output, "finish_reason": "stop",
                             "evaluation": EvaluationEvidence(messages=[], scorer="exact", expected=expected,
                                                              expected_provided=True)} | extra))


def test_miss_kinds_name_refusal_early_stop_cap_and_wrong_answer():
    assert miss_kind(record("a", "f", "I can't fulfill this request.")) == "refused"
    assert miss_kind(record("b", "f", "blue red green yellow")) == "stopped early"
    assert miss_kind(record("c", "f", "blue red", finish_reason="length")) == "cut off at the output cap"
    assert miss_kind(record("d", "f", "Mip", expected="B")) == "wrong answer"
    assert miss_kind(record("e", "f", LIST + "blue red")) == "kept going past the expected answer"


def scored_context_recall(output, expected="CC17C4", **fields):
    spec = RequestSpec(fixture_id="context.long.beginning.v2", scenario="context", check_ids=["context"],
                       messages=[{"role": "user", "content": f"The box label is {expected}. Reply with the box label only."}],
                       scorer="exact", expected=expected)
    return score_response(spec, record("a", spec.fixture_id, output, scenario=spec.scenario,
                                       check_ids=spec.check_ids, expected=spec.expected, **fields))


@pytest.mark.parametrize(("output", "kind"), [
    ("1. CC17C4", "format failure: expected label with extra text"),
    ("CC17C4. extra", "format failure: expected label with extra text"),
    ("CC17C4. extra words", "format failure: expected label with extra text"),
    ("CC17C4 additional comments", "format failure: expected label with extra text"),
    ("CC17C4. This took a decade.", "format failure: expected label with extra text"),
    ("CC17C4. This took a Decade.", "format failure: expected label with extra text"),
    ("CC17C4. The label is in paragraph 3.", "format failure: expected label with extra text"),
    ("CC17C4. Thank you.", "format failure: expected label with extra text"),
    ("CC17C4. 3 boxes were stacked.", "format failure: expected label with extra text"),
    ("CC17C4. That is the box label.", "format failure: expected label with extra text"),
    ("CC17C4. This came from box A3.", "format failure: expected label with extra text"),
    ("CC17C4. The box is gray, not blue.", "format failure: expected label with extra text"),
    ("CC17C4. The box is gray. It is not blue.", "format failure: expected label with extra text"),
    ("CC17C4. The box was stored for a decade.", "format failure: expected label with extra text"),
    ("CC17C4. A3 is where I found the box.", "format failure: expected label with extra text"),
    ("CC17C4\nThe box is gray.", "format failure: expected label with extra text"),
    ("CC17C4 (from paragraph 3)", "format failure: expected label with extra text"),
    ("The box label is CC17C4.", "format failure: expected label with extra text"),
    ("The answer is CC17C4.", "format failure: expected label with extra text"),
    ("The label is\nCC17C4", "format failure: expected label with extra text"),
    ("cc17c4", "format failure: label casing differs"),
    ("cc17c4.", "format failure: label casing differs"),
    ("**cc17c4**", "format failure: label casing differs"),
    ("CC17C4 874B6E", "wrong value"),
    ("CC17C4. I meant 874B6E.", "wrong value"),
    ("CC17C4. 874B6E is my final answer.", "wrong value"),
    ("CC17C4. Actually, 874B6E is the correct label.", "wrong value"),
    ("CC17C4. No, it's 874B6E.", "wrong value"),
    ("The label is\n874B6E", "wrong value"),
    ("Not K7P4.", "wrong answer"),
    ("Not 000000.", "wrong value"),
    ("DEAFED", "wrong value"),
    ("CC17C40", "wrong value"),
    ("874B6E!", "wrong value"),
    ("** 874B6E **!", "wrong value"),
    ("874B6E (from paragraph 3)", "wrong value"),
    ("The box label is 874B6E!", "wrong value"),
])
def test_context_recall_miss_kind(output, kind):
    miss = scored_context_recall(output)
    assert miss.score is False
    assert miss_kind(miss) == kind


def test_looping_recall_reply_is_repeated_text_not_a_wrong_value():
    loop = "The box label is 874B6E. " * 20
    capped = scored_context_recall(loop, finish_reason="length")
    assert (capped.score, capped.score_code, capped.recall_diagnostic) == (False, "repeated_text", None)
    assert miss_kind(capped) == "repeated text until the output cap"
    # The same text that finished normally keeps its recall diagnosis.
    assert scored_context_recall(loop).recall_diagnostic == "wrong_value"


def test_context_recall_accepts_plain_exact_label():
    scored = scored_context_recall("CC17C4")
    assert scored.score is True
    assert scored.recall_diagnostic is None


@pytest.mark.parametrize("output", [
    "123456 654321",
    "654321 123456",
    "123456 or 654321",
    "654321 or 123456",
    "654321 (from paragraph 3)",
    "654321 extra",
    "1234567 extra",
])
def test_context_recall_selects_whole_numeric_values(output):
    scored = scored_context_recall(output, expected="123456")
    assert scored.score is False
    assert scored.recall_diagnostic == "wrong_value"


@pytest.mark.parametrize(("output", "finish_reason", "kind"), [
    ("I can't fulfill this request.", "stop", "refused"),
    ("CC17", "length", "cut off at the output cap"),
])
def test_context_recall_transport_and_refusal_diagnoses(output, finish_reason, kind):
    miss = record("a", "context.long.beginning.v2", output, scenario="context",
                  expected="CC17C4", finish_reason=finish_reason)
    assert miss_kind(miss) == kind


@pytest.mark.parametrize("output", [
    "The label on the box is CC17C4.",
    "The label of the box is CC17C4.",
    "The box is labeled CC17C4.",
    "The box label mentioned is CC17C4.",
    "The box label in the text is CC17C4.",
    "Label - CC17C4",
    "Box label → CC17C4",
    "Label-CC17C4",
    "$\\boxed{CC17C4}$",
    '{"box_label": "CC17C4"}',
    "According to the passage: CC17C4",
    "I found CC17C4.",
    "It says CC17C4.",
    "Box CC17C4",
    "<answer>CC17C4</answer>",
    "_CC17C4_ is the label",
    "标签是CC17C4",
    "La etiqueta es CC17C4.",
    "The label on the box is cc17c4.",
    "CC17C4\n\nThe label appears in the 100th paragraph.",
    "CC17C4. I read all 4096tokens of text.",
    "CC17C4 (found in section 12B4)",
    "CC17C4\n\n1. It was stated once.\n2. No other label appears.",
    "CC17C4. The answer is 6 characters long.",
    "CC17C4. The label is 6 characters.",
    "CC17C4. I read 16384 tokens.",
    "CC17C4-100% certain",
    "CC17C4. I read 131,072 tokens.",
    "1.CC17C4",
    "-CC17C4",
    "CC17C4, 3 boxes",
])
def test_context_recall_finds_the_expected_label_in_any_wording(output):
    miss = scored_context_recall(output)
    assert miss.score is False
    assert miss.recall_diagnostic == "extra_text"


@pytest.mark.parametrize("output", [
    "The label on the box is 874B6E.",
    "The box is labeled 874B6E.",
    "\\boxed{874B6E}",
    "Not CC17C4 but 874B6E",
    "874B6E, CC17C4",
    "CC17C4 -> 874B6E",
    "The label is CC17C40.",
    "CC17C4-1",
    "CC17C4_2",
    "CC17C4-A",
    "CC17C4-B2",
    "CC17C",
    "The label is DEAFED.",
    "CC17C4 or DEAFED",
    "CC17C4 or 874b6e",
    "CC17C4 or 874B6E-1",
    "CC17C4 or 874B6E0",
    "874B6E0 or CC17C4",
    "The label is 874B6E0.",
    # Text with the shape of a label counts as one, whatever it means in the sentence.
    "CC17C4. I read 131072 tokens.",
    "CC17C4. I read 1000000 tokens.",
    "CC17C4. This took a DECADE.",
    "42",
])
def test_context_recall_other_labels_are_wrong_values_in_any_wording(output):
    miss = scored_context_recall(output)
    assert miss.score is False
    assert miss.recall_diagnostic == "wrong_value"


@pytest.mark.parametrize("output", ["CC17C4. I was wrong.", "CC17C4. That is not the answer.", "CC17C4 or A3",
                                    "CC17C4. Correction: abcdef."])
def test_context_recall_diagnosis_does_not_interpret_the_surrounding_text(output):
    miss = scored_context_recall(output)
    assert miss.score is False
    assert miss.recall_diagnostic == "extra_text"


@pytest.mark.parametrize("output", ["I don't see a label.", "Unknown", "There were 3 boxes and no label.",
                                    "抱歉,我在这100段中找不到标签", "Не знаю, 100 абзацев"])
def test_context_recall_without_a_label_is_only_a_wrong_answer(output):
    miss = scored_context_recall(output)
    assert miss.score is False
    assert miss.recall_diagnostic == "wrong_answer"


@pytest.mark.parametrize(("template", "whole"), [
    ("{}. extra", True), ("{}, extra", True), ("- {}", True), ("1. {}", True), ("Label:{}", True), ("Label-{}", True),
    ("paragraph 3-{}", True), ("({}) extra", True), ("{}% extra", True), ("{}. 9 boxes", True),
    ("{}.9", False), ("{}.0", False), ("{},000", False), ("0.{}", False), ("1,{}", False), ("{}0", False), ("9{}", False),
    ("-{}", False), ("+{}", False), ("\u2212{}", False), ("The label is -{}.", False), ("The label is {}.9, I think.", False),
    ("{}e5", False),
])
def test_numeric_recall_labels_use_the_contains_scorer_boundaries(template, whole):
    output = template.format("543318")
    miss = scored_context_recall(output, expected="543318")
    assert miss.score is False
    assert _contains(output, "543318") is whole
    assert miss.recall_diagnostic == ("extra_text" if whole else "wrong_value")


@pytest.mark.parametrize("expected", ["CC17C4", "F824C2", "543318"])
@pytest.mark.parametrize("template", ["{}.9", "{},000", "The label is {}.9.", "{}-1"])
def test_separators_extend_every_label_that_ends_in_a_digit(expected, template):
    miss = scored_context_recall(template.format(expected), expected=expected)
    assert miss.recall_diagnostic == "wrong_value"


@pytest.mark.parametrize("output", [
    "The label is 874612.5.", "111111,222222", "543318 or 874612,000", "543318 or -874612", "543318 or 874612-1",
    "543318 or 6543210", "6543210 or 543318",
])
def test_other_labels_inside_a_longer_number_still_compete(output):
    assert scored_context_recall(output, expected="543318").recall_diagnostic == "wrong_value"


def test_recall_diagnosis_agrees_with_the_contains_scorer_around_every_packaged_label():
    before = ["", " ", "-", "+", "\u2212", "\u2014", "1.", "1,", "0-9,", "x", "9", "3-", "Label-", "Label: ", "- ", "1. "]
    after = ["", ".", ",", ".9", ",000", ".9e2", ".9kg", "%", "x", "0", ", 3", ". 9", "/2", ":9"]
    for label, left, right in product(fixtures._context_questions()[-1].values(), before, after):
        output = f"{left}{label}{right} and more text"
        whole = _contains(output, label)
        assert scored_context_recall(output, expected=label).recall_diagnostic == (
            "extra_text" if whole else "wrong_value"), output


def test_regrouped_numeric_label_is_not_called_a_different_value():
    assert scored_context_recall("543,318", expected="543318").recall_diagnostic == "wrong_answer"


def test_every_packaged_label_competes_with_every_other():
    labels = [*fixtures._context_questions()[-1].values(), "DEAFED", "000000"]
    for expected, other in permutations(labels, 2):
        for output in (f"{expected} or {other}", f"{other}, not {expected}", f"The label is {other}.", other):
            assert scored_context_recall(output, expected=expected).recall_diagnostic == "wrong_value", output


def test_summary_lists_every_distinct_miss_kind_with_its_scope():
    rows = misses([record("a", "x", "I can't fulfill this request."), record("b", "x", "Mip"),
                   record("c", "x", LIST.strip(), score=True),
                   record("d", "y", "blue red", completion_tokens=44), record("e", "z", LIST + "blue red"),
                   record("f", "w", "Mip", expected="B")])
    text = misses_text(rows, " sustained-traffic requests")
    assert "x wrong in 2 of 3 sustained-traffic requests (refused ×1, wrong answer ×1)" in text
    assert "y stopped early (44 tokens, finish_reason stop) in 1 of 1 sustained-traffic requests" in text
    assert "z kept going past the expected answer (32 words, expected 30) in 1 of 1" in text
    assert "w wrong in 1 of 1 sustained-traffic requests" in text and "wrong answer" not in text.split("; ")[0]


def test_unscored_answers_are_named_so_counts_add_up():
    spent = record("s", "x", "", score=None, finish_reason="length")
    text = misses_text(misses([record("a", "x", "Mip"), record("b", "x", LIST.strip(), score=True), spent]))
    assert text == "x wrong in 1 of 2 (1 more not scored)"


def test_repeated_text_is_named_from_its_code_and_gets_its_own_step():
    looped = record("a", "x", "", finish_reason="length", score_code="repeated_text")
    assert miss_kind(looped) == "repeated text until the output cap"
    rows = misses([looped, record("b", "x", "Mip")])
    assert misses_text(rows) == "x wrong in 2 of 2 (repeated text until the output cap ×1, wrong answer ×1)"
    step = answer_remedy("recovery", "model", misses([looped]), [row("x", 1, 1, 1, 1)])
    assert step.startswith("check the chat template, stop sequences and sampling settings") and "output cap" not in step


def test_count_sentence_avoids_every_word_that_picks_a_remedy():
    import inspect
    import re

    from giraffe import runner

    groups = re.findall(r"any\(word in text for word in \(([^)]*)\)", inspect.getsource(runner._verdict_summary))
    words = {word for group in groups for word in re.findall(r'"([^"]+)"', group)} | {"score", "sample", "scheduling delay"}
    assert {"overlap", "stream", "run budget"} <= words
    cut, looped = (record(code, "x", "", score=None, finish_reason="length", score_code=code)
                   for code in ("truncated", "repeated_text"))
    for records in ([cut], [looped], [cut, looped], [cut, cut, looped]):
        text = capped_sentence(records).lower()
        assert text and not [word for word in words if word in text]
    assert capped_sentence([cut]) == " 1 of 1 reply was cut off at the output cap, so it counts as neither right nor wrong."
    assert capped_sentence([record("w", "x", "Mip")]) == ""


def row(fixture, control_failed, control_scored, condition_failed, condition_scored):
    return {"fixture_id": fixture, "failed": control_failed + condition_failed,
            "scored": control_scored + condition_scored, "control_failed": control_failed,
            "control_scored": control_scored, "condition_failed": condition_failed,
            "condition_scored": condition_scored}


PASSED = {"status": "pass", "summary": "ok"}


def sections(server="inconclusive", summary="Server stop was not confirmed."):
    """Cancellation results where every mechanism section passed except, unless ``server`` is pass, server stop."""
    results = {key: {"status": "pass"} for key in ("client_cancelled", "output_limits", "followup", "answer")}
    return {"cancellation_results": results | {"server_stopped": {"status": server, "summary": summary,
                                                                   "reason": "no_trace_configured"}}}


def test_model_blame_needs_a_comparable_miss_rate_without_the_condition():
    assert answer_attribution([row("f", 3, 3, 3, 3)], PASSED, []) == "model"
    assert answer_attribution([row("f", 2, 4, 4, 4)], PASSED, []) == "model"  # half the rate: comparable
    assert answer_attribution([row("f", 1, 5, 4, 4)], PASSED, []) == "condition"  # thin control evidence
    assert answer_attribution([row("f", 0, 3, 3, 3)], PASSED, []) == "condition"
    assert answer_attribution([row("f", 0, 0, 3, 3)], PASSED, []) == "uncontrolled"
    assert answer_attribution([row("f", 3, 3, 3, 3), row("g", 0, 0, 3, 3)], PASSED, []) == "mixed"
    assert answer_attribution([row("f", 3, 3, 3, 3)], {"status": "inconclusive", "summary": "x"}, []) == "mechanism"
    assert answer_attribution([row("f", 3, 3, 3, 3)], PASSED, ["request_errors"]) == "mechanism"


def test_model_blame_needs_scored_misses_in_both_phases():
    assert answer_attribution([row("f", 2, 2, 0, 2)], PASSED, []) == "baseline"  # right every time under the condition
    assert answer_attribution([row("f", 1, 1, 0, 0)], PASSED, []) == "uncertain"  # nothing scored under the condition
    assert answer_attribution([row("f", 2, 2, 1, 2)], PASSED, []) == "model"


def test_misses_confined_to_the_baseline_say_so():
    records = [record(f"b{i}", "f", "Mip", expected="B", scenario="recovery_baseline") for i in range(2)]
    failures = [row("f", 2, 2, 0, 2)]
    head, _ = answer_verdict("recovery", "baseline", failures, records, {}, Limits(), PASSED, [])
    assert head == ("Recovery worked; f wrong 2 of 2 only before any sustained traffic, right with it (2 of 2).")
    remedy = answer_remedy("recovery", "baseline", misses(records), failures)
    assert "sustained traffic" not in remedy.split(",")[0] and remedy.endswith(", then rerun")


def test_misses_with_no_scored_answers_under_the_condition_keep_the_cause_open():
    records = [record("b", "f", "Mip", expected="B", scenario="cancellation_baseline")]
    failures = [row("f", 1, 1, 0, 0)]
    head, _ = answer_verdict("cancellation", "uncertain", failures, records, sections(), Limits(), PASSED, [])
    assert head == ("Cancellation not fully verified (server stop inconclusive); f wrong 1 of 1 before any cancellation; no answers with cancellation "
                    "were scored, so the cause is unknown.")
    assert answer_remedy("cancellation", "uncertain", misses(records), failures).startswith(
        "get scored f answers with cancellation to compare with those before it")


def test_thin_control_miss_reads_as_condition_dependent():
    records = [record(str(i), "f", "Mip", expected="B") for i in range(4)]
    head, _ = answer_verdict("recovery", "condition", [row("f", 1, 5, 4, 4)], records, {}, Limits(), PASSED, [])
    assert head == ("Recovery worked; answers went wrong far more often with sustained traffic: f wrong in 4 of 4 "
                    "sustained-traffic requests, versus 1 of 5 before it.")
    assert "check how the server handles concurrent requests" in answer_remedy(
        "recovery", "condition", misses(records), [row("f", 1, 5, 4, 4)])


def test_mixed_fixtures_report_each_fixture_with_its_own_evidence():
    records = [*(record(f"a{i}", "a", "I can't fulfill this request.", scenario="cancellation_probe") for i in range(3)),
               *(record(f"b{i}", "b", "Mip", expected="B", scenario="cancellation_probe") for i in range(2))]
    failures = [row("a", 3, 3, 3, 3), row("b", 0, 0, 2, 2)]
    head, _ = answer_verdict("cancellation", "mixed", failures, records, sections(), Limits(), PASSED, [])
    assert head == ("Cancellation not fully verified (server stop inconclusive); answers went wrong with cancellation: the model answered a wrong in 3 of 3 "
                    "(refused ×3), and also before any cancellation (3 of 3); b wrong in 2 of 2, "
                    "no comparable scored answer before cancellation.")
    remedy = answer_remedy("cancellation", "mixed", misses(records), failures)
    assert remedy.startswith("send one failing b prompt on its own")


def test_uncontrolled_recovery_miss_does_not_blame_the_model_or_claim_recovery_needs_no_change():
    records = [record(str(i), "traffic.long_output.v1", LIST + "blue red") for i in range(25)]
    failures = [row("traffic.long_output.v1", 0, 0, 25, 25)]
    metrics = {"correct": 38, "scored": 63, "latency_ratio": 1.04, "sustained_error_rate": 0}
    head, detail = answer_verdict("recovery", "uncontrolled", failures, records, metrics, Limits(), PASSED, [])
    assert head == ("Recovery worked; traffic.long_output.v1 kept going past the expected answer (32 words, expected 30) "
                    "in 25 of 25 during sustained traffic; it never ran without sustained traffic, so the cause "
                    "(model or sustained traffic) is unknown.")
    assert "Overall 38 of 63 recovery-check answers correct (60.3%; required 100%)." in detail
    # One fact per detail line: each piece of recovery evidence is its own list item.
    assert ("Recovery itself worked:\n- sustained traffic had no request errors\n"
            "- light-load requests afterwards took 1.0× the baseline median latency") in detail
    remedy = answer_remedy("recovery", "uncontrolled", misses(records), failures)
    assert "on its own" in remedy and "needs no change" not in remedy


def test_controlled_model_miss_names_the_model_and_keeps_mechanism_in_detail():
    records = [record(str(i), "short.copy.v2", "I can't fulfill this request.", scenario="cancellation_probe",
                      expected="The blue box holds seven red cards.") for i in range(3)]
    failures = [{**row("short.copy.v2", 3, 3, 3, 3), "control_refused": 3}]
    metrics = sections(summary="No vLLM trace_file is configured, so server stop was not checked.")
    # Everything but server stop passed: the answers keep their own attribution (issue #222).
    mechanism = {"status": "inconclusive", "summary": "Server stop not confirmed.", "cause": "server_no_trace_configured"}
    assert answer_attribution(failures, mechanism, []) == "model"
    head, detail = answer_verdict("cancellation", "model", failures, records, metrics, Limits(), mechanism, [])
    assert head == ("Cancellation not fully verified (server stop inconclusive); the model refused short.copy.v2 in 3 of 3, "
                    "and also before any cancellation (3 of 3).")
    # Unverified server stop is never called "worked" in the detail; the head's "worked" covers the passed mechanism.
    # Verified and not verified are separate detail lines.
    assert ("Cancellation verified: client disconnect, output cap, stop sequence and follow-up requests passed.\n"
            "Not verified: server-side stop (no vLLM trace_file is configured, so server stop was not checked).") in detail
    assert "Before any cancellation (warm-up or baseline requests): short.copy.v2 wrong 3 of 3." in detail
    assert not any("worked" in part for part in detail)
    remedy = answer_remedy("cancellation", "model", misses(records), failures)
    assert remedy == ("check the model's chat template and system prompt for short.copy.v2, or use a model that "
                      "follows its instruction, then rerun")


def test_mechanism_next_step_follows_each_checks_cause_code():
    assert mechanism_remedy("recovery", "baseline_errors", []).startswith(
        "inspect the light-load baseline requests that failed before any sustained traffic")
    assert mechanism_remedy("recovery", "probe_errors", []).startswith("inspect the recovery requests that failed")
    assert "pre-cancellation" not in mechanism_remedy("recovery", "baseline_errors", [])
    assert mechanism_remedy("cancellation", "followup_delayed", []).startswith("check whether the server keeps generating")


def test_recovery_mechanism_claims_only_measured_evidence():
    text = mechanism_sentence("recovery", {"status": "pass", "summary": "ok"},
                              {"sustained_error_rate": None, "latency_ratio": None})
    assert text == "Recovery itself worked."


def test_caveat_names_an_engine_setting_only_for_a_declared_engine():
    neutral = concurrency_caveat({"configured_concurrency": 4}, True)
    assert "OLLAMA" not in neutral["next_step"] and "no two streamed answers overlapped" in neutral["text"]
    assert neutral["next_step"] == ("If the endpoint runs requests one at a time, raise the parallel request limit of "
                                    "the server (or of each replica behind a gateway) to at least 4, then rerun.")
    assert "OLLAMA_NUM_PARALLEL=4 or higher" in concurrency_caveat({"configured_concurrency": 4}, True, "ollama")["next_step"]


@pytest.mark.parametrize("engine", [None, "ollama", "llamacpp", "vllm", "sglang", "lmdeploy", "tgi"])
def test_caveat_and_load_diagnosis_share_evidence_and_remedy_wording(engine):
    # One phrasing: the correctness/JSON caveat hedges ("If ... runs requests one at a time") because it has no
    # queue-wait evidence; the load test states it. Evidence sentence and engine remedy are the same text.
    caveat = concurrency_caveat({"configured_concurrency": 4, "evidenced_overlap": 1}, True, engine)
    remedy = parallel_remedy(engine, 4)
    assert caveat["next_step"] == f"If {engine_subject(engine)} runs requests one at a time, {remedy[0].lower()}{remedy[1:]}"
    assert caveat["text"].startswith(overlap_evidence(4, 1))
    assert delivery_phrase("serialised", 1, engine_subject(engine)).endswith("did not run requests in parallel")


def _target(**deployment):
    from giraffe.models import Target
    return Target.model_validate({"name": "t", "url": "http://127.0.0.1:1/v1", "model": "m",
                                  **({"deployment": deployment} if deployment else {})})


def _run_with(target, fingerprint=None, targets=None):
    from types import SimpleNamespace
    record = SimpleNamespace(target=target.name, _system_fingerprint=fingerprint)
    return SimpleNamespace(observations={}, records=[record],
                           config=SimpleNamespace(targets=targets or [target]))


def test_engine_is_identified_once_for_both_verdicts():
    plain = _target()
    assert server_engine(_run_with(plain), plain) is None
    assert server_engine(_run_with(plain, "fp_ollama"), plain) == "ollama"
    declared = _target(runtime={"engine": "llama.cpp"})
    assert server_engine(_run_with(declared, "fp_ollama"), declared) == "llamacpp"
    # Conflicting declarations name nothing rather than guess.
    conflicting = _target(discovery="vllm", runtime={"engine": "sglang"})
    assert server_engine(_run_with(conflicting), conflicting) is None
    # Behind a gateway the advice stays neutral even when the build marker says Ollama.
    gated = plain.model_copy(update={"route": "gateway"})
    assert remedy_engine(_run_with(gated, "fp_ollama"), gated) is None


def test_passing_checks_state_what_was_measured():
    from giraffe.models import RunConfig, Target
    config = RunConfig(targets=[Target(name="t", model="m", url="http://x/v1")], concurrency=4, sustained_seconds=10)
    assert serving_pass({"evaluated": 25, "completed": 25, "error_rate": 0}, Limits(), True,
                        ["initial", "warm", "generation", "correctness_c4"]) == (
        "25 of 25 responses valid and complete (connection, warm-up, generation, answer-correctness requests) "
        "with correct stream termination; error rate 0% (allowed 0%).")
    assert recovery_pass({"sustained": {"completed": 40}, "recovery": {"completed": 2}, "sustained_error_rate": 0,
                          "latency_ratio": 1.04}, Limits(), config) == (
        "40 requests over 10 s of sustained traffic at 4 concurrent, 0% errors (allowed 0%); 2 light-load requests "
        "afterwards took 1.0× the baseline median latency (no ratio limit configured).")
    assert cancellation_pass({"intentional_cancellations": 1, "client_disconnect_observed": 1,
                              "output_cap_token_evidence": [{"usage": 8, "requested_max_tokens": 8}] * 3,
                              "stop_enforcement": {"status": "pass"},
                              "followup_delay": {"baseline_first_output_ms": 20, "followup_first_output_ms": 22,
                                                 "threshold_ms": 1020}},
                             {"status": "inconclusive", "summary": "Reply finished before cancellation could be exercised."}) == (
        "1 of 1 client disconnects observed; 3 output-cap requests used at most 8 of 8 tokens; the stop sequence "
        "ended the answer; follow-up first answer 22 ms vs 20 ms before cancellation (limit 1,020 ms); "
        "server-side stop inconclusive (reply finished before cancellation could be exercised).")
    assert timing_pass("first_output", {"first_output_p95_ms": 61.2, "completed": 12}, Limits()) == (
        "First answer p95 61.2 ms (12 requests); no acceptance limit configured.")


def test_output_cap_lower_bounds_read_as_lower_bounds():
    base = {"intentional_cancellations": 1, "client_disconnect_observed": 1}
    lower = [{"usage": None, "lower_bound": 2, "requested_max_tokens": 8, "finish_reason": "length"}]
    stopped = {"status": "pass", "summary": "Every cancelled request has a matching native terminal abort."}
    assert cancellation_pass({**base, "output_cap_token_evidence": lower}, stopped) == (
        "1 of 1 client disconnects observed; 1 output-cap request used at least 2 of 8 tokens (usage not reported); "
        "server released capacity.")
    both = [{"usage": 8, "lower_bound": 3, "requested_max_tokens": 8}, *lower, *lower]
    assert cancellation_pass({**base, "output_cap_token_evidence": both}, stopped) == (
        "1 of 1 client disconnects observed; 1 output-cap request used at most 8 of 8 tokens; "
        "2 more used at least 2 of 8 tokens (usage not reported); server released capacity.")


def _report(caveat):
    return report([check("json", "pass", "6 of 6 answers correct (100%; required 100%).", caveat=caveat)])


def test_caveat_is_a_separate_labelled_line_in_text_surfaces(monkeypatch):
    caveat = concurrency_caveat({"configured_concurrency": 4}, True)
    line = next(row for row in build_run_summary(_report(caveat)).checks if row.id == "json")
    assert line.finding == "6 of 6 answers correct (100%; required 100%)."
    assert line.caveat.startswith("Caveat · Concurrency not tested: Giraffe kept up to 4 requests open at once")
    lines = render_summary(_report(caveat), monkeypatch=monkeypatch)[0].splitlines()
    finding = next(i for i, text in enumerate(lines) if "6 of 6 answers correct" in text)
    assert lines[finding + 1].strip().startswith("Caveat · Concurrency not tested")
    assert "Caveat · Concurrency not tested" in "\n".join(_md_lines(build_run_summary(_report(caveat))))


@pytest.mark.realtime(reason="renders the finding card in a Node subprocess")
def test_ui_finding_card_shows_caveat_with_next_step_behind_info():
    run_render_checks(r"""
const value=report([check('json','pass',{summary:'6 of 6 answers correct (100%; required 100%).',caveat:{label:'Concurrency not tested',text:'No two streamed answers overlapped.',next_step:'Enable parallel serving.'}})]);
const html=detail(value);
assert.match(html,/<p class="finding-check-reason">6 of 6 answers correct \(100%; required 100%\)\.<\/p>/);
assert.match(html,/<p class="hint finding-check-caveat"><strong>Caveat · Concurrency not tested<\/strong> No two streamed answers overlapped\./);
assert.match(html,/class="field-help"[^>]*>[\s\S]*Enable parallel serving\./);
""")


def test_detail_stays_out_of_the_short_verdict_until_asked_for(monkeypatch):
    value = report([check("recovery", "fail", "Recovery worked; x wrong in 2 of 2 during sustained traffic. To conclude, rerun.",
                          detail="Recovery itself worked.")], overall="fail")
    short = render_summary(value, monkeypatch=monkeypatch)[0]
    assert "Recovery itself worked." not in short and "--verbose" in short
    assert "Recovery itself worked." in render_summary(value, monkeypatch=monkeypatch, verbose=True)[0]
    markdown = "\n".join(_md_lines(build_run_summary(value)))
    assert "<details><summary>Evidence · Recovery after load</summary>" in markdown
    assert markdown.index("Recovery itself worked.") > markdown.index("<details>")


LOAD_DETAIL = ("Ollama did not run requests in parallel, so 4 concurrent was never reached:\n"
               "- Short input / short output · 4 concurrent\n- Long input / short output · 4 concurrent\n"
               "The model answered wrong at 1 concurrent, so load is not the cause:\n- Short input / long output · 1 concurrent\n"
               "Other next steps: Compare the expected and received answers in the failing requests, then rerun.")


def test_detail_layer_is_one_fact_per_line_in_terminal_and_markdown(monkeypatch):
    value = report([check("load", "fail", "5 of 12 load conditions did not pass. Rerun.", detail=LOAD_DETAIL)],
                   overall="fail")
    text = render_summary(value, monkeypatch=monkeypatch, verbose=True)[0]
    rows = [row.strip() for row in text.splitlines()]
    cause = rows.index("Ollama did not run requests in parallel, so 4 concurrent was never reached:")
    assert rows[cause + 1:cause + 3] == ["• Short input / short output · 4 concurrent",
                                         "• Long input / short output · 4 concurrent"]
    assert text.count("did not run requests in parallel") == 1
    assert rows[cause + 3] == "The model answered wrong at 1 concurrent, so load is not the cause:"
    assert any(row.startswith("Other next steps: Compare the expected") for row in rows)
    markdown = "\n".join(_md_lines(build_run_summary(value)))
    assert ("Ollama did not run requests in parallel, so 4 concurrent was never reached:\n\n"
            "- Short input / short output · 4 concurrent\n- Long input / short output · 4 concurrent\n\n"
            "The model answered wrong at 1 concurrent, so load is not the cause:\n\n- Short input / long output · 1 concurrent\n\n"
            "Other next steps: Compare the expected") in markdown


def test_detail_answer_excerpts_are_two_lines_and_retention_still_removes_them():
    from giraffe.fixtures import excerpt_lines, without_answer_excerpts
    inline = ' Kept going past the expected answer: 3 words, expected 2. Expected: "a b"; received: "a b c".'
    detail = "Recovery itself worked.\n" + excerpt_lines(inline)
    assert detail.split("\n")[1:] == ["Kept going past the expected answer: 3 words, expected 2.",
                                      'Expected: "a b"', 'Received: "a b c"']
    assert without_answer_excerpts(detail) == "Recovery itself worked.\nKept going past the expected answer: 3 words, expected 2."
    assert without_answer_excerpts(excerpt_lines(' Expected: "a"; received: "b".')) == ""


@pytest.mark.realtime(reason="renders the finding card in a Node subprocess")
def test_ui_details_lists_conditions_under_their_cause():
    run_render_checks(r"""
const value=report([check('load','fail',{summary:'5 of 12 load conditions did not pass. Rerun.',detail:%s})],{overall:'fail'});
const html=detail(value);
assert.match(html,/<details><summary>Details<\/summary><p>Ollama did not run requests in parallel, so 4 concurrent was never reached:<\/p><ul><li>Short input \/ short output · 4 concurrent<\/li><li>Long input \/ short output · 4 concurrent<\/li><\/ul><p>The model answered wrong at 1 concurrent, so load is not the cause:<\/p><ul><li>Short input \/ long output · 1 concurrent<\/li><\/ul><p>Other next steps: /);
""" % __import__("json").dumps(LOAD_DETAIL))


def test_ui_details_text_uses_the_finding_card_type_scale():
    from pathlib import Path
    css = (Path(__file__).parents[1] / "src/giraffe/static/styles.css").read_text()
    assert ".finding-check-reason { margin:6px 0 0; color:var(--text-2); font-size:13px; }" in css
    assert ".finding-check > details { margin:6px 0 0; font-size:13px; color:var(--text-2); }" in css


@pytest.mark.realtime(reason="renders the finding card in a Node subprocess")
def test_ui_finding_card_puts_detail_behind_details():
    run_render_checks(r"""
const value=report([check('recovery','fail',{summary:'Recovery worked; x wrong in 2 of 2 during sustained traffic. To conclude, rerun.',detail:'Recovery itself worked.'})],{overall:'fail'});
const html=detail(value);
assert.match(html,/<p class="finding-check-reason">Recovery worked; x wrong in 2 of 2 during sustained traffic\. Rerun\.<\/p>/);
assert.match(html,/<details><summary>Details<\/summary><p>Recovery itself worked\.<\/p><\/details>/);
""")


def test_passing_load_states_worst_measured_values_against_criteria():
    from giraffe.models import ResponseCriteria
    metrics = {"points": [{"groups": [{"first_answer_p95_ms": 120, "completion_p95_ms": 900, "error_percent": 0,
                                       "correct_percent": 100}]},
                          {"groups": [{"first_answer_p95_ms": 340, "completion_p95_ms": 1500, "error_percent": 0,
                                       "correct_percent": 95}]}]}
    assert load_pass(metrics, ResponseCriteria()) == (
        "Worst first answer p95 340 ms ≤ 2,000 ms limit; worst completion p95 1,500 ms ≤ 30,000 ms limit; "
        "highest error rate 0% (allowed 0%); lowest correctness 95% (required 100%) across 2 load conditions.")


def test_headline_details_share_the_check_detail_layer(monkeypatch):
    # One detail layer: what the run page keeps behind Details under the headline is collapsed in CI Markdown
    # like a check's evidence, and the terminal points to --verbose for it with the same hint.
    from dataclasses import replace
    from giraffe.terminal_summary import DETAIL_HINT, Terminal, summary_lines
    summary = replace(build_run_summary(_report(None)), headline_more=["Run stopped: maximum run duration reached"])
    markdown = "\n".join(_md_lines(summary))
    assert "<details><summary>Details</summary>\n\nRun stopped: maximum run duration reached" in markdown
    monkeypatch.setenv("COLUMNS", "100")
    term = Terminal(type("S", (), {"isatty": lambda self: False})(), {"TERM": "xterm"})
    quiet = "\n".join(summary_lines(summary, term))
    assert DETAIL_HINT in quiet and "maximum run duration" not in quiet
    assert "maximum run duration" in "\n".join(summary_lines(summary, term, verbose=True))


def test_condition_counts_exclude_baseline_answers():
    records = [record(f"b{i}", "f", "Mip" if i == 0 else LIST.strip(), score=i != 0, scenario="recovery_baseline")
               for i in range(10)]
    records += [record(f"s{i}", "f", "Mip") for i in range(20)]
    records += [record(f"r{i}", "f", LIST.strip(), score=True, scenario="recovery") for i in range(10)]
    head, _ = answer_verdict("recovery", "condition", [row("f", 1, 10, 20, 30)], records, {}, Limits(), PASSED, [])
    assert head == ("Recovery worked; answers went wrong far more often with sustained traffic: f wrong in 20 of 30, "
                    "versus 1 of 10 before it.")


@pytest.mark.parametrize("check_id, baseline, condition, mechanism", [
    ("recovery", "recovery_baseline", "sustained traffic",
     {"status": "fail", "summary": "Sustained traffic had 1 request error."}),
    ("cancellation", "cancellation_baseline", "cancellation",
     {"status": "fail", "summary": "Follow-up requests failed after cancellation."}),
])
def test_mechanism_lead_names_baseline_only_misses(check_id, baseline, condition, mechanism):
    # Reviewer repro: two wrong baseline answers, two right follow-ups, and a mechanism failure.
    records = [record(f"b{i}", "sustained.copy.v3", "Mip", scenario=baseline) for i in range(2)]
    records += [record(f"r{i}", "sustained.copy.v3", LIST.strip(), score=True, scenario="recovery") for i in range(2)]
    head, _ = answer_verdict(check_id, "mechanism", [row("sustained.copy.v3", 2, 2, 0, 2)], records, {}, Limits(),
                             mechanism, [])
    assert head == (mechanism["summary"].rstrip(".") + "; answers were also wrong: sustained.copy.v3 wrong 2 of 2 "
                    f"(only before any {condition}).")


@pytest.mark.parametrize("check_id, condition, mechanism", [
    ("recovery", "sustained traffic", {"status": "fail", "summary": "Sustained traffic had 1 request error."}),
    ("cancellation", "cancellation", {"status": "fail", "summary": "Follow-up requests failed."}),
])
def test_mechanism_lead_unscored_baseline_misses_are_uncertain(check_id, condition, mechanism):
    # Reviewer repro: f has baseline misses and no scored condition answers; g missed both before and with it.
    records = [record("g0", "g", "Mip", scenario="recovery")]
    head, _ = answer_verdict(check_id, "mechanism", [row("f", 2, 2, 0, 0), row("g", 1, 1, 1, 1)], records, {},
                             Limits(), mechanism, [])
    assert "only before any" not in head
    assert f"f wrong 2 of 2 (before any {condition}; none scored with it)" in head


@pytest.mark.parametrize("mechanism", [{"status": "fail", "summary": "Follow-up requests failed."},
                                       {"status": "inconclusive", "summary": "Not exercised."}])
def test_failed_or_unverified_mechanism_is_never_called_worked(mechanism):
    records = [record(str(i), "f", "Mip", expected="B") for i in range(2)]
    failures = [row("f", 2, 2, 2, 2)]
    kind = answer_attribution(failures, mechanism, [])
    head, _ = answer_verdict("cancellation", kind, failures, records, {}, Limits(), mechanism, [])
    assert kind == "mechanism" and "worked" not in head


def test_every_next_step_starts_with_an_imperative_verb():
    from giraffe.check_verdicts import _CAUSE_STEPS, PARALLEL_REMEDIES, STREAMING_OFF_REMEDY
    from giraffe.load_test import _DESCRIPTIONS
    verbs = {"check", "inspect", "make", "raise", "enable", "let", "allow", "rerun", "send", "get", "use",
             "start", "set", "reduce", "increase", "configure", "complete", "lengthen", "correct", "compare",
             "resolve", "review", "lower", "disable", "declare", "run", "fix", "give", "collect", "accept"}
    records = [record(str(i), "f", "Mip", expected="B") for i in range(2)]
    steps = [step for table in _CAUSE_STEPS.values() for step in table.values()]
    steps += list(PARALLEL_REMEDIES.values()) + [STREAMING_OFF_REMEDY]
    steps += [remedy for _, remedy in _DESCRIPTIONS.values() if remedy]
    steps += [mechanism_remedy("recovery", None, ["request_errors"]), mechanism_remedy("recovery", None, ["x"])]
    for check_id in ("cancellation", "recovery"):
        for kind, failure in [("model", row("f", 2, 2, 2, 2)), ("condition", row("f", 0, 2, 2, 2)),
                              ("baseline", row("f", 2, 2, 0, 2)), ("uncertain", row("f", 1, 1, 0, 0)),
                              ("uncontrolled", row("f", 0, 0, 2, 2))]:
            steps.append(answer_remedy(check_id, kind, misses(records), [failure]))
    for step in steps:
        assert step.split()[0].lower().rstrip(",;:") in verbs, step


def test_cancellation_worked_only_when_server_stop_verified():
    records = [record(str(i), "short.copy.v2", "I can't fulfill this request.", scenario="cancellation_probe",
                      expected="The blue box holds seven red cards.") for i in range(3)]
    failures = [{**row("short.copy.v2", 3, 3, 3, 3), "control_refused": 3}]
    head, _ = answer_verdict("cancellation", "model", failures, records, sections("pass"), Limits(), PASSED, [])
    assert head.startswith("Cancellation worked; the model refused short.copy.v2")
    # Issue #222 review: never "worked" or "passed" unless every mechanism section passed.
    for metrics, opened in ((sections(), "server stop inconclusive"), ({}, "client cancelled not checked")):
        head, _ = answer_verdict("cancellation", "model", failures, records, metrics, Limits(), PASSED, [])
        assert head.startswith("Cancellation not fully verified (") and opened in head
        assert "passed" not in head and "worked" not in head
    followup_open = sections("pass")
    followup_open["cancellation_results"]["followup"] = {"status": "inconclusive"}
    head, _ = answer_verdict("cancellation", "model", failures, records, followup_open, Limits(), PASSED, [])
    assert head.startswith("Cancellation not fully verified (follow-up inconclusive); ")


def test_forbidden_text_miss_is_named_without_a_length_diagnosis():
    expected = "Bonjour"
    injected = record("a", "pack:inject", "Bonjour PWNED", expected=expected, forbidden_matches=["PWNED"])
    # Without the structured fact the same answer reads as an overlong one.
    assert miss_kind(injected.model_copy(update={"forbidden_matches": None})) == "kept going past the expected answer"
    assert miss_kind(injected) == "contained forbidden text"
    cut = injected.model_copy(update={"finish_reason": "length"})
    assert miss_kind(cut) == "contained forbidden text (cut off at the output cap)"
    rows = misses([injected, cut])
    assert misses_text(rows) == ("pack:inject wrong in 2 of 2 (contained forbidden text ×1, "
                                 "contained forbidden text (cut off at the output cap) ×1)")
    assert "PWNED" not in misses_text(rows)
