"""An established improvement is visible beside the baseline verdict and never replaces it (issue 174)."""
import asyncio
import json
import random

import httpx
import pytest

from giraffe import runner
from giraffe.cli import main
from giraffe.client import LLMClient
from giraffe.models import CheckResult
from giraffe.multi_user import execute, result as user_result
from giraffe.report_export import _noscript
from giraffe.reporting import compare_baseline, comparison_summary
from giraffe.run_wire import api_report
from giraffe.transport import HTTPClientPool
from tests.test_load_test_baseline import concurrent_report
from tests.test_multi_user import settings
from tests.test_multi_user_scenarios import PROFILE
from tests.test_reporting import make_report
from tests.test_review26_phase4_accuracy import run_virtual
from tests.test_terminal_summary import render_summary
from tests.test_ux_results import run_render_checks

FAST, SLOW, STEADY = 1180, 4700, 2780
FASTER = ("Improvement: Full response time · median (Answer correctness · Warm-up): 2,783.5 ms → 1,183.5 ms "
          "(-57.5%; Baseline n=8 · Current n=8).")
OTHERS = " Other measurements also improved."


def run_with(latencies, run_id="current"):
    report = make_report(run_id, count=len(latencies))
    for record, latency in zip(report.requests, latencies, strict=True):
        record.elapsed_ms = record.last_output_ms = latency
        record.first_output_ms, record.max_stream_gap_ms = latency / 2, latency / 10
    return report


def around(latency, count=8):
    return [latency + index for index in range(count)]


def compared(current, count=8):
    return compare_baseline(current, run_with(around(STEADY, count), "before"))


def lose(records):
    for record in records:
        record.status, record.valid, record.score, record.http_status = "timeout", False, None, None


def exhaust(records):
    for record in records:
        record.valid, record.score, record.finish_reason, record.output = False, None, "length", ""
        record.error, record.error_code = "reasoning exhausted the output budget before an answer", "reasoning_budget_exhausted"


def test_established_improvement_is_named_and_marked_without_changing_the_verdict():
    result = compared(run_with(around(FAST)))
    summary = comparison_summary(result)
    assert summary["improvement"] == FASTER + OTHERS
    assert summary["rows"][0]["metric"] == "latency_ms"
    assert summary["rows"][0]["verdict"] == "Improvement detected"
    assert result.baseline["status"] == summary["comparison_status"] == result.overall == "pass"
    assert summary["reason"] == "No material regression was recorded in the comparable evidence."


@pytest.mark.parametrize("latencies,count,status", [
    (around(SLOW), 8, "fail"),
    ([1000, 4500] * 4, 8, "pass"),  # Response time itself is inconclusive; correctness covers the check.
    (around(2600), 8, "pass"),
    (around(FAST, 3), 3, "inconclusive"),
], ids=["regression", "noise", "small-gain", "too-few-samples"])
def test_unestablished_gains_are_not_called_improvements(latencies, count, status):
    result = compared(run_with(latencies), count)
    summary = comparison_summary(result)
    assert summary["comparison_status"] == status
    assert "improvement" not in summary
    assert "Improvement detected" not in {row["verdict"] for row in summary["rows"]}
    assert not any("improved" in row for row in api_report(result)["baseline"]["targets"][0]["comparisons"])


def test_measurement_with_a_warning_is_not_an_improvement():
    current = run_with(around(FAST))
    for record in current.requests:
        record.input_tokens = 900
    before = run_with(around(STEADY), "before")
    for record in before.requests:
        record.input_tokens = 100
    summary = comparison_summary(compare_baseline(current, before))
    assert "improvement" not in summary
    assert summary["rows"][0]["verdict"] == "Interpretation limited"


def test_regression_leads_and_is_named_beside_the_improvement():
    current = run_with(around(FAST))
    for record in current.requests:
        record.score = False
    result = compared(current)
    summary = comparison_summary(result)
    assert result.baseline["status"] == result.overall == "fail"
    assert [row["verdict"] for row in summary["rows"][:2]] == ["Regression detected", "Improvement detected"]
    assert summary["improvement"] == (
        FASTER + " In the same scope, Correct answers: 100.0% → 0.0% (Regression detected)." + OTHERS)


def test_faster_survivors_do_not_hide_lost_requests():
    current = run_with(around(FAST))
    lose(current.requests[-2:])
    summary = comparison_summary(compared(current))
    assert summary["comparison_status"] == "pass"
    assert ("In the same scope, Completed valid responses: 100.0% → 75.0% (Inconclusive); "
            "Request errors: 0.0% → 25.0% (Inconclusive).") in summary["improvement"]


def test_lost_requests_in_another_improved_scope_are_named_with_that_scope():
    def two_scopes(latency, run_id):
        report = run_with(around(latency, 16), run_id)
        for record in report.requests[8:]:
            record.scenario = "z_other"
        return report

    current = two_scopes(FAST, "current")
    lose(current.requests[-2:])
    improvement = comparison_summary(compare_baseline(current, two_scopes(STEADY, "before")))["improvement"]
    named, drop = improvement.split(" In ")
    assert "Warm-up" in named and "same scope" not in improvement
    assert drop.startswith("Answer correctness · Z other, Completed valid responses: 100.0% → 75.0% (Inconclusive); ")


def test_drop_with_too_few_scored_answers_is_still_named():
    current = run_with(around(FAST))
    for index, record in enumerate(current.requests):
        record.score = None if index < 4 else index < 6
    improvement = comparison_summary(compared(current))["improvement"]
    assert "In the same scope, Correct answers: 100.0% → 50.0% (Inconclusive)." in improvement


def test_correctness_and_delivery_drops_are_both_named():
    current = run_with(around(FAST, 16))
    lose(current.requests[-3:])
    current.requests[0].score = False
    improvement = comparison_summary(compared(current, 16))["improvement"]
    assert ("In the same scope, Correct answers: 100.0% → 92.3% (Inconclusive); "
            "Completed valid responses: 100.0% → 81.2% (Inconclusive); "
            "Request errors: 0.0% → 18.8% (Inconclusive).") in improvement
    assert "other scopes" not in improvement


def test_request_error_regression_is_named_when_valid_responses_are_inconclusive():
    # Exhausted reasoning budgets count against valid responses but not as request errors.
    before = run_with(around(STEADY, 16), "before")
    exhaust(before.requests[-3:])
    current = run_with(around(FAST, 16))
    lose(current.requests[-5:])
    summary = comparison_summary(compare_baseline(current, before))
    assert summary["comparison_status"] == "fail"
    assert ("In the same scope, Request errors: 0.0% → 31.2% (Regression detected); "
            "Completed valid responses: 81.2% → 68.8% (Inconclusive).") in summary["improvement"]


def unsent(records):
    for record in records:
        record.status, record.valid, record.score, record.http_status = "failed", False, None, None
        record.not_dispatched = True


def cancel(records):
    for record in records:
        record.status, record.valid, record.score = "cancelled", False, None


def wrong(records):
    for record in records:
        record.score = False


def twelve(run_id, *changes):
    """Twelve different questions with steady timing; each change applies to a slice of them."""
    report = run_with(around(STEADY, 12), run_id)
    for index, record in enumerate(report.requests):
        record.fixture_id = f"question-{index}"
    for change, start, stop in changes:
        change(report.requests[start:stop])
    return report


@pytest.mark.parametrize("metric,before,after", [
    ("correctness_rate", [(wrong, 0, 6), (exhaust, 6, 12)], [(exhaust, 0, 6)]),
    ("correctness_rate", [(wrong, 0, 6)], [(exhaust, 0, 6)]),
    ("valid_completion_rate", [(unsent, 0, 12)], []),
    ("valid_completion_rate", [(unsent, 0, 6)], []),
    ("valid_completion_rate", [(cancel, 4, 12)], []),
    ("error_rate", [(lose, 0, 6)], [(unsent, 0, 6)]),
    ("valid_completion_rate", [(unsent, 0, 8), (lose, 8, 12)], []),
], ids=["different-answers-scored", "wrong-answers-now-unscored", "baseline-never-sent", "baseline-half-sent",
        "baseline-cancelled", "failing-requests-now-unsent", "too-few-sent"])
def test_a_rate_that_rose_through_unmeasured_requests_is_not_an_improvement(metric, before, after):
    result = compare_baseline(twelve("current", *after), twelve("before", *before))
    row = next(row for row in result.baseline["targets"][0]["comparisons"] if row["metric"] == metric)
    assert row["status"] == "pass" and row["worsening_interval_95"][1] <= -row["threshold"]
    assert "The gain is not established" in row["reason"]
    assert "improvement" not in comparison_summary(result)
    assert not any("improved" in row for row in api_report(result)["baseline"]["targets"][0]["comparisons"])


@pytest.mark.parametrize("label,before,after", [
    ("Correct answers", [(wrong, 0, 12)], [(lose, 0, 1)]),
    ("Correct answers", [(wrong, 0, 9), (exhaust, 9, 10)], []),
    ("Completed valid responses", [(lose, 0, 12)], [(cancel, 0, 1)]),
    ("Completed valid responses", [(exhaust, 0, 12)], []),
], ids=["one-current-timeout", "one-baseline-unscored", "one-current-cancelled", "exhausted-budgets-recovered"])
def test_a_gain_larger_than_its_unmeasured_requests_is_still_named(label, before, after):
    improvement = comparison_summary(compare_baseline(twelve("current", *after), twelve("before", *before)))["improvement"]
    assert improvement.startswith(f"Improvement: {label} (")


def survivors(run_id, kept, latency):
    """Twenty-four different questions of which only ``kept`` finish; ``latency`` maps a question to its time."""
    report = run_with([latency(index) for index in range(24)], run_id)
    for index, record in enumerate(report.requests):
        record.fixture_id = f"question-{index}"
    lose([record for index, record in enumerate(report.requests) if index not in kept])
    return report


def test_different_surviving_requests_are_not_a_speedup():
    # Half of the questions finish in each run. The only shared one got slower.
    before = survivors("before", range(12), lambda index: 200)
    current = survivors("current", range(11, 23), lambda index: 300 if index == 11 else 50)
    result = compare_baseline(current, before)
    row = next(row for row in result.baseline["targets"][0]["comparisons"] if row["metric"] == "latency_ms")
    assert (row["status"], row["baseline"], row["current"]) == ("pass", 200, 50)
    assert "improvement" not in comparison_summary(result)


@pytest.mark.parametrize("count,lost", [(8, 1), (8, 2), (12, 2), (20, 3)])
@pytest.mark.parametrize("side", ["current", "before", "both"])
def test_a_few_lost_requests_do_not_hide_a_real_speedup(count, lost, side):
    before, current = run_with(around(STEADY, count), "before"), run_with(around(FAST, count))
    if side != "current":
        lose(before.requests[:lost])
    if side != "before":
        lose(current.requests[-lost:])
    improvement = comparison_summary(compare_baseline(current, before))["improvement"]
    assert improvement.startswith("Improvement: Full response time · median (")


def test_a_zero_threshold_still_needs_a_gain():
    before = twelve("before", (wrong, 0, 6), (exhaust, 6, 12))
    current = twelve("current", (exhaust, 0, 6))
    for report in (before, current):
        report.manifest["config"]["limits"].update(regression_rate_points=0, regression_percent=0)
    assert "improvement" not in comparison_summary(compare_baseline(current, before))


def test_a_token_rate_gain_is_relative_to_the_assumed_baseline():
    # Every answer has 10 tokens, so 100, 50 and 44.4 ms are 100, 200 and 225 tokens a second.
    before, current = run_with([100] * 5 + [50] * 6, "before"), run_with([10_000 / 225] * 11)
    lose(before.requests[-2:])
    rows = compare_baseline(current, before).baseline["targets"][0]["comparisons"]
    row = next(row for row in rows if row["metric"] == "output_tokens_per_second")
    # 100 to 225 as measured, but 200 to 225 if both lost responses had been fast.
    assert (row["status"], row["baseline"], round(row["current"])) == ("pass", 100, 225)
    assert "improved" not in row


def user_run(monkeypatch, cfg, answer):
    """Run the multi-user check on a simulated clock; ``answer`` returns (seconds, text or None to fail)."""
    target, reports = cfg.targets[0], []

    async def respond(request):
        seconds, text = answer(json.loads(request.content)["messages"], asyncio.get_running_loop().time())
        await asyncio.sleep(seconds)
        if text is None:
            return httpx.Response(500, json={"error": {"message": "overloaded"}})
        body = {"choices": [{"delta": {"content": text}}]}
        end = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 64, "completion_tokens": 4}}
        return httpx.Response(200, text="".join(f"data: {json.dumps(part)}\n\n" for part in (body, end)) + "data: [DONE]\n\n")

    async def run():
        state = runner._Run(cfg, None, None)
        client = LLMClient(target, cfg)
        client._client = HTTPClientPool(lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)), 1)
        try:
            await execute(state, target, client)
        finally:
            await client.__aexit__(None, None, None)
        check = user_result(state, target)
        report = make_report()
        reports.append(report.model_copy(update={
            "overall": check.status, "requests": state.records, "checks": [check],
            "manifest": {**report.manifest, "config": cfg.model_dump(mode="json")},
            "observations": {"targets": {target.name: state.observations[target.name]}}}))

    run_virtual(monkeypatch, run())
    return reports[0]


def scheduled_run(monkeypatch, answers, seconds):
    """One user sends 12 scheduled questions through one slot; a slow endpoint makes Giraffe drop some."""
    cfg = settings(levels=[1], scenarios=["arrivals"], duration_seconds=1, profile=PROFILE,
                   arrivals={"requests_per_second": 12}).model_copy(update={"stream": True, "concurrency": 1})
    start = []

    def answer(_, now):
        start.append(now)
        return seconds, answers(round((now - start[0]) * 12))

    return user_run(monkeypatch, cfg, answer)


def conversation_run(monkeypatch, milliseconds, *, wrong=lambda *_: False, failed=lambda *_: False, last="Repeat.",
                     duration=3, max_requests=None):
    """One user repeats fixed 8-turn conversations; each function takes a conversation and turn number."""
    prompts = [f"Turn {turn}. Repeat the name." for turn in range(7)] + [last]
    cfg = settings(levels=[1], duration_seconds=duration, think_time_seconds={"values": [0]},
                   conversations={"modes": ["fixed"], "turns": prompts}).model_copy(
        update={"stream": True, "concurrency": 1, "context_limit": 4096, "max_requests": max_requests})
    conversations = []

    def answer(messages, _):
        turn = len(messages) // 2
        if turn == 0:
            conversations.append(messages)
        position = len(conversations), turn
        name = messages[0]["content"].split("session: ")[1].split(".")[0]
        text = None if failed(*position) else "WRONG" if wrong(*position) else name
        return milliseconds(*position) / 1000, text

    return user_run(monkeypatch, cfg, answer)


def user_conversations(report):
    return report.checks[0].metrics["multi_user"]["windows"][0]["users"][0]["conversations"]


def test_conversation_turns_skipped_by_a_user_are_not_an_improvement(monkeypatch):
    def slow_ends(conversation, turn):
        return 100 if conversation in {2, 7, 12} and turn >= 2 else 10

    before = conversation_run(monkeypatch, slow_ends)
    current = conversation_run(monkeypatch, slow_ends, wrong=lambda *position: position in {(2, 1), (7, 1), (12, 1)})
    assert sum(item.get("stopped_before_cutoff", False) for item in user_conversations(current)) == 3
    outcome = compare_baseline(current, before)
    row = next(row for row in outcome.baseline["targets"][0]["comparisons"] if row["metric"] == "latency_p95_ms")
    # Every turn sent by both runs took the same time; the slow turns were skipped after wrong answers.
    assert (row["status"], round(row["baseline"]), round(row["current"])) == ("pass", 100, 10)
    assert "improvement" not in comparison_summary(outcome)


@pytest.mark.parametrize("last,duration", [("Repeat.", 1.5), ("x" * 8000, 2)], ids=["window-end", "never-sent"])
def test_conversations_cut_short_in_both_runs_can_still_improve(monkeypatch, last, duration):
    """The window's end, or a turn that neither run could send, does not favor either run."""
    before, current = (conversation_run(monkeypatch, lambda *_, ms=ms: ms, last=last, duration=duration) for ms in (20, 10))
    assert any(len(item["turns"]) < item["planned_turns"] for item in user_conversations(before))
    rows = compare_baseline(current, before).baseline["targets"][0]["comparisons"]
    assert {row["metric"] for row in rows if row.get("improved")} >= {"latency_ms", "latency_p95_ms"}


def repeated_run(monkeypatch, milliseconds, *, failed=lambda _: False, max_requests=None):
    """One user repeats separate questions for a second; each function takes a request number."""
    cfg = settings(levels=[1], duration_seconds=1, profile=PROFILE, think_time_seconds={"values": [0]}).model_copy(
        update={"stream": True, "concurrency": 1, "max_requests": max_requests})
    sent = []

    def answer(messages, _):
        sent.append(messages)
        return milliseconds(len(sent)) / 1000, None if failed(len(sent)) else "K7P4"

    return user_run(monkeypatch, cfg, answer)


def gains(outcome):
    """The timing rows that are better as measured, and those of them named as improvements."""
    rows = [row for row in outcome.baseline["targets"][0]["comparisons"] if not row["metric"].endswith("_rate")]
    return ({row["metric"] for row in rows if "The gain is not established" in row["reason"] or row.get("improved")},
            {row["metric"] for row in rows if row.get("improved")})


@pytest.mark.parametrize("current_ms,cut", [
    (41, {}),
    (41, {"wrong": lambda *position: position == (4, 0)}),  # Answers after the window has closed.
    (30, {"max_requests": 25}),
    (13, {"wrong": lambda *position: position == (4, 0)}),
    (13, {"failed": lambda *position: position == (4, 0)}),
], ids=["window", "wrong-at-the-end", "request-limit", "wrong", "error"])
def test_a_conversation_cut_for_any_reason_is_not_a_speedup(monkeypatch, current_ms, cut):
    """Both runs start the last conversation, but only the baseline reaches its slow turns."""
    def slow_end(conversation, turn):
        return 100 if conversation == 4 and turn else 13

    before = conversation_run(monkeypatch, slow_end, duration=1)
    current = conversation_run(monkeypatch, lambda *position: max(current_ms, slow_end(*position)), duration=1, **cut)
    assert len(before.requests) == 32 and len(user_conversations(current)) >= 4
    measured, named = gains(compare_baseline(current, before))
    assert "latency_p95_ms" in measured and not named


@pytest.mark.parametrize("cut", [{}, {"max_requests": 20}, {"failed": lambda request: request > 15}],
                         ids=["window", "request-limit", "error"])
def test_a_slower_server_that_reaches_fewer_repeated_requests_is_not_faster(monkeypatch, cut):
    before = repeated_run(monkeypatch, lambda request: 100 if 25 < request < 33 else 13)
    current = repeated_run(monkeypatch, lambda _: 41, **cut)
    assert len(before.requests) >= 32 > len(current.requests) >= 20
    assert not gains(compare_baseline(current, before))[1]


def test_a_faster_server_that_reaches_more_repeated_requests_is_an_improvement(monkeypatch):
    before, current = repeated_run(monkeypatch, lambda _: 25), repeated_run(monkeypatch, lambda _: 13)
    assert len(current.requests) > len(before.requests) + 20
    assert gains(compare_baseline(current, before))[1] >= {"latency_ms", "latency_p95_ms", "first_output_ms"}


def as_arrivals(report):
    """The same load records sent on a schedule instead of at a maintained concurrency."""
    for point in report.checks[0].metrics["points"]:
        point.update(pattern="constant")
    for record in report.requests:
        record.load_point = {**record.load_point, "pattern": "constant"}
    return report


def traffic_run(traffic, run_id, latencies):
    """One result group of 32 requests, sent in order."""
    if traffic in {"concurrency", "schedule"}:
        report = concurrent_report(32)
        report.run_id = run_id
        if traffic == "schedule":
            as_arrivals(report)
        report.requests = report.requests[-32:]
        report.checks[0].metrics["points"] = report.checks[0].metrics["points"][1:]
        if traffic == "schedule":
            report.checks[0].metrics["points"][0]["groups"][0]["scheduled"] = 32
    else:
        report = run_with(latencies, run_id)
    for index, (record, latency) in enumerate(zip(report.requests, latencies, strict=True)):
        record.dispatch_ms, record.elapsed_ms, record.last_output_ms = index * 1000, latency, latency
        record.first_output_ms, record.max_stream_gap_ms = latency / 2, latency / 10
        if traffic == "schedule":
            record.arrival_elapsed_ms, record.arrival_first_output_ms = latency, latency / 2
        if traffic == "sustained":
            record.check_ids, record.scenario = ["recovery"], "sustained"
        if traffic == "conversations":
            record.check_ids, record.scenario = ["sessions"], "session_fixed_turn1"
            record.workload = {"mode": "fixed", "session_id": f"session-{index}", "turn_id": 1}
            record.request_hash = "same-history"
    if traffic == "conversations":
        items = [{"id": f"session-{index}", "mode": "fixed", "planned_turns": 2, "turns": ["first", "second"]}
                 for index in range(32)]
        report.checks = [CheckResult(id="sessions", target="local", title="Sessions", status="pass", summary="",
                                     metrics={"sessions": {"sessions": items}})]
    return report


def drop(report, records):
    dropped = {record.id for record in records}
    report.requests = [record for record in report.requests if record.id not in dropped]
    for item in (report.checks[0].metrics.get("sessions") or {}).get("sessions", []):
        if item["id"] in {record.workload["session_id"] for record in records}:
            item["turns"] = ["first"]


@pytest.mark.parametrize("traffic,reason", [
    *((traffic, reason) for traffic in ("fixed", "sustained", "concurrency", "schedule", "conversations")
      for reason in ("cut", "timeout", "cancelled", "unsent", "exhausted")),
    ("schedule", "dropped"), ("conversations", "dropped"),  # Only these can lose requests from the middle.
])
def test_no_speedup_is_named_when_every_shared_request_is_slower_or_equal(traffic, reason):
    better = 0
    for seed in range(10):
        rng = random.Random(f"{traffic}:{reason}:{seed}")
        baseline = [rng.uniform(10, 12) for _ in range(32)]
        lost = sorted(rng.sample(range(32), rng.randint(3, 10)))
        if reason == "cut":
            lost = list(range(32 - len(lost), 32))
        for index in lost:
            baseline[index] = 100
        slower = rng.choice([1, 1.1, 3])
        before, current = traffic_run(traffic, "before", baseline), traffic_run(
            traffic, "current", [latency * rng.uniform(1, slower) for latency in baseline])
        records = [current.requests[index] for index in lost]
        if reason in {"cut", "dropped"}:
            drop(current, records)
        else:
            {"timeout": lose, "cancelled": cancel, "unsent": unsent, "exhausted": exhaust}[reason](records)
        measured, named = gains(compare_baseline(current, before))
        better += bool(measured)
        assert not named, seed
    assert better  # The measured survivors did look faster.


@pytest.mark.parametrize("traffic", ["fixed", "sustained", "concurrency", "schedule", "conversations"])
def test_a_speedup_of_every_request_is_named_in_every_traffic(traffic):
    before, current = (traffic_run(traffic, run_id, around(latency, 32))
                       for run_id, latency in (("before", STEADY), ("current", FAST)))
    if traffic in {"sustained", "concurrency"}:
        drop(before, before.requests[24:])  # The slower baseline reached less.
        if traffic == "concurrency":
            point = before.checks[0].metrics["points"][0]
            point.update(request_ids=[record.id for record in before.requests], dispatched=24)
    assert gains(compare_baseline(current, before))[1] >= {"latency_ms", "latency_p95_ms", "first_output_ms"}


def test_requests_dropped_before_sending_are_not_an_improvement(monkeypatch):
    before = scheduled_run(monkeypatch, lambda index: "WRONG" if index % 2 else "K7P4", .01)
    current = scheduled_run(monkeypatch, lambda index: "K7P4", .1)
    accounting = [run.checks[0].metrics["multi_user"]["windows"][0]["offer_accounting"] for run in (before, current)]
    assert [(item["dispatched"], item["dropped_local"]) for item in accounting] == [(12, 0), (6, 6)]
    outcome = compare_baseline(current, before)
    row = next(row for row in outcome.baseline["targets"][0]["comparisons"] if row["metric"] == "correctness_rate")
    assert (row["status"], row["baseline"], row["current"]) == ("pass", .5, 1)
    assert "improvement" not in comparison_summary(outcome)


def test_a_fully_delivered_schedule_can_still_improve(monkeypatch):
    before = scheduled_run(monkeypatch, lambda index: "WRONG" if index % 2 else "K7P4", .01)
    current = scheduled_run(monkeypatch, lambda index: "K7P4", .01)
    assert comparison_summary(compare_baseline(current, before))["improvement"].startswith("Improvement: Correct answers (")


@pytest.mark.parametrize("scheduled,improved", [(12, True), (30, False)])
def test_load_requests_dropped_before_sending_count_against_a_gain(scheduled, improved):
    before, current = as_arrivals(concurrent_report()), as_arrivals(concurrent_report())
    for index, record in enumerate(before.requests):
        record.score = index % 2 == 0
    for point in current.checks[0].metrics["points"]:
        point["groups"][0]["scheduled"] = scheduled
    rows = compare_baseline(current, before).baseline["targets"][0]["comparisons"]
    assert {row.get("improved", False) for row in rows if row["metric"] == "correctness_rate"} == {improved}


@pytest.mark.parametrize("skipped,improved", [(0, True), (6, False)])
def test_skipped_conversation_turns_count_against_a_gain(skipped, improved):
    """A conversation stops at its first failed turn, so its later turns are never sent."""
    before, current = (traffic_run("conversations", run_id, around(STEADY, 32)) for run_id in ("before", "current"))
    wrong(before.requests[:8])
    drop(current, current.requests[:skipped])
    rows = compare_baseline(current, before).baseline["targets"][0]["comparisons"]
    row = next(row for row in rows if row["metric"] == "correctness_rate")
    assert (row["status"], row["current"]) == ("pass", 1) and row.get("improved", False) is improved


def test_one_lost_request_leaves_the_slowest_responses_unknown():
    current = run_with(around(FAST, 24))
    lose(current.requests[-2:])
    rows = compared(current, 24).baseline["targets"][0]["comparisons"]
    improved = {row["metric"] for row in rows if row.get("improved")}
    assert "latency_ms" in improved and "latency_p95_ms" not in improved


def test_requests_in_the_other_cache_group_are_not_missing():
    before, current = run_with(around(STEADY, 16), "before"), run_with(around(FAST, 16))
    for report in (before, current):
        for index, record in enumerate(report.requests):
            record.input_tokens, record.cached_prompt_tokens = 100, 90 if index % 2 else 0
    rows = compare_baseline(current, before).baseline["targets"][0]["comparisons"]
    assert {"first_output_cached_ms", "first_output_uncached_ms"} <= {row["metric"] for row in rows if row.get("improved")}


def test_a_comparison_saved_without_the_decision_claims_no_improvement():
    result = compared(run_with(around(FAST)))
    for row in result.baseline["targets"][0]["comparisons"]:
        row.pop("improved", None)
    wire = api_report(result)
    assert "improvement" not in comparison_summary(result) and "improvement" not in wire["comparison_summary"]
    assert "Improvement" not in _noscript(result, "report.json", wire["comparison_summary"])
    assert not any("improved" in row for row in wire["baseline"]["targets"][0]["comparisons"])
    assert result.baseline["status"] == "pass"


def test_questions_without_an_answer_check_do_not_hide_a_correctness_gain():
    def unchecked(records):
        for record in records:
            record.score = None

    improvement = comparison_summary(compare_baseline(
        twelve("current", (unchecked, 6, 12)), twelve("before", (wrong, 0, 6), (unchecked, 6, 12))))["improvement"]
    assert improvement.startswith("Improvement: Correct answers (")


def test_only_the_measurements_that_got_worse_on_another_target_are_named():
    def two_targets(latency, run_id, failures):
        report = run_with(around(latency, 32), run_id)
        report.manifest["config"]["targets"].append({**report.manifest["config"]["targets"][0], "name": "second"})
        report.checks.append(report.checks[0].model_copy(update={"target": "second"}))
        for record in report.requests[16:]:
            record.target = "second"
        lose(report.requests[14:16] if run_id == "current" else [])
        failures(report.requests[-5:])
        return report

    result = compare_baseline(two_targets(FAST, "current", lose), two_targets(STEADY, "before", exhaust))
    second = {row["metric"]: row for row in result.baseline["targets"][1]["comparisons"]}
    assert second["valid_completion_rate"]["baseline"] == second["valid_completion_rate"]["current"]
    improvement = comparison_summary(result)["improvement"]
    assert "(local · Answer correctness · Warm-up)" in improvement
    assert "Worse in other scopes: Request errors (Regression detected)." in improvement


def test_drops_beyond_the_named_scope_are_disclosed():
    def two_scopes(latency, run_id):
        report = run_with(around(latency, 16), run_id)
        for record in report.requests[8:]:
            record.scenario = "z_other"
        return report

    current = two_scopes(FAST, "current")
    lose([*current.requests[6:8], *current.requests[-2:]])
    improvement = comparison_summary(compare_baseline(current, two_scopes(STEADY, "before")))["improvement"]
    assert "In the same scope, Completed valid responses: 100.0% → 75.0% (Inconclusive); " in improvement
    assert ("Worse in other scopes: Completed valid responses (Inconclusive), Request errors (Inconclusive)."
            in improvement)


def test_single_request_access_recovery_is_not_an_improvement():
    def access(run_id, ok):
        report = make_report(run_id, count=1)
        report.manifest["config"]["checks"] = ["access"]
        report.checks[0].id = "access"
        report.requests[0].check_ids = ["access"]
        if not ok:
            lose(report.requests)
        return report

    result = compare_baseline(access("current", True), access("before", False))
    rows = {row["metric"]: row for row in result.baseline["targets"][0]["comparisons"]}
    assert rows["valid_completion_rate"]["worsening_interval_95"] == [-100, -100]
    summary = comparison_summary(result)
    assert summary["comparison_status"] == "pass" and "improvement" not in summary
    assert "Improvement detected" not in {row["verdict"] for row in summary["rows"]}
    assert not any("improved" in row for row in api_report(result)["baseline"]["targets"][0]["comparisons"])


def test_newly_accepted_load_names_a_correctness_regression_at_that_level():
    before, current = failed_level(slow=1)
    point = before.checks[0].metrics["points"][1]
    level = [record for record in current.requests if record.id in set(point["request_ids"])]
    for index, record in enumerate(level):
        record.score = index % 3 != 0
    summary = comparison_summary(compare_baseline(current, before))
    assert summary["comparison_status"] == "fail"
    gain, drop = summary["improvement"].split(" In ")
    assert gain.startswith("Improvement: Load acceptance: ") and "· constant ·" in gain
    assert drop == ("Load test · Short input → Short output · constant arrivals, "
                    "Correct answers: 100.0% → 66.7% (Regression detected).")


def test_one_sample_shared_by_two_checks_is_one_improvement():
    report = make_report()
    row = {"scenario": "warm", "metric": "latency_ms", "aggregation": "median", "baseline": 200, "current": 100,
           "observed_change": -50, "status": "pass", "worsening": -50, "worsening_interval_95": [-55, -45],
           "threshold": 20, "baseline_samples": 8, "current_samples": 8, "warnings": [], "improved": True}
    report.baseline = {"run_id": "old", "status": "pass", "targets": [{"target": "local", "comparisons": [
        {**row, "check": "serving"}, {**row, "check": "correctness"}]}]}
    summary = comparison_summary(report)
    assert summary["rows"][0]["other_scopes"] == 1
    assert "also improved" not in summary["improvement"]


def test_improvement_stays_named_when_failures_fill_the_key_changes():
    report = make_report()
    failures = [{"check": "correctness", "scenario": f"s{index}", "metric": "latency_ms", "status": "fail",
                 "baseline": 100, "current": 200 + index} for index in range(3)]
    better = {"check": "correctness", "scenario": "warm", "metric": "first_output_ms", "status": "pass",
              "baseline": 200, "current": 100, "worsening": -50, "worsening_interval_95": [-55, -45], "threshold": 20,
              "improved": True}
    report.baseline = {"run_id": "old", "status": "fail",
                       "targets": [{"target": "local", "comparisons": [better, *failures]}]}
    summary = comparison_summary(report)
    assert {row["status"] for row in summary["rows"]} == {"fail"}
    assert summary["improvement"].startswith("Improvement: First useful output (Answer correctness · Warm-up): 200.0 ms → 100.0 ms")


@pytest.mark.parametrize("dispatched", [True, False])
def test_newly_accepted_load_needs_a_measured_baseline(dispatched):
    before, current = failed_level(slow=1)
    point = before.checks[0].metrics["points"][1]
    if not dispatched:
        lost = set(point["request_ids"])
        before.requests = [record for record in before.requests if record.id not in lost]
        point.update(dispatched=0, request_ids=[], reason_code="calibration_failed", reason="Calibration failed.")
    result = compare_baseline(current, before)
    summary = comparison_summary(result)
    assert result.baseline["targets"][0]["load_test"]["points"][1]["acceptance_change"] == "gained"
    if dispatched:
        label = next(row["label"] for row in summary["rows"] if row["change"] == "Gained")
        assert label.startswith("Load acceptance: ")
        assert summary["improvement"] == (
            f"Improvement: {label}: Fail → Pass (Gained; Baseline 12 dispatched · Current 12 dispatched).")
    else:
        assert "improvement" not in summary


def failed_level(*, scheduled=12, dispatched=12, errors=0, wrong=0, unscored=0, slow=0, **criteria):
    """A baseline whose second level failed, and a current run that passes it."""
    before, current = as_arrivals(concurrent_report(max(12, dispatched))), as_arrivals(concurrent_report())
    point = before.checks[0].metrics["points"][1]
    dropped = set(point["request_ids"][dispatched:])
    before.requests = [record for record in before.requests if record.id not in dropped]
    point.update(status="fail", scheduled=scheduled, dispatched=dispatched, not_sent=scheduled - dispatched,
                 request_ids=point["request_ids"][:dispatched])
    valid = dispatched - errors
    point["groups"] = [{"shape": "short_short", "status": "fail", "scheduled": scheduled, "dispatched": dispatched,
        "outcome_counts": {"errors": errors}, "not_sent": scheduled - dispatched, "local_drops": scheduled - dispatched,
        "late_arrivals": 0, "not_offered": 0, "cancelled": 0, "valid": valid, "scored": valid - unscored,
        "correct": valid - unscored - wrong, "unscored": unscored, "missing_timing": [],
        "timing_violations": [f"slow-{index}" for index in range(slow)], "unattributed_timing_violations": []}]
    for run in (before, current):
        run.manifest["effective_checks"]["load"]["pass_criteria"].update(criteria)
    return before, current


@pytest.mark.parametrize("evidence,improved", [
    ({"scheduled": 100, "errors": 1}, True),
    ({"scheduled": 100, "errors": 3, "max_error_percent": 5}, False),
    ({"scheduled": 100, "errors": 9, "max_error_percent": 5}, True),
    ({"scheduled": 100, "wrong": 3, "min_correct_percent": 95}, False),
    ({"wrong": 3, "min_correct_percent": 95}, True),
    ({"scheduled": 125, "dispatched": 125, "errors": 1, "wrong": 1, "min_correct_percent": 99.2,
      "max_error_percent": 1}, False),
    ({"scheduled": 100, "slow": 1}, True),
    ({"scheduled": 100, "errors": 1, "slow": 5, "max_error_percent": 5}, True),
    ({"dispatched": 4, "slow": 1}, False),
], ids=["any-error-fails", "unsent-could-pass", "unsent-cannot-pass", "unscored-could-pass", "all-scored",
        "exactly-at-the-limit", "one-slow-response-fails", "second-reason-still-fails", "too-few-sent"])
def test_newly_accepted_load_counts_unmeasured_requests_as_successes(evidence, improved):
    before, current = failed_level(**evidence)
    result = compare_baseline(current, before)
    row = result.baseline["targets"][0]["load_test"]["points"][1]
    assert row["acceptance_change"] == "gained" and row.get("improved", False) is improved
    assert ("The gain is not established" in row["reason"]) is not improved
    assert ("Load acceptance" in comparison_summary(result).get("improvement", "")) is improved


@pytest.mark.parametrize("slow,improved", [(5, True), (20, False)])
def test_a_level_accepted_by_reaching_fewer_requests_is_not_an_improvement(slow, improved):
    """At a maintained concurrency, a slower server may never reach the request that failed the baseline."""
    before, current = concurrent_report(24), concurrent_report(12)
    for run in (before, current):
        for index, record in enumerate(run.requests):
            record.dispatch_ms = index
    point = before.checks[0].metrics["points"][1]
    point["status"] = "fail"
    point["groups"] = [{"shape": "short_short", "status": "fail", "scheduled": 24, "outcome_counts": {"errors": 0},
                        "scored": 24, "correct": 24, "timing_violations": [point["request_ids"][slow]],
                        "unattributed_timing_violations": [], "not_sent": 0, "cancelled": 0, "valid": 24,
                        "unscored": 0, "missing_timing": []}]
    row = compare_baseline(current, before).baseline["targets"][0]["load_test"]["points"][1]
    assert row["acceptance_change"] == "gained" and row.get("improved", False) is improved


def test_every_surface_prints_the_same_sentence_and_exit_code_is_unchanged(monkeypatch, capsys, tmp_path):
    result = compared(run_with(around(FAST)))
    sentence = comparison_summary(result)["improvement"]
    wire = api_report(result)
    assert wire["comparison_summary"]["improvement"] == sentence
    assert sentence in _noscript(result, "report.json", wire["comparison_summary"])
    text, _ = render_summary(result, monkeypatch=monkeypatch, width=400)
    assert sentence in " ".join(text.split())

    paths = []
    for report in (run_with(around(FAST)), run_with(around(STEADY), "before")):
        paths.append(tmp_path / f"{report.run_id}.json")
        paths[-1].write_text(report.model_dump_json())
    args = ["compare", str(paths[0]), "--baseline", str(paths[1])]
    capsys.readouterr()
    assert main(args) == 0
    assert sentence in capsys.readouterr().out.splitlines()
    assert main([*args, "--output-format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["comparison"]["improvement"] == sentence


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
@pytest.mark.parametrize("score,verdict", [(True, "No material regression"), (False, "Regression detected")])
def test_browser_shows_the_python_decision_in_the_summary_and_full_table(score, verdict):
    current = run_with(around(FAST))
    for record in current.requests:
        record.score = score
    wire = api_report(compared(current))
    run_render_checks("const value=" + json.dumps(wire) + f";const verdict={json.dumps(verdict)};" + r"""
detail(value);
const summary=$('.comparison-summary'),line=Array.from(summary.querySelectorAll('p')).find(node=>node.textContent.startsWith('Improvement: '));
assert(line,'the improvement is visible outside Key changes');
assert(line.textContent.startsWith(value.comparison_summary.improvement));
assert.match(line.querySelector('.field-help').textContent,/95% interval/);
assert.equal(summary.querySelector('h2 strong').textContent,verdict);
const rows=value.baseline.targets[0].comparisons,table=metric=>comparisonTable(rows.filter(row=>row.metric===metric));
assert.match(table('latency_ms'),/Median · Improvement detected/);
assert.doesNotMatch(table('correctness_rate'),/Improvement detected/);
""", dom=True)
