"""Load-test diagnosis when requested concurrency is not reached (verdict UX stream C)."""
import asyncio
import uuid
from collections import Counter
from types import SimpleNamespace

import pytest

import tests.test_concurrent_load as base
from giraffe import load_test
from giraffe.models import RequestRecord, RunConfig
from giraffe.runner import _Run
from tests.test_concurrent_load import configuration, perform, run_load_virtual


class QueueServer:
    """Fake endpoint whose timing starts at dispatch, so queue wait shows in first-answer time.

    ``slots``: requests served at once (None = unlimited). ``chunks``: streamed answer reads.
    """

    def __init__(self, *, slots=None, chunks=6, fingerprint=None):
        self.slots = asyncio.Semaphore(slots) if slots else None
        self.chunks, self.fingerprint = chunks, fingerprint

    async def execute(self, spec, first_output_event=None):
        record = RequestRecord(
            id=uuid.uuid4().hex, target="local", fixture_id=spec.fixture_id, scenario=spec.scenario,
            check_ids=spec.check_ids, started_at="now", status="completed", valid=True,
            input_chars=spec.input_chars, requested_max_tokens=spec.max_tokens, stream=spec.stream,
            input_tokens=round(spec.input_chars / 4), output="K7P4", completion_tokens=spec.max_tokens,
            output_tokens=spec.max_tokens, finish_reason="stop", response_body_bytes=10)
        record._system_fingerprint = self.fingerprint
        if spec.scenario.startswith("load_calibration_"):
            return record
        start = base.time.monotonic()
        record._timing_started_monotonic = start

        def now_ms():
            return (base.time.monotonic() - start) * 1000

        async def serve():
            await asyncio.sleep(.002)
            record.first_output_ms = now_ms()
            if first_output_event is not None:
                first_output_event.set()
                getattr(first_output_event, "on_answer_chunk", lambda: None)()
            for _ in range(self.chunks - 1):
                await asyncio.sleep(.005)
                getattr(first_output_event, "on_answer_chunk", lambda: None)()
            record.last_output_ms = now_ms()
            await asyncio.sleep(.0005)
            record.elapsed_ms = record.stream_end_ms = now_ms()
            record.answer_chunks = record.answer_reads = self.chunks
            record.max_stream_gap_ms = 5

        if self.slots is None:
            await serve()
        else:
            async with self.slots:
                await serve()
        return record


def _levels(*levels):
    return configuration(load={"schedule": {"levels": list(levels or (1, 4))}})


def _concurrent(check, level):
    return next(p for p in check.metrics["points"] if p["pattern"] == "concurrent" and p["level"] == level)


def _run(monkeypatch, config, server):
    out = {}

    async def body():
        _, out["check"], _, _ = await perform(config, server)

    run_load_virtual(monkeypatch, body())
    return out["check"]


def test_serialising_server_is_diagnosed_with_queue_evidence(monkeypatch):
    check = _run(monkeypatch, _levels(), QueueServer(slots=1))
    four = _concurrent(check, 4)
    evidence = four["delivery_evidence"]
    assert four["reason_code"] == "load_not_delivered" and four["delivery_cause"] == "serialised"
    assert four["server_evidenced_concurrency"] == 1
    # Queue position: first answers at 4 concurrent wait behind ~3 requests.
    assert evidence["first_answer_p50_ms"] > evidence["baseline_first_answer_p50_ms"] + evidence["baseline_completion_p50_ms"]
    assert four["reason"].startswith("The endpoint did not run requests in parallel: Giraffe kept up to 4 requests open at once, "
                                  "but no two streamed answers overlapped")
    # Engine unknown: neutral subject, no claim about which layer limits it.
    assert check.summary == (
        "1 of 2 load conditions unfinished: the endpoint did not run requests in parallel, so 4 concurrent was "
        "never reached (Giraffe cannot tell whether a gateway or the server limits it). Raise the parallel request "
        "limit of the server (or of each replica behind a gateway) to at least 4, then rerun.")
    assert check.detail == ("The endpoint did not run requests in parallel, so 4 concurrent was never reached "
                            "(Giraffe cannot tell whether a gateway or the server limits it):\n"
                            "- Short input / short output · 4 concurrent")
    assert "Ollama" not in check.summary and "Lengthen" not in check.summary


def test_detected_ollama_gets_ollama_setting(monkeypatch):
    check = _run(monkeypatch, _levels(), QueueServer(slots=1, fingerprint="fp_ollama"))
    assert "Ollama did not run requests in parallel, so 4 concurrent was never reached." in check.summary
    assert "Giraffe cannot tell" not in check.summary
    assert "Set OLLAMA_NUM_PARALLEL=4 or higher where Ollama runs" in check.summary


def test_two_slot_server_is_server_limited(monkeypatch):
    check = _run(monkeypatch, _levels(), QueueServer(slots=2))
    four = _concurrent(check, 4)
    assert four["delivery_cause"] == "server_limited" and four["server_evidenced_concurrency"] == 2
    assert "the endpoint ran at most 2 requests at once" in check.summary
    assert "or lower load_test.patterns.concurrent.levels to 2" in check.summary


def test_overlapping_server_is_not_diagnosed(monkeypatch):
    check = _run(monkeypatch, _levels(), QueueServer(fingerprint="fp_ollama"))
    four = _concurrent(check, 4)
    assert four["load_qualified"] and four["server_evidenced_concurrency"] == 4
    assert four["delivery_cause"] is None
    assert "one at a time" not in check.summary and "OLLAMA_NUM_PARALLEL" not in check.summary


def test_single_chunk_answers_are_not_called_serialised(monkeypatch):
    # Old rule: overlap <= 1 with full occupancy meant "one at a time" even for one-read answers.
    check = _run(monkeypatch, _levels(), QueueServer(slots=1, chunks=1))
    four = _concurrent(check, 4)
    assert four["delivery_cause"] == "few_streams"
    assert "one at a time" not in check.summary
    assert "cause unknown, too few multi-chunk streamed answers" in check.summary
    assert "did not run requests in parallel" not in check.summary + (check.detail or "")


def test_no_one_concurrent_baseline_means_unknown_cause(monkeypatch):
    check = _run(monkeypatch, _levels(4), QueueServer(slots=1))
    assert _concurrent(check, 4)["delivery_cause"] == "no_baseline"
    assert "one at a time" not in check.summary
    assert "Add 1 to load_test.patterns.concurrent.levels" in check.summary


def test_rate_patterns_never_get_a_concurrency_diagnosis(monkeypatch):
    config = configuration(load={"patterns": {"concurrent": {"enabled": False},
                                              "constant": {"enabled": True}, "rates": [50]}})
    check = _run(monkeypatch, config, QueueServer(slots=1))
    assert all(p["pattern"] == "constant" for p in check.metrics["points"])
    assert all(p.get("delivery_cause") is None for p in check.metrics["points"])
    assert "one at a time" not in check.summary and "at most" not in check.summary


QUEUED = {"multi_chunk_streams": 8, "required_streams": 8, "first_answer_p50_ms": 300,
          "completion_p50_ms": 400, "baseline_first_answer_p50_ms": 10, "baseline_completion_p50_ms": 100,
          "stalled_fraction": 0, "window_ms": 10_000}


def _point(level=4, mean=3.9, peak=1, **evidence):
    return {"id": f"load_primary_combinations_short_short_concurrent_c{level}", "type": "combinations",
            "shape": "short_short", "pattern": "concurrent", "level": level, "rate": None,
            "client_mean_inflight": mean, "server_evidenced_concurrency": peak,
            "delivery_evidence": {**QUEUED, **evidence}}


@pytest.mark.parametrize(("point", "limit", "cause"), [
    (_point(), None, "serialised"),
    (_point(peak=2, first_answer_p50_ms=200), None, "server_limited"),
    # Client-side stall hides overlap: unknown, not "one at a time".
    (_point(stalled_fraction=0.3), None, "client_stalled"),
    # Queued requests timed out, leaving too few streams to judge overlap.
    (_point(multi_chunk_streams=1), None, "few_streams"),
    # Fast answers on a parallel server: no queue wait against the 1-concurrent baseline.
    (_point(first_answer_p50_ms=40), None, "no_queue_growth"),
    (_point(baseline_first_answer_p50_ms=None), None, "no_baseline"),
    # Client simultaneous limit below the level.
    (_point(), 2, "client_limit"),
    # Occupancy short: window too short only when the window is under three answers long.
    (_point(mean=2.0, window_ms=900, completion_p50_ms=400), None, "window_short"),
    (_point(mean=2.0), None, "client_unknown"),
])
def test_delivery_cause_requires_evidence(point, limit, cause):
    assert load_test.delivery_cause(point, True, limit) == cause


def test_streaming_off_is_its_own_cause():
    assert load_test.delivery_cause(_point(), False) == "no_stream"


def _target(**values):
    defaults = dict(name="local", route="direct", gateway=None, parent=None, metrics_profile="unknown",
                    deployment=SimpleNamespace(discovery="none", runtime={}))
    return SimpleNamespace(**{**defaults, **values})


def _fake_run(targets=(), fingerprint=None):
    record = SimpleNamespace(target="local", _system_fingerprint=fingerprint)
    return SimpleNamespace(observations={}, records=[record],
                           config=SimpleNamespace(targets=list(targets)))


@pytest.mark.parametrize(("target", "fingerprint", "expected", "absent"), [
    (_target(), None, ["the endpoint did not run requests in parallel",
                       "Giraffe cannot tell whether a gateway or the server limits it",
                       "Raise the parallel request limit of the server"], ["Ollama", "llama", "one at a time"]),
    (_target(metrics_profile="llamacpp"), None, ["llama.cpp did not run requests in parallel", "--parallel 4",
                                                 "--ctx-size", "context is split across the parallel slots"],
     ["Ollama", "Giraffe cannot tell"]),
    (_target(metrics_profile="vllm-v1"), None, ["vLLM did not run requests in parallel", "--max-num-seqs"], ["Ollama"]),
    # Behind a gateway, one replica's engine marker does not name the endpoint or its settings.
    (_target(route="gateway"), "fp_ollama", ["the endpoint did not run requests in parallel",
                                             "Giraffe cannot tell whether a gateway or the server limits it",
                                             "each replica behind a gateway"], ["Ollama", "OLLAMA", "one at a time"]),
    (_target(gateway=object()), "fp_ollama", ["the endpoint did not run", "Giraffe cannot tell"], ["Ollama"]),
])
def test_remedy_wording_per_engine(target, fingerprint, expected, absent):
    cause, remedy = load_test._delivery_cause_remedy(_fake_run([target], fingerprint), target, "serialised",
                                                     [_point()])
    text = cause + " " + remedy
    assert all(item in text for item in expected), text
    assert not any(item in text for item in absent), text


def test_multiple_backends_count_as_gateway():
    target = _target()
    point = _point(backend_ids=2)
    cause, remedy = load_test._delivery_cause_remedy(_fake_run([target], "fp_ollama"), target, "serialised", [point])
    assert cause.startswith("the endpoint did not run requests in parallel") and "Ollama" not in remedy
    assert "Giraffe cannot tell whether a gateway or the server limits it" in cause


@pytest.mark.parametrize("cause", ["client_unknown", "few_streams", "no_queue_growth", "client_stalled"])
def test_lengthen_advice_only_for_short_window(cause):
    text = " ".join(load_test._delivery_cause_remedy(_fake_run(), _target(), cause, [_point()]))
    assert "Lengthen" not in text
    short = " ".join(load_test._delivery_cause_remedy(_fake_run(), _target(), "window_short", [_point()]))
    assert "Lengthen load_test.schedule.duration_seconds" in short


def _mixed_points():
    # Live report shape: two 4-concurrent conditions queued, one of them also failed correctness;
    # a 2 req/s condition failed timing.
    config = RunConfig(targets=[{"name": "local", "url": "http://server", "model": "test"}], checks=["load"])
    run = _Run(config, None, None)
    points = load_test.test_points(config.load_test)
    for point in points:
        point.update(status="pass", reason_code="criteria_met", groups=[])
    by_id = {p["id"].removeprefix("load_primary_combinations_"): p for p in points}
    queued = by_id["short_short_concurrent_c4"]
    queued.update({**_point(), "id": queued["id"]}, status="inconclusive", reason_code="load_not_delivered",
                  delivery_cause="serialised")
    by_id["long_short_constant_r2"].update(status="fail", reason_code="timing")
    by_id["short_long_concurrent_c4"].update(status="fail", reason_code="correctness", delivery_cause="serialised",
                                             server_evidenced_concurrency=1, client_mean_inflight=3.9)
    return run, config, points


def test_mixed_causes_short_verdict_and_each_condition_once_in_detail():
    # Before (live): "2 of 12 load conditions fail: response timing limit exceeded."
    run, config, points = _mixed_points()
    summary, finding, detail, _ = load_test._result_text(run, config.targets[0], points, "fail", config.load_test)
    assert summary == (
        "3 of 12 load conditions did not pass (2 fail, 1 unfinished); leading cause (1 of 3): response timing limit "
        "exceeded. Reduce the offered load or adjust load_test.pass_criteria to the required service target.")
    assert finding == summary.split(" Reduce")[0]
    # One line per cause, stated once; each failing condition listed under every cause that applies to it.
    lines = detail.split("\n")
    causes, cause = {}, None
    for line in lines[:-1]:
        if line.startswith("- "):
            causes[cause].append(line[2:])
        else:
            cause = line.rstrip(":")
            causes[cause] = []
    parallel = next(cause for cause in causes if "did not run requests in parallel" in cause)
    assert list(causes)[0] == "Response timing limit exceeded"  # the leading cause leads the detail too
    assert causes[parallel] == ["Short input / short output · 4 concurrent", "Short input / long output · 4 concurrent"]
    assert causes["The model answered wrong under load; it was not checked at 1 concurrent"] == ["Short input / long output · 4 concurrent"]
    assert causes["Response timing limit exceeded"] == ["Long input / short output · 2 req/s · Constant"]
    assert detail.count("did not run requests in parallel") == 1
    assert {row for rows in causes.values() for row in rows} == {
        "Short input / short output · 4 concurrent", "Short input / long output · 4 concurrent",
        "Long input / short output · 2 req/s · Constant"}
    assert lines[-1].startswith("Other next steps: Raise the parallel request limit") and "compare the expected and received answers" in lines[-1]


def test_failed_criterion_leads_over_queueing_it_did_not_cause():
    run, config, points = _mixed_points()
    for point in points:
        if not point["id"].endswith("short_long_concurrent_c4"):
            point.update(status="pass", reason_code="criteria_met")
    summary, _, detail, _ = load_test._result_text(run, config.targets[0], points, "fail", config.load_test)
    assert summary == ("1 of 12 load conditions fail; leading cause (1 of 1): the model answered wrong under load; it "
                       "was not checked at 1 concurrent. Compare the expected and received answers in the failing requests; if the expected answer is wrong, fix the scoring configuration, otherwise check the prompt and the model's answer format, then rerun.")
    assert "did not run requests in parallel" in detail.split("\n", 2)[2]


def test_visible_card_text_is_the_two_sentence_verdict():
    import json
    import subprocess
    from pathlib import Path
    run, config, points = _mixed_points()
    summary, _, _, _ = load_test._result_text(run, config.targets[0], points, "fail", config.load_test)
    module = (Path(__file__).parents[1] / "src/giraffe/static/run-view.mjs").as_uri()
    script = f"import {{shortReason}} from {json.dumps(module)}; console.log(JSON.stringify(shortReason({json.dumps(summary)})))"
    shown = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True,
                                      text=True, check=True).stdout)
    assert shown == {"summary": summary, "rest": ""}
    assert "leading cause" in shown["summary"] and "Reduce the offered load" in shown["summary"]


def test_terminal_shows_detail_only_with_verbose():
    from giraffe.summary_model import CheckLine
    from giraffe import terminal_summary
    run, config, points = _mixed_points()
    summary, _, detail, _ = load_test._result_text(run, config.targets[0], points, "fail", config.load_test)
    line = CheckLine("local", "load", "Load test", "fail", summary, 0, detail=detail)
    import io
    term = terminal_summary.Terminal(io.StringIO(), {"NO_COLOR": "1"})
    term.width = 100
    summary_obj = SimpleNamespace(checks=[line], targets=["local"], multi=False, server_errors={})
    terse = "\n".join(terminal_summary._checks_block(term, summary_obj, "local"))
    verbose = "\n".join(terminal_summary._checks_block(term, summary_obj, "local", verbose=True))
    assert "Response timing limit exceeded:" not in terse and "--verbose" in terse
    # Each condition on its own bulleted line under its cause, never run into one paragraph.
    rows = verbose.splitlines()
    cause = next(i for i, row in enumerate(rows) if row.strip() == "Response timing limit exceeded:")
    assert rows[cause + 1].strip() == "• Long input / short output · 2 req/s · Constant"
    assert rows[cause + 1].index("•") == rows[cause].index("R") + 2


def test_conditions_grouped_by_traffic():
    points = [_point(4), {**_point(4), "id": "load_primary_combinations_long_short_concurrent_c4", "shape": "long_short"},
              {**_point(8), "id": "load_primary_combinations_short_long_concurrent_c8", "shape": "short_long"}]
    assert load_test._named_conditions(points) == (
        "4 concurrent: Short input / short output, Long input / short output; 8 concurrent: Short input / long output")


@pytest.mark.parametrize("evidence", [{"baseline_first_answer_p50_ms": None}, {"first_answer_p50_ms": 40}])
def test_partial_overlap_is_not_called_no_overlap(evidence):
    point = _point(mean=4, peak=2, **evidence)
    point["delivery_cause"] = cause = load_test.delivery_cause(point, True)
    assert cause in {"no_baseline", "no_queue_growth"}
    text = load_test.delivery_reason(point) + " ".join(
        load_test._delivery_cause_remedy(_fake_run(), _target(), cause, [point]))
    assert "at most 2 of 4 answers overlapped" in text
    assert "did not overlap" not in text and "parallel" not in text


def test_failed_criteria_lead_over_queueing_of_unfinished_conditions():
    # Reviewer repro: 2 correctness fails and 1 queueing-inconclusive condition.
    run, config, points = _mixed_points()
    by_id = {p["id"].removeprefix("load_primary_combinations_"): p for p in points}
    by_id["long_short_constant_r2"].update(status="fail", reason_code="correctness")
    summary, _, detail, _ = load_test._result_text(run, config.targets[0], points, "fail", config.load_test)
    assert summary == ("3 of 12 load conditions did not pass (2 fail, 1 unfinished); leading cause (2 of 3): the model "
                       "answered wrong under load; it was not checked at 1 concurrent. Compare the expected and received answers in the failing requests; if the expected answer is wrong, fix the scoring configuration, otherwise check the prompt and the model's answer format, then rerun.")
    assert "did not run requests in parallel" in detail and "Raise the parallel request limit" in detail


@pytest.mark.parametrize("cause", ["no_baseline", "no_queue_growth"])
def test_grouped_overlap_never_pairs_peak_and_level_across_conditions(cause):
    # Reviewer repro: max level and max peak came from different conditions ("3 of 8" was never measured).
    members = [_point(4, peak=3), _point(8, peak=1)]
    text, _ = load_test._delivery_cause_remedy(_fake_run(), _target(), cause, members)
    assert " of 8" not in text and " of 4" not in text
    assert text.startswith("answers overlapped less than requested")
    same, _ = load_test._delivery_cause_remedy(_fake_run(), _target(), cause, [_point(4, peak=2), _point(4, peak=2)])
    assert same.startswith("at most 2 of 4 answers overlapped")


def _rows(*fixtures, scored=5, wrong=0, refused=0):
    return [{"fixture": f, "scored": scored, "wrong": wrong, "refused": refused} for f in fixtures]


def _wrong(point, *fixtures, scored=5, wrong=3, refused=0, **fields):
    point.update(status="fail", reason_code="correctness", **fields)
    point["groups"] = [{"reason_code": "correctness", "refused": refused * len(fixtures),
                        "scored": scored * len(fixtures), "correct": (scored - wrong) * len(fixtures),
                        "fixtures": _rows(*fixtures, scored=scored, wrong=wrong, refused=refused)}]


REMEDY = ("Compare the expected and received answers in the failing requests; if the expected answer is wrong, "
          "fix the scoring configuration, otherwise check the prompt and the model's answer format, then rerun.")
LOAD_REMEDY = ("Compare a failing request at 4 concurrent with the same prompt at 1 concurrent, then check the "
               "server's batching and parallel-request settings and rerun.")


def _right(point, *fixtures, scored=5):
    point.update(groups=[{"reason_code": "criteria_met", "refused": 0, "scored": scored * len(fixtures),
                          "correct": scored * len(fixtures), "fixtures": _rows(*fixtures, scored=scored)}])


def _clean_points():
    run, config, points = _mixed_points()
    for point in points:
        point.update(status="pass", reason_code="criteria_met", delivery_cause=None)
    return run, config, points, {p["id"].removeprefix("load_primary_combinations_"): p for p in points}


def _summary(run, config, points):
    return load_test._result_text(run, config.targets[0], points, "fail", config.load_test)[:3]


COMPARE_REMEDY = "Compare a failing request at 4 concurrent with the same prompt at 1 concurrent, then rerun."
SERIAL_REMEDY = ("Compare a failing request at 4 concurrent with the same prompt at 1 concurrent and check how the "
                 "server handles queued requests, then rerun.")


def test_correctness_run_a_attributes_each_workload_separately():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["long_short_concurrent_c1"], "load.long_short.short_answer")
    _wrong(by_id["short_long_concurrent_c4"], "load.short_long.long_output", server_evidenced_concurrency=2)
    _right(by_id["short_long_concurrent_c1"], "load.short_long.long_output")
    summary, _, detail = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail; leading cause (1 of 2): answers were right at 1 concurrent "
                       "(5 of 5) but wrong in 3 of 5 at 4 concurrent (load.short_long.long_output), so concurrent "
                       "load may be the cause. " + LOAD_REMEDY)
    assert ("The model answered wrong at 1 concurrent too (load.long_short.short_answer, 3 of 5), so load is not "
            "the cause:\n- Long input / short output · 1 concurrent") in detail
    assert REMEDY.lower()[:20] in detail.lower()


def test_correctness_run_b_wrong_at_1_concurrent_when_load_was_inconclusive():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "load.short_long.long_output")
    by_id["short_long_concurrent_c4"].update(status="inconclusive", reason_code="insufficient_responses")
    summary, _, _ = _summary(run, config, points)
    assert ("leading cause (1 of 2): the model answered wrong at 1 concurrent too (load.short_long.long_output, "
            "3 of 5), so load is not the cause. " + REMEDY) in summary


def test_correctness_wrong_at_1_concurrent_and_at_the_same_rate_under_load():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "load.short_long.long_output")
    _wrong(by_id["short_long_concurrent_c4"], "load.short_long.long_output")
    summary, _, _ = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: the model answered wrong at 1 concurrent too "
                       "(load.short_long.long_output, 3 of 5), so load is not the cause. " + REMEDY)


def test_scenario_a_live_ollama_few_misses_at_a_rate_leave_the_cause_open():
    # c1 right 43 of 43; 2 req/s wrong 1 of 30 with no evidenced overlap; 4 concurrent queued and unfinished.
    run, config, points, by_id = _clean_points()
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=43)
    _wrong(by_id["short_long_constant_r2"], "case-a", scored=30, wrong=1, server_evidenced_concurrency=1)
    c4 = by_id["short_long_concurrent_c4"]
    _right(c4, "case-a", scored=8)
    c4.update(status="inconclusive", reason_code="load_not_delivered", delivery_cause="serialised",
              server_evidenced_concurrency=1, client_mean_inflight=3.9, delivery_evidence=QUEUED)
    summary, _, detail = _summary(run, config, points)
    assert summary.startswith(
        "2 of 12 load conditions did not pass (1 fail, 1 unfinished); leading cause (1 of 2): answers were right at "
        "1 concurrent (43 of 43) and wrong in 1 of 30 at 2 req/s (case-a), not enough to tie the misses to load, so "
        "the cause is open. Compare a failing request at 2 req/s with the same prompt at 1 concurrent, then rerun.")
    assert "may be the cause" not in summary and "batching" not in summary + detail


def test_scenario_b_overlapped_load_gets_batching_advice():
    run, config, points, by_id = _clean_points()
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=40)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=40, wrong=12, server_evidenced_concurrency=4)
    summary, _, _ = _summary(run, config, points)
    assert summary == ("1 of 12 load conditions fail: answers were right at 1 concurrent (40 of 40) but wrong in "
                       "12 of 40 at 4 concurrent (case-a), so concurrent load may be the cause. " + LOAD_REMEDY)


def test_scenario_c_queued_load_leaves_the_cause_open():
    run, config, points, by_id = _clean_points()
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=40)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=40, wrong=12, delivery_cause="serialised",
           server_evidenced_concurrency=1)
    summary, _, detail = _summary(run, config, points)
    assert summary.startswith(
        "1 of 12 load conditions fail; leading cause (1 of 1): answers were right at 1 concurrent (40 of 40) but "
        "wrong in 12 of 40 at 4 concurrent (case-a), where the server queued the requests and ran them one at a "
        "time, so the cause is open. " + SERIAL_REMEDY)
    assert "may be the cause" not in summary + detail and "batching" not in summary + detail


def test_correctness_under_serialised_load_is_not_blamed_on_load():
    # Real Ollama run: short_long at 4 concurrent ran one at a time and had wrong answers; 1 concurrent was right.
    run, config, points, by_id = _clean_points()
    _wrong(by_id["long_short_concurrent_c1"], "load.long_short.short_answer")
    _wrong(by_id["short_long_concurrent_c4"], "load.short_long.long_output", delivery_cause="serialised")
    _right(by_id["short_long_concurrent_c1"], "load.short_long.long_output")
    summary, _, detail = _summary(run, config, points)
    text = summary + detail
    assert "may be the cause" not in text and "batching" not in text
    assert all("load is not the cause" not in line or "long_short" in line for line in text.split("\n"))
    assert ("answers were right at 1 concurrent (5 of 5) but wrong in 3 of 5 at 4 concurrent "
            "(load.short_long.long_output), where the server queued the requests and ran them one at a time, so the "
            "cause is open") in text.lower()
    assert SERIAL_REMEDY in text


def test_scenario_d_counts_name_the_deciding_condition():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=10, wrong=1)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=10, wrong=6, server_evidenced_concurrency=4)
    _right(by_id["short_long_constant_r1"], "case-a", scored=20)
    _right(by_id["short_long_constant_r2"], "case-a", scored=20)
    summary, _, _ = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: answers were wrong in 1 of 10 at 1 concurrent but 6 of 10 at "
                       "4 concurrent (case-a), so concurrent load may be the cause. " + LOAD_REMEDY)


def test_scenario_e_similar_rate_under_load_is_not_blamed_on_load():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=8, wrong=1)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=32, wrong=3, server_evidenced_concurrency=4)
    summary, _, _ = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: the model answered wrong at 1 concurrent too (case-a, 1 of 8), "
                       "so load is not the cause. " + REMEDY)


def test_scenario_f_always_wrong_is_not_blamed_on_load():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=5, wrong=5)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=5, wrong=5, server_evidenced_concurrency=4)
    summary, _, _ = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: the model answered wrong at 1 concurrent too (case-a, 5 of 5), "
                       "so load is not the cause. " + REMEDY)


def test_scenario_g_not_scored_at_1_concurrent():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c4"], "case-a", server_evidenced_concurrency=4)
    summary, _, _ = _summary(run, config, points)
    assert summary == ("1 of 12 load conditions fail: the model answered wrong under load (case-a); it was not "
                       "checked at 1 concurrent. " + REMEDY)


def test_scenario_h_attribution_ignores_the_acceptance_threshold():
    # Reviewer repro: the same fixture 7 of 8 right at 1 concurrent and 8 of 32 right at 4 concurrent.
    causes = []
    for threshold in (100, 80):
        run, config, points, by_id = _clean_points()
        _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=8, wrong=1)
        if threshold == 80:  # 87.5% correct passes at 80
            by_id["short_long_concurrent_c1"].update(status="pass", reason_code="criteria_met")
        _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=32, wrong=24, server_evidenced_concurrency=1)
        summary, _, detail = _summary(run, config, points)
        assert "batching" not in summary + detail and "not checked" not in summary + detail
        causes.append((summary.split(": ", 1)[1], detail.split("\n")[0]))
    assert causes[0] == causes[1]
    assert causes[0][0] == ("answers were wrong in 1 of 8 at 1 concurrent but 24 of 32 at 4 concurrent (case-a), so "
                            "load may be the cause. " + COMPARE_REMEDY)


def test_correctness_attributes_each_request_pack_case_separately():
    # Reviewer repro: case-a wrong at 1 concurrent, case-b wrong only at 4 concurrent, same workload.
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a")
    _wrong(by_id["short_long_concurrent_c4"], "case-b")
    _, _, detail = _summary(run, config, points)
    assert ("The model answered wrong at 1 concurrent too (case-a, 3 of 5), so load is not the cause:\n"
            "- Short input / long output · 1 concurrent") in detail
    assert ("The model answered wrong under load (case-b); it was not checked at 1 concurrent:\n"
            "- Short input / long output · 4 concurrent") in detail


def test_correctness_mixed_classes_in_one_condition_are_listed_under_each():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a")
    by_id["short_long_concurrent_c1"]["groups"][0]["fixtures"] += _rows("case-b")
    _wrong(by_id["short_long_concurrent_c4"], "case-a", "case-b", "case-c")
    _, _, detail = _summary(run, config, points)
    assert "The model answered wrong at 1 concurrent too (case-a, 3 of 5), so load is not the cause:" in detail
    assert ("Answers were right at 1 concurrent (5 of 5) but wrong in 3 of 5 at 4 concurrent (case-b), so load may "
            "be the cause:") in detail
    assert "The model answered wrong under load (case-c); it was not checked at 1 concurrent:" in detail


def test_correctness_at_1_req_per_second_is_not_unloaded():
    run, config, points, by_id = _clean_points()
    by_id["long_short_constant_r2"]["rate"] = 1
    _wrong(by_id["long_short_constant_r2"], "load.x")
    summary, _, _ = _summary(run, config, points)
    assert "the model answered wrong under load (load.x); it was not checked at 1 concurrent. " + REMEDY in summary
    assert "so load is not the cause" not in summary


def test_correctness_cause_names_at_most_three_fixtures():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c4"], "a", "b", "c", "d", "e")
    summary, _, _ = _summary(run, config, points)
    assert "(a, b, c and 2 more)" in summary
    _right(by_id["short_long_concurrent_c1"], "a", "b", "c", "d", "e")
    by_id["short_long_concurrent_c4"]["server_evidenced_concurrency"] = 4
    summary, _, _ = _summary(run, config, points)
    assert ("answers were wrong more often at 4 concurrent than at 1 concurrent (a, b, c and 2 more), so concurrent "
            "load may be the cause") in summary and " of 5" not in summary


def test_correctness_scored_at_1_concurrent_that_failed_on_errors_is_checked():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=4, wrong=4)
    by_id["short_long_concurrent_c1"].update(reason_code="error_rate")
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=20, wrong=20)
    summary, _, detail = _summary(run, config, points)
    assert "not checked" not in summary + detail
    assert ("The model answered wrong at 1 concurrent too (case-a, 4 of 4), so load is not the cause:\n"
            "- Short input / long output · 4 concurrent") in detail


def test_scenario_i_refusals_count_only_in_the_cause_of_the_refusing_fixture():
    # Reviewer repro: case-a refused, case-b was ordinarily wrong in the same 4-concurrent condition.
    run, config, points, by_id = _clean_points()
    point = by_id["short_long_concurrent_c4"]
    _wrong(point, "case-a", wrong=1, refused=1)
    point["groups"][0]["fixtures"] += _rows("case-b", wrong=1)
    point["groups"][0].update(scored=10, correct=8)
    _right(by_id["short_long_concurrent_c1"], "case-b")  # case-a unchecked there
    summary, _, detail = _summary(run, config, points)
    # A few scattered misses (case-b) never lead over another failed criterion.
    assert summary.startswith(
        "1 of 12 load conditions fail; leading cause (1 of 1): the model answered wrong under load (case-a; model "
        "refusals accounted for 1 of 1 wrong answers); it was not checked at 1 concurrent. ")
    assert ("Answers were right at 1 concurrent (5 of 5) and wrong in 1 of 5 at 4 concurrent (case-b), not enough "
            "to tie the misses to load, so the cause is open:") in detail
    assert detail.count("refusals") == 1 and "batching" not in summary + detail


def test_refusals_count_only_in_the_conditions_the_cause_names():
    run, config, points, by_id = _clean_points()
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=10)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=10, wrong=6, refused=2,
           server_evidenced_concurrency=4)
    _wrong(by_id["short_long_constant_r2"], "case-a", scored=20, wrong=1, refused=1)
    summary, _, detail = _summary(run, config, points)
    # Every loaded condition with the same class is named; 1 of 20 at 2 req/s is its own open sentence,
    # and refusals follow the conditions each sentence names.
    assert ("leading cause (1 of 2): answers were right at 1 concurrent (10 of 10) but wrong in 6 of 10 at "
            "4 concurrent (case-a), so concurrent load may be the cause; model refusals accounted for 2 of 6 wrong "
            "answers. ") in summary
    assert ("Answers were right at 1 concurrent (10 of 10) and wrong in 1 of 20 at 2 req/s (case-a), not enough "
            "to tie the misses to load, so the cause is open; model refusals accounted for 1 of 1 wrong "
            "answers:\n- Short input / long output · 2 req/s · Constant") in detail
    assert "refusal messages" in summary and "batching" not in summary


def test_forbidden_breakdown_includes_loaded_misses_when_only_the_baseline_is_named():
    run, config, points, by_id = _clean_points()
    base, loaded = by_id["short_long_concurrent_c1"], by_id["short_long_concurrent_c4"]
    _wrong(base, "case-a", wrong=2)
    _wrong(loaded, "case-a", wrong=2)
    loaded["groups"][0]["fixtures"][0]["forbidden"] = 2
    summary, _, _ = _summary(run, config, points)
    assert "forbidden text appeared in 2 of 4 wrong answers" in summary
    assert "must_not_contain" in summary and REMEDY in summary


def test_forbidden_and_refused_misses_get_separate_counts_and_guidance():
    run, config, points, by_id = _clean_points()
    run.config.retention = "none"
    point = by_id["short_long_concurrent_c4"]
    _wrong(point, "case-a", wrong=3, refused=1)
    point["groups"][0]["fixtures"][0]["forbidden"] = 2
    summary, _, _ = _summary(run, config, points)
    assert "model refusals accounted for 1 of 3 wrong answers" in summary
    assert "forbidden text appeared in 2 of 3 wrong answers" in summary
    assert "must_not_contain" in summary and "response retention" in summary


def test_load_label_handles_conditions_without_a_rate():
    assert load_test._load_label({"pattern": "concurrent", "level": 4}) == "4 concurrent"
    assert load_test._load_label({"pattern": "constant", "rate": 2}) == "2 req/s"
    point = {"pattern": "bursts", "rate": None, "level": None}
    assert load_test._load_label(point) == load_test.point_traffic_label(point)


SHORT_LONG_R2 = "- Short input / long output · 2 req/s · Constant"


def test_queued_evidence_stays_with_its_condition():
    # Issue 316: 4 concurrent ran one at a time, 2 req/s overlapped; each keeps its own delivery evidence.
    run, config, points, by_id = _clean_points()
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=8)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=8, wrong=8, delivery_cause="serialised",
           server_evidenced_concurrency=1)
    _wrong(by_id["short_long_constant_r2"], "case-a", scored=8, wrong=4, server_evidenced_concurrency=2)
    summary, _, detail = _summary(run, config, points)
    assert summary == (
        "2 of 12 load conditions fail; leading cause (1 of 2): answers were right at 1 concurrent (8 of 8) but "
        "wrong in 8 of 8 at 4 concurrent (case-a), where the server queued the requests and ran them one at a "
        "time, so the cause is open. " + SERIAL_REMEDY)
    assert detail == (
        "Answers were right at 1 concurrent (8 of 8) but wrong in 8 of 8 at 4 concurrent (case-a), where the server "
        "queued the requests and ran them one at a time, so the cause is open:\n"
        "- Short input / long output · 4 concurrent\n"
        "The endpoint did not run requests in parallel, so 4 concurrent was never reached (Giraffe cannot tell "
        "whether a gateway or the server limits it):\n"
        "- Short input / long output · 4 concurrent\n"
        "Answers were right at 1 concurrent (8 of 8) but wrong in 4 of 8 at 2 req/s (case-a), so concurrent load "
        "may be the cause:\n" + SHORT_LONG_R2 + "\n"
        "Other next steps: Raise the parallel request limit of the server (or of each replica behind a gateway) to "
        "at least 4, then rerun; compare a failing request at 2 req/s with the same prompt at 1 concurrent, then "
        "check the server's batching and parallel-request settings and rerun.")


def test_small_loaded_sample_with_higher_miss_rate_leaves_cause_open():
    # Issue 316: 1 of 8 wrong at 1 concurrent cannot rule out load when 2 of 4 were wrong at 4 concurrent.
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=8, wrong=1)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=4, wrong=2, server_evidenced_concurrency=4)
    summary, _, detail = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: answers were wrong in 1 of 8 at 1 concurrent and 2 of 4 at "
                       "4 concurrent (case-a), not enough to tie the misses to load, so the cause is open. "
                       + COMPARE_REMEDY)
    assert "load is not the cause" not in summary + detail


def test_many_fixtures_open_with_baseline_misses_is_not_called_right():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "a", "b", "c", "d", scored=10, wrong=1)
    _wrong(by_id["short_long_concurrent_c4"], "a", "b", "c", "d", scored=10, wrong=2, server_evidenced_concurrency=4)
    summary, _, detail = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: answers were wrong at 1 concurrent and at 4 concurrent "
                       "(a, b, c and 1 more), not enough to tie the misses to load, so the cause is open. "
                       + COMPARE_REMEDY)
    assert "right at 1 concurrent" not in summary + detail


def test_load_is_not_ruled_out_while_another_loaded_condition_misses_twice_as_often():
    # 4 concurrent missed less than 1 concurrent, but 2 req/s missed twice as often: the cause stays open.
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=8, wrong=2)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=8, wrong=1, server_evidenced_concurrency=4)
    _wrong(by_id["short_long_constant_r2"], "case-a", scored=8, wrong=4, server_evidenced_concurrency=2)
    summary, _, detail = _summary(run, config, points)
    assert summary == (
        "3 of 12 load conditions fail: answers were wrong in 2 of 8 at 1 concurrent and 4 of 8 at 2 req/s and "
        "1 of 8 at 4 concurrent (case-a), not enough to tie the misses to load, so the cause is open. "
        + COMPARE_REMEDY.replace("4 concurrent", "2 req/s", 1))
    assert "load is not the cause" not in summary + detail


def test_a_loaded_rate_below_twice_the_baseline_rate_is_not_blamed_on_load():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=5, wrong=4)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=20, wrong=20, server_evidenced_concurrency=4)
    summary, _, _ = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: the model answered wrong at 1 concurrent too (case-a, 4 of 5), "
                       "so load is not the cause. " + REMEDY)


def test_each_workload_names_its_own_loaded_counts():
    run, config, points, by_id = _clean_points()
    for workload in ("short_long", "long_short"):
        _right(by_id[f"{workload}_concurrent_c1"], "case-a", scored=10)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=10, wrong=6, server_evidenced_concurrency=4)
    _wrong(by_id["long_short_concurrent_c4"], "case-a", scored=10, wrong=9, server_evidenced_concurrency=4)
    summary, _, _ = _summary(run, config, points)
    assert "wrong in 6 of 10 at 4 concurrent" in summary and "wrong in 9 of 10 at 4 concurrent" in summary


class _CountingList(list):
    def __init__(self, rows, counter):
        super().__init__(rows)
        self.counter = counter

    def __iter__(self):
        self.counter["iterations"] += 1
        return super().__iter__()


class _CountingRow(dict):
    def __init__(self, row, counter):
        super().__init__(row)
        self.counter = counter

    def __getitem__(self, key):
        self.counter["reads"] += 1
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.counter["reads"] += 1
        return super().get(key, default)


def _counted_verdict(fixtures):
    run, config, points, by_id = _clean_points()
    names = [f"f{i}" for i in range(fixtures)]
    _right(by_id["short_long_concurrent_c1"], *names, scored=4)
    _wrong(by_id["short_long_concurrent_c4"], *names, scored=4, wrong=4, server_evidenced_concurrency=4)
    _wrong(by_id["short_long_constant_r2"], *names, scored=4, wrong=3, server_evidenced_concurrency=2)
    counter = Counter()
    for point in points:
        for group in point.get("groups", []):
            group["fixtures"] = _CountingList([_CountingRow(r, counter) for r in group["fixtures"]], counter)
    summary, _, detail = _summary(run, config, points)
    return counter, summary, detail


def test_correctness_attribution_reads_each_fixture_row_a_bounded_number_of_times():
    small, _, _ = _counted_verdict(50)
    large, summary, detail = _counted_verdict(400)
    assert ("answers were wrong more often at 4 concurrent than at 1 concurrent (f0, f1, f2 and 397 more), so "
            "concurrent load may be the cause") in summary
    assert ("- Short input / long output · 4 concurrent\n" + SHORT_LONG_R2) in detail
    assert large["iterations"] == small["iterations"] <= 10
    assert large["reads"] <= 8 * small["reads"] + 50


R2_COMPARE_REMEDY = COMPARE_REMEDY.replace("4 concurrent", "2 req/s", 1)


def test_exactly_twice_the_baseline_rate_is_a_load_signal():
    # 30/85 is exactly twice 3/17; the comparison must not drop it on float rounding.
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=17, wrong=3)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=85, wrong=30, server_evidenced_concurrency=4)
    summary, _, _ = _summary(run, config, points)
    assert summary == ("2 of 12 load conditions fail: answers were wrong in 3 of 17 at 1 concurrent but 30 of 85 at "
                       "4 concurrent (case-a), so concurrent load may be the cause. " + LOAD_REMEDY)


def test_open_condition_with_many_misses_at_a_lower_rate_is_not_called_too_few():
    run, config, points, by_id = _clean_points()
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=20, wrong=5)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=20, wrong=10, server_evidenced_concurrency=4)
    _wrong(by_id["short_long_constant_r2"], "case-a", scored=200, wrong=40, server_evidenced_concurrency=2)
    summary, _, detail = _summary(run, config, points)
    assert ("Answers were wrong in 5 of 20 at 1 concurrent and 40 of 200 at 2 req/s (case-a), not enough to tie the "
            "misses to load, so the cause is open:\n" + SHORT_LONG_R2) in detail
    assert "Other next steps: " + R2_COMPARE_REMEDY in detail
    assert "too few" not in summary + detail


def test_queueing_in_another_workload_is_not_borrowed():
    # Workload A: 2 req/s with no evidenced overlap; workload B: 4 concurrent ran one at a time.
    run, config, points, by_id = _clean_points()
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=8)
    _wrong(by_id["short_long_constant_r2"], "case-a", scored=8, wrong=6, server_evidenced_concurrency=1)
    _right(by_id["long_short_concurrent_c1"], "case-b", scored=8)
    _wrong(by_id["long_short_concurrent_c4"], "case-b", scored=8, wrong=6, delivery_cause="serialised",
           server_evidenced_concurrency=1)
    summary, _, detail = _summary(run, config, points)
    assert summary == (
        "2 of 12 load conditions fail; leading cause (1 of 2): answers were right at 1 concurrent (8 of 8) but "
        "wrong in 6 of 8 at 4 concurrent (case-b), where the server queued the requests and ran them one at a "
        "time, so the cause is open. " + SERIAL_REMEDY)
    assert ("Answers were right at 1 concurrent (8 of 8) but wrong in 6 of 8 at 2 req/s (case-a), so load may be "
            "the cause:\n" + SHORT_LONG_R2) in detail
    assert "; c" + R2_COMPARE_REMEDY[1:] in detail  # second of the other next steps
    assert all("one at a time" not in line and "queued" not in line for line in detail.split("\n") if "case-a" in line)


def test_queueing_at_4_concurrent_is_not_borrowed_by_2_req_per_second():
    run, config, points, by_id = _clean_points()
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=40)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=40, wrong=12, delivery_cause="serialised",
           server_evidenced_concurrency=1)
    _wrong(by_id["short_long_constant_r2"], "case-a", scored=30, wrong=10, server_evidenced_concurrency=1)
    summary, _, detail = _summary(run, config, points)
    assert summary == (
        "2 of 12 load conditions fail; leading cause (1 of 2): answers were right at 1 concurrent (40 of 40) but "
        "wrong in 12 of 40 at 4 concurrent (case-a), where the server queued the requests and ran them one at a "
        "time, so the cause is open. " + SERIAL_REMEDY)
    assert ("Answers were right at 1 concurrent (40 of 40) but wrong in 10 of 30 at 2 req/s (case-a), so load may "
            "be the cause:\n" + SHORT_LONG_R2) in detail
    assert "; c" + R2_COMPARE_REMEDY[1:] in detail  # second of the other next steps
    assert all("one at a time" not in line for line in detail.split("\n") if "2 req/s" in line)
