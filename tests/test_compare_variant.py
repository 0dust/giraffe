"""Compare variant: verdict statistics, run projection, shuffled rounds, results, exclusions, CLI and web."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from giraffe import runner
from giraffe import compare_variant as cv
from giraffe.cli import main
from giraffe.models import ConfigDraft, RequestRecord, RunReport
from giraffe.variant_stats import minimum_rounds, sign_test_p, timing_verdict
from tests.test_web import browser, finished
from tests.test_workload_reliability import MemoryEndpoint
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")
WEB_REALTIME = pytest.mark.realtime(reason="web server: sync endpoints run in run_in_threadpool workers and the app "
                                            "lifespan uses real-loop timers")


# Verdict statistics

@pytest.mark.parametrize("variants,rounds", [(1, 6), (3, 7), (10, 9)])
def test_minimum_rounds_follow_bonferroni(variants, rounds):
    assert minimum_rounds(variants) == rounds


def pairs(wins, losses=0, ties=0):
    return [(10.0, 5.0)] * wins + [(10.0, 15.0)] * losses + [(10.0, 10.0)] * ties


def test_sign_test_boundaries():
    assert sign_test_p(6, 0) == pytest.approx(0.03125)
    assert sign_test_p(5, 0) == pytest.approx(0.0625)
    assert sign_test_p(9, 1) == pytest.approx(0.021484375)
    assert sign_test_p(0, 0) == 1.0 and sign_test_p(5, 5) == 1.0


def test_unanimous_six_rounds_is_faster_and_five_is_inconclusive():
    six = timing_verdict(pairs(6), 1)
    assert six["verdict"] == "Faster" and six["won"] == "won 6 of 6 rounds"
    assert six["median_difference_ms"] == -5.0 and six["reason"] is None
    five = timing_verdict(pairs(5), 1)
    assert five["verdict"] == "Inconclusive" and five["reason"] == "Too few rounds"


def test_nine_of_ten_passes_alone_but_not_with_three_variants():
    assert timing_verdict(pairs(9, 1), 1)["verdict"] == "Faster"
    corrected = timing_verdict(pairs(9, 1), 3)
    assert corrected["verdict"] == "Inconclusive" and corrected["alpha"] == pytest.approx(0.05 / 3)
    assert corrected["p_value"] == pytest.approx(0.0215, abs=1e-4)


def test_slower_direction_and_ties():
    slower = timing_verdict(pairs(0, 9), 3)
    assert slower["verdict"] == "Slower" and slower["won"] == "won 0 of 9 rounds"
    assert slower["median_difference_ms"] == 5.0
    # Ties count in Y but not in the sign test: 6 wins + 2 ties is still unanimous.
    tied = timing_verdict(pairs(6, ties=2), 1)
    assert tied["verdict"] == "Faster" and tied["won"] == "won 6 of 8 rounds" and tied["ties"] == 2
    all_ties = timing_verdict(pairs(0, ties=10), 1)
    assert all_ties["verdict"] == "Inconclusive" and all_ties["p_value"] == 1.0


def test_only_rounds_with_both_values_count():
    values = pairs(6) + [(None, 5.0), (10.0, None)]
    verdict = timing_verdict(values, 1)
    assert verdict["rounds"] == 6 and verdict["verdict"] == "Faster"
    assert timing_verdict(pairs(5) + [(None, 1.0)], 1)["reason"] == "Too few rounds"
    assert timing_verdict([(None, None)] * 10, 1)["reason"] == "Not measured"


# Projection and preview

def case(fixture_id, content="Say K7P4", **updates):
    return {"fixture_id": fixture_id, "messages": [{"role": "user", "content": content}],
            "scorer": "exact", "expected": "K7P4", **updates}


def family_pack():
    return {"version": 1, "cases": [
        case("refund"),
        case("refund.v2", "Say K7P4 please", parent="refund"),
        case("refund.v3", "Please say K7P4", parent="refund.v2"),
        case("other", "Say hello")]}


def draft(**updates):
    return ConfigDraft.model_validate({
        "targets": [{"name": "local", "url": MemoryEndpoint.url, "model": "fake"},
                    {"name": "second", "url": "http://second.test/v1", "model": "fake"}],
        "checks": ["correctness"], "request_source": "request_pack", "request_pack": family_pack(),
        "max_requests": 50, **updates})


def test_projection_keeps_run_limits_and_strips_family_fields():
    config = cv.compare_config(draft(max_duration_seconds=600, checks=["correctness", "load"]), target_name="local",
                               questions=["refund.v3"],
                               rounds=4, save_answers=False)
    assert config.compare_variant.reference == "refund"  # default: the family's original
    assert config.max_requests == 50 and config.max_duration_seconds == 600
    assert [target.name for target in config.targets] == ["local"] and config.checks == ["correctness"]
    assert [case.fixture_id for case in config.request_pack.cases] == ["refund", "refund.v3"]
    assert all(case.parent is None for case in config.request_pack.cases)
    assert config.stream is True and config.retention == "none"
    assert cv.run_kind(config.model_dump(mode="json")) == "compare_variant"
    assert "compare_variant" not in draft().model_dump(mode="json")  # unset field never changes saved configs


@pytest.mark.parametrize("choices,message", [
    ({"questions": ["other"], "reference": "refund"}, "not in the family of 'refund'"),
    ({"questions": ["other"]}, "has no question variants"),
    ({"questions": ["missing"]}, "No saved question named 'missing'"),
    ({"questions": ["refund"], "reference": "refund"}, "is the reference"),
    ({"questions": ["refund.v2"], "rounds": 2}, "Choose 3 to 30 rounds"),
    ({"questions": []}, "at least one question"),
])
def test_projection_refuses_bad_choices(choices, message):
    with pytest.raises(ValueError, match=message):
        cv.compare_config(draft(), target_name="local", **choices)


def test_preview_counts_minimum_rounds_and_request_limit_refusal():
    config = cv.compare_config(draft(max_requests=None), target_name="local",
                               questions=["refund.v2", "refund.v3"], rounds=5)
    result = cv.preview(config)
    assert result["requests"] == 15 and result["minimum_rounds"] == 7 and result["refusal"] is None
    assert result["judge_requests"] == 0
    assert "5 rounds are fewer than the 7 needed" in result["warnings"][0]
    limited = cv.preview(cv.compare_config(draft(max_requests=14), target_name="local",
                                           questions=["refund.v2", "refund.v3"], rounds=5))
    assert limited["refusal"] == ("Cannot compare variant: 15 requests exceed the run's maximum of 14 requests "
                                  "(Max requests).")


def test_preview_warns_about_max_duration_only_from_latency_evidence(monkeypatch):
    import giraffe.latency as latency

    config = cv.compare_config(draft(max_requests=None, max_duration_seconds=7200), target_name="local",
                               questions=["refund.v2"], rounds=30)
    # 60 requests × 300 s timeout exceeds 7,200 s, but with no observations that is no evidence: only a warning.
    assert cv.preview(config)["refusal"] is None
    assert cv.preview(config)["warnings"] == ["No latency estimate from earlier runs: the run's maximum duration "
                                              "(7,200 s, Max duration) may stop the comparison early; completed "
                                              "rounds are kept."]
    assert cv.preview(cv.compare_config(draft(max_requests=None), target_name="local", questions=["refund.v2"],
                                        rounds=30))["warnings"] == []
    monkeypatch.setattr(latency, "comparable_latency",
                        lambda *args, **kwargs: {"n": 200, "p50_ms": 105_000, "p90_ms": 160_000, "cohort": "x"})
    result = cv.preview(config, observations={"local": [{}]})
    assert result["refusal"] is None
    assert result["warnings"] == ["The run's maximum duration (7,200 s, Max duration) may stop the comparison "
                                  "early; completed rounds are kept."]


def test_preview_counts_judge_requests_separately():
    pack = family_pack()
    pack["cases"][1] = case("refund.v2", "Say K7P4 please", parent="refund", scorer="judge")
    config = cv.compare_config(draft(request_pack=pack, judging={"judges": [
        {"name": "a", "url": "http://judge", "model": "m"}, {"name": "b", "url": "http://judge", "model": "m"}]}),
        target_name="local", questions=["refund.v2"], rounds=10)
    result = cv.preview(config)
    assert result["requests"] == 20 and result["judge_requests"] == 20 and result["judges"] == 2


def test_request_plan_counts_every_round_once():
    from giraffe.planning import request_plan

    config = cv.compare_config(draft(max_requests=None), target_name="local", questions=["refund.v2"], rounds=7)
    rows = {row["id"]: row for row in request_plan(config)["rows"]}
    assert rows["pack_control"]["requests_per_target"] == 14 and "pack_loaded" not in rows


# Running

def compare(monkeypatch, *, rounds=6, save_answers=True, cached=None, progress=None, stop=None, questions=None):
    MemoryEndpoint(monkeypatch, cached=cached)
    config = cv.compare_config(draft(max_requests=None), target_name="local", questions=questions or ["refund.v2"],
                               rounds=rounds, save_answers=save_answers)
    return config, run_virtual(monkeypatch, runner.run_suite(config, progress=progress, stop_event=stop))


def test_rounds_send_every_question_once_in_shuffled_order(monkeypatch):
    events = []
    config, report = compare(monkeypatch, rounds=8, cached=lambda payload, usage: 0,
                                   questions=["refund.v2", "refund.v3"], progress=events.append)
    assert len(report.requests) == 24 and {r.scenario for r in report.requests} == {"pack_control"}
    rounds = {}
    for record in report.requests:
        rounds.setdefault(record.workload["compare_round"], []).append(record)
    assert sorted(rounds) == list(range(1, 9))
    orders = set()
    for records in rounds.values():
        assert sorted(r.workload["case_id"] for r in records) == ["refund", "refund.v2", "refund.v3"]
        assert sorted(r.workload["compare_position"] for r in records) == [0, 1, 2]
        orders.add(tuple(r.workload["case_id"] for r in sorted(records, key=lambda r: r.workload["compare_position"])))
    assert len(orders) > 1  # 8 independent shuffles of 3 questions
    assert report.overall == "skipped" and report.checks == []  # no pass/fail result
    section = report.observations["compare_variant"]
    assert section["rounds_text"] == "8 of 8 rounds completed" and section["minimum_rounds"] == 7
    assert [row["question"] for row in section["rows"]] == ["refund", "refund.v2", "refund.v3"]
    reference, variant = section["rows"][:2]
    assert reference["verdicts"] is None and reference["answers"]["text"] == "8/8 correct"
    assert variant["changes"]["summary"] == ["message [0] edited"]
    assert variant["verdicts"]["answers"]["text"] == "Same (8/8 vs 8/8)"
    assert variant["verdicts"]["first_output"]["rounds"] == 8
    assert variant["verdicts"]["cache"]["text"] == "Cache reuse differed in 0 of 8 rounds"
    assert variant["uncached_input_tokens"] == variant["input_tokens"]
    assert section["rounds"][0]["results"][0]["reply"] == "K7P4"
    live = [event for event in events if event["event"] == "compare_variant_round"]
    assert [event["round"] for event in live] == list(range(1, 9))
    assert live[-1]["comparison"]["rows"] == section["rows"] and "rounds" not in live[-1]["comparison"]


def test_stop_keeps_completed_rounds(monkeypatch):
    stop = asyncio.Event()

    def progress(event):
        if event["event"] == "compare_variant_round" and event["round"] == 3:
            stop.set()

    _, report = compare(monkeypatch, rounds=10, progress=progress, stop=stop)
    section = report.observations["compare_variant"]
    assert section["rounds_completed"] == 3 and section["rounds_text"] == "3 of 10 rounds completed"
    assert section["rows"][1]["verdicts"]["first_output"]["rounds"] == 3
    assert section["rows"][1]["verdicts"]["first_output"]["reason"] == "Too few rounds"
    assert report.overall == "skipped"


def test_cache_not_reported_and_reply_not_saved(monkeypatch, tmp_path):
    from giraffe.reporting import write_report

    _, report = compare(monkeypatch, rounds=3, save_answers=False)
    section = report.observations["compare_variant"]
    assert section["rows"][1]["verdicts"]["cache"]["text"] == "Cache use not reported"
    assert section["rows"][0]["uncached_input_tokens"] is None
    result = section["rounds"][0]["results"][0]
    assert result["reply"] is None and result["reply_saved"] is False
    lines = cv.comparison_lines(section, replies=True)
    assert "      Reply not saved" in lines and "3 of 3 rounds completed · Cache use not reported" in lines
    write_report(report, tmp_path)
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["requests"] and all(not item.get("output") for item in saved["requests"])
    assert all(result["reply"] is None for item in saved["observations"]["compare_variant"]["rounds"]
               for result in item["results"])


def record(fixture, number, position, **values):
    return RequestRecord(id=f"{fixture}-{number}", target="local", fixture_id=f"pack:{fixture}",
                         scenario="pack_control", check_ids=["correctness"], started_at="now",
                         workload={"case_id": fixture, "compare_round": number, "compare_position": position},
                         **{"status": "completed", "valid": True, **values})


def test_errors_tool_calls_and_answer_verdicts():
    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = []
    for number in (1, 2, 3):
        records.append(record("refund", number, 0, score=True, first_output_ms=100.0, last_output_ms=190.0,
                              completion_tokens=10, elapsed_ms=200.0, input_tokens=50, cached_prompt_tokens=40))
    records.append(record("refund.v2", 1, 1, status="timeout", valid=False, error="timed out"))
    records.append(record("refund.v2", 2, 1, score=False, tool_calls=[{"id": "c", "function": {"name": "f"}}],
                          elapsed_ms=50.0, input_tokens=60, cached_prompt_tokens=0))
    records.append(record("refund.v2", 3, 1, score=True, first_output_ms=80.0, first_reasoning_ms=20.0,
                          last_output_ms=120.0, completion_tokens=11, elapsed_ms=130.0, input_tokens=60,
                          cached_prompt_tokens=50, reasoning_tokens=5))
    records.append(record("refund", 4, 0, status="cancelled", valid=False))  # partial round: left out
    section = cv.build_comparison(config, records)
    reference, variant = section["rows"]
    assert section["rounds_completed"] == 3 and [item["complete"] for item in section["rounds"]] == [True] * 3 + [False]
    assert reference["time_per_output_token_ms"] == 10.0 and reference["uncached_input_tokens"] == 10
    assert variant["answers"] == {"replies": 3, "errors": 1, "tool_call_replies": 1, "scored": 2, "correct": 1, "not_scored": 0,
                                  "text": "1/2 correct"}
    # First output of either kind (reasoning came first); a tool-call reply has none.
    assert variant["first_output_ms"] == 20.0 and variant["time_per_output_token_ms"] == 10.0
    assert variant["reasoning_tokens"] == 5
    verdicts = variant["verdicts"]
    assert verdicts["answers"]["text"] == "Fewer correct answers (1/2 vs 3/3)"
    assert verdicts["first_output"]["rounds"] == 1 and verdicts["first_output"]["won"] == "won 1 of 1 rounds"
    assert verdicts["cache"]["text"] == "Cache reuse differed in 1 of 2 rounds"
    timeout = next(item for item in section["rounds"][0]["results"] if item["question"] == "refund.v2")
    assert timeout["error"] == "timed out" and timeout["total_ms"] is None
    tool = next(item for item in section["rounds"][1]["results"] if item["question"] == "refund.v2")
    assert tool["answered_with_tool_call"] and tool["first_output_ms"] is None
    lines = cv.comparison_lines(section, replies=True)
    # A request cut by Stop is cancelled and not received; an error without a reply is not received either.
    assert "  [0] refund · cancelled · first output not measured · total not measured" in lines
    assert "      Cancelled (cancelled) · Not received" in lines
    assert "      Error: timed out · Not received" in lines


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_cancelled_request_is_not_received_and_runs_filter_by_kind():
    from tests.test_ux_results import run_render_checks

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record(name, number, position, score=True, elapsed_ms=10.0, input_tokens=5)
               for number in (1, 2, 3) for position, name in enumerate(("refund", "refund.v2"))]
    records.append(record("refund", 4, 0, status="cancelled", valid=False, error="cancelled by user"))
    saved = json.loads(RunReport(
        run_id="r1", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
        overall="skipped", manifest={"config": config.model_dump(mode="json")}, requests=records,
        observations={"compare_variant": cv.build_comparison(config, records)}).model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + r""";
state.detail={id:'r1',state:'completed',kind:'compare_variant',report:saved};renderDetail();
const main=document.querySelector('#main');
const head=Array.from(main.querySelectorAll('.compare-table thead tr:first-child th'),th=>th.textContent.trim());
assert.deepEqual(head.slice(0,3).map(text=>text.split(/\s/)[0]),['Question','Answers','Verdicts']);
assert.match(main.querySelector('tr[data-compare-question="refund.v2"] th .compare-change').textContent,/edited/);
assert.equal(main.querySelector('tr[data-compare-question="refund"] th .compare-change'),null);
const rounds=main.querySelectorAll('.compare-round');
const cut=rounds[rounds.length-1].textContent;
assert.match(cut,/Cancelled/);assert.match(cut,/Not received/);
assert.doesNotMatch(cut,/Empty reply|not measured tokens/);
assert.match(rounds[0].textContent,/input 5 tokens · output not measured/);
assert.doesNotMatch(main.innerHTML,/not measured tokens/);
state.runs=[{id:'a',kind:'compare_variant',state:'completed',abort_reason:'stopped',targets:[]},
  {id:'b',kind:'compare_variant',state:'completed',overall:'skipped',targets:[]},
  {id:'c',kind:'compare_variant',state:'completed',overall:'blocked',targets:[]},
  {id:'d',state:'completed',overall:'pass',targets:[]}];
state.historySearch='';state.filter='compare_variant';
assert.equal(filteredRuns().map(run=>run.id).join(','),'a,b,c');
state.filter='stopped';assert.equal(filteredRuns().map(run=>run.id).join(','),'a');
""", dom=True)


def test_answer_verdict_texts():
    exact, judge = case("a"), case("b", scorer="judge", expected="Yes")
    from giraffe.models import RequestPackCase

    first, other = RequestPackCase.model_validate(exact), RequestPackCase.model_validate(judge)
    counts = {"correct": 4, "scored": 5}
    assert cv._answer_verdict(first, other, counts, counts)["text"] == "Different answer checks"
    none = RequestPackCase.model_validate(case("n", scorer="none", expected=None))
    assert cv._answer_verdict(none, none, counts, counts)["text"] == "Not checked"
    assert cv._answer_verdict(first, first, counts, {"correct": 0, "scored": 0})["text"] == "Unknown"
    assert cv._answer_verdict(first, first, counts, {"correct": 5, "scored": 5})["text"] == \
        "More correct answers (5/5 vs 4/5)"


# Exclusions

def compare_report(**changes):
    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record(name, number, position, score=True, elapsed_ms=10.0)
               for number in (1, 2, 3) for position, name in enumerate(("refund", "refund.v2"))]
    return RunReport(run_id="r1", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
                     overall="skipped", manifest={"config": config.model_dump(mode="json")}, requests=records,
                     observations={"compare_variant": cv.build_comparison(config, records)}, **changes)


def save(tmp_path, report, name="run"):
    directory = tmp_path / name
    directory.mkdir(parents=True)
    (directory / "report.json").write_text(report.model_dump_json())
    return directory / "report.json"


def test_never_a_baseline(tmp_path):
    from giraffe.baselines import save_named_baseline
    from giraffe.reporting import compare_baseline, save_baseline_report

    report = compare_report()
    path = save(tmp_path, report)
    with pytest.raises(ValueError, match="A Compare variant run cannot be a baseline"):
        save_named_baseline(tmp_path, path, "fast")
    with pytest.raises(ValueError, match="cannot be a baseline"):
        save_baseline_report(path, tmp_path / "baseline.json")
    with pytest.raises(ValueError, match="cannot be a baseline"):
        compare_baseline(report.model_copy(update={"manifest": {"config": {}}}), report)
    assert not (tmp_path / "baseline.json").exists()


def test_never_feeds_latency_or_failed_answer_history(tmp_path):
    from giraffe.latency import latency_summary, load_observations
    from giraffe.storage import update_metadata

    report = compare_report()
    assert latency_summary(report)["targets"] == []
    path = save(tmp_path, report)
    (path.parent / ".web.json").write_text(json.dumps({"id": "run", "state": "completed"}))
    update_metadata(path.parent, {"latency_summary": latency_summary(report)})
    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    assert load_observations(tmp_path, config) == {"local": []}


def test_cli_baseline_save_refuses(tmp_path, capsys):
    path = save(tmp_path, compare_report())
    assert main(["baseline", "save", str(path), "--name", "x", "--runs-dir", str(tmp_path)]) == 4
    assert "A Compare variant run cannot be a baseline" in capsys.readouterr().err


# CLI

def write_config(tmp_path, **updates):
    values = draft(**updates).model_dump(mode="json")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    return path


def test_cli_dry_run_prints_counts_and_refusal(tmp_path, capsys):
    path = write_config(tmp_path, max_requests=10)
    arguments = ["compare-variant", "--config", str(path), "--target", "local", "--case", "refund.v2",
                 "--case", "refund.v3", "--rounds", "4", "--dry-run", "--runs-dir", str(tmp_path / "runs")]
    assert main(arguments) == 4
    out = capsys.readouterr().out
    assert "Send 12 requests (4 rounds × 3 questions, one at a time)" in out
    assert "Minimum rounds for a timing verdict with 2 questions compared: 7" in out
    assert "Cannot compare variant: 12 requests exceed the run's maximum of 10 requests (Max requests)." in out
    assert main([*arguments, "--output-format", "json"]) == 4
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "compare-variant" and result["preview"]["requests"] == 12
    assert not (tmp_path / "runs").exists()


def test_cli_refuses_before_sending(tmp_path, capsys, monkeypatch):
    endpoint = MemoryEndpoint(monkeypatch)
    path = write_config(tmp_path, max_requests=5)
    assert main(["compare-variant", "--config", str(path), "--target", "local", "--case", "refund.v2",
                 "--runs-dir", str(tmp_path / "runs")]) == 4
    assert "exceed the run's maximum of 5 requests (Max requests)" in capsys.readouterr().err
    assert endpoint.requests == []


@pytest.mark.realtime(reason="the CLI runs its own asyncio loop with real-loop timers")
def test_cli_compare_variant_and_report(tmp_path, capsys, monkeypatch):
    MemoryEndpoint(monkeypatch)
    path = write_config(tmp_path, max_requests=None)
    output = tmp_path / "runs" / "cmp"
    assert main(["compare-variant", "--config", str(path), "--target", "local", "--case", "refund.v2",
                 "--rounds", "3", "--output", str(output), "--runs-dir", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert "Compare variant: refund vs 1 variant · local · 3 rounds" in out
    assert "3 of 3 rounds completed" in out and "Time to first output: Inconclusive (Too few rounds)" in out
    assert main(["report", str(output), "--replies"]) == 0
    text = capsys.readouterr().out
    assert "Round 1: " in text and 'Reply: "K7P4"' in text
    assert main(["report", str(output), "--output-format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["run_kind"] == "compare_variant"
    assert len(result["compare_variant"]["rounds"]) == 3
    assert result["compare_variant"]["rounds"][0]["results"][0]["reply"] == "K7P4"
    assert (output / "report.html").is_file()


# Web

@WEB_REALTIME
async def test_web_preview_start_listing_and_baseline_refusal(tmp_path, monkeypatch):
    MemoryEndpoint(monkeypatch)
    values = draft(max_requests=None).model_dump(mode="json")
    body = {"config": values, "target_name": "local", "fixture_ids": ["refund.v2"], "rounds": 3}
    async with browser(tmp_path) as ui:
        preview = await ui.post("/api/runs/compare-variant/preview", json=body)
        assert preview.status_code == 200, preview.text
        assert preview.json()["requests"] == 6 and preview.json()["minimum_rounds"] == 6
        limited = await ui.post("/api/runs/compare-variant", json={**body, "config": {**values, "max_requests": 5}})
        assert limited.status_code == 422 and "(Max requests)" in limited.json()["detail"]
        bad = await ui.post("/api/runs/compare-variant/preview", json={**body, "fixture_ids": ["other"]})
        assert bad.status_code == 422
        same = await ui.post("/api/runs/compare-variant/preview",
                             json={**body, "fixture_ids": ["refund.v2", "refund"], "reference": "refund"})
        assert same.json()["detail"] == "Question 'refund' is the reference; choose other questions to compare"
        started = await ui.post("/api/runs/compare-variant", json=body)
        assert started.status_code == 202, started.text
        identifier = started.json()["id"]
        detail = await finished(ui, identifier)
        assert detail["state"] == "completed" and detail["kind"] == "compare_variant"
        section = detail["report"]["observations"]["compare_variant"]
        assert section["rounds_text"] == "3 of 3 rounds completed"
        runs = (await ui.get("/api/runs")).json()["runs"]
        assert [run["kind"] for run in runs if run["id"] == identifier] == ["compare_variant"]
        # Comparing a Compare variant run with a baseline is refused like saving one (not an HTTP 500).
        compared = await ui.post(f"/api/runs/{identifier}/compare", json={"baseline_id": "any"})
        assert compared.status_code == 422 and compared.json()["detail"] == cv.NOT_A_BASELINE
        saved = await ui.post("/api/baselines", json={"run_id": identifier, "name": "fast"})
        assert saved.status_code == 422 and saved.json()["detail"] == "A Compare variant run cannot be a baseline."
        assert (await ui.get("/api/baselines")).json()["baselines"] == []
        saved_config = detail["report"]["manifest"]["config"]
        edited = (await ui.post("/api/config/draft", json=saved_config)).json()["config"]
        assert "compare_variant" not in edited
        refused = await ui.post("/api/runs", json={"config": saved_config})
        assert refused.status_code == 422 and "giraffe compare-variant" in refused.json()["detail"]
        copied = await ui.post("/api/config/cli", json={"config": saved_config})
        assert copied.status_code == 422
    assert Path(tmp_path / identifier / "report.html").exists()


def test_live_progress_keeps_the_latest_comparison_out_of_stored_events():
    from giraffe.web import _track_live_progress

    job = {"events": [], "conditions": {}}
    event = {"event": "compare_variant_round", "target": "local", "scenario": "pack_control", "round": 2,
             "rounds_planned": 10, "rounds_completed": 2, "comparison": {"rounds_completed": 2, "rows": []}}
    published = _track_live_progress(job, event, None)
    assert job["live_comparison"] == {"rounds_completed": 2, "rows": []}
    assert published["comparison"] == job["live_comparison"]  # the delta feed carries it
    assert "comparison" not in job["events"][-1] and job["progress"]["round"] == 2


# Review fixes

class RejectingEndpoint(MemoryEndpoint):
    """Every request is rejected by the server."""

    async def handle(self, request):
        self.requests.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "bad request"}})


class JSONOnlyEndpoint(MemoryEndpoint):
    """A server that cannot stream: it answers every request with plain JSON."""

    async def handle(self, request):
        payload = json.loads(request.content)
        self.streamed = [*getattr(self, "streamed", []), payload["stream"]]
        payload["stream"] = False
        return await super().handle(httpx.Request(request.method, request.url, json=payload))


def test_no_successful_replies_is_blocked(monkeypatch):
    endpoint = RejectingEndpoint(monkeypatch)
    config = cv.compare_config(draft(max_requests=None), target_name="local", questions=["refund.v2"], rounds=3)
    report = run_virtual(monkeypatch, runner.run_suite(config))
    section = report.observations["compare_variant"]
    assert endpoint.requests and section["successful_replies"] == 0
    assert report.overall == "blocked"
    assert section["rounds_text"].startswith("No successful replies · ")
    assert all(result["error"] for item in section["rounds"] for result in item["results"])  # errors stay listed
    from giraffe.summary_model import run_headline
    assert run_headline(report).startswith("Compare variant: No successful replies")
    # One successful reply is enough for an ordinary (no pass/fail) result.
    ok = compare_report()
    assert cv.without_verdict([], ok.observations["compare_variant"])[1] == "skipped"


@pytest.mark.realtime(reason="the CLI runs its own asyncio loop with real-loop timers")
def test_cli_no_successful_replies_exits_blocked(tmp_path, capsys, monkeypatch):
    RejectingEndpoint(monkeypatch)
    path = write_config(tmp_path, max_requests=None)
    assert main(["compare-variant", "--config", str(path), "--target", "local", "--case", "refund.v2",
                 "--rounds", "3", "--runs-dir", str(tmp_path / "runs")]) == 3
    out = capsys.readouterr().out
    assert out.startswith("BLOCKED  Compare variant: No successful replies")


def test_server_that_cannot_stream_resends_without_streaming(monkeypatch):
    endpoint = JSONOnlyEndpoint(monkeypatch)
    config = cv.compare_config(draft(max_requests=None), target_name="local", questions=["refund.v2"], rounds=3)
    report = run_virtual(monkeypatch, runner.run_suite(config))
    # The first request found it out and was sent once more; every later request was not streamed.
    assert endpoint.streamed == [True, False, False, False, False, False, False]
    assert len(report.requests) == 7
    section = report.observations["compare_variant"]
    assert section["rounds_completed"] == 3 and section["successful_replies"] == 6 and report.overall == "skipped"
    assert "1 request resent without streaming" in section["not_streamed"]
    assert sum(result["resent_without_streaming"] for item in section["rounds"] for result in item["results"]) == 1
    reference, variant = section["rows"]
    assert reference["answers"]["text"] == "3/3 correct" and variant["answers"]["text"] == "3/3 correct"
    assert reference["first_output_ms"] is None and variant["time_per_output_token_ms"] is None
    for key in ("first_output", "time_per_output_token"):
        assert variant["verdicts"][key]["verdict"] == "Inconclusive"
        assert variant["verdicts"][key]["reason"] == "Not measured"
    lines = cv.comparison_lines(section)
    assert any(line.startswith("The server cannot stream: 1 request resent") for line in lines)
    assert "  Time to first output: Inconclusive (Not measured) · won 0 of 0 rounds · " \
           "median difference not measured" in lines


def test_compare_settings_never_leak_into_ordinary_runs(tmp_path, capsys):
    from giraffe.dataset_import import try_example_config
    from giraffe.report_export import next_run

    saved = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3).model_dump(mode="json")
    assert ConfigDraft.model_validate(saved).compare_variant is None
    assert "compare_variant" not in ConfigDraft.model_validate(saved).model_dump(mode="json")
    assert try_example_config(ConfigDraft.model_validate(saved), "refund", "local").compare_variant is None
    with pytest.raises(ValueError, match="giraffe compare-variant"):
        cv.refuse_ordinary_run(saved)
    path = tmp_path / "compare.json"
    path.write_text(json.dumps(saved))
    assert main(["run", "--config", str(path), "--runs-dir", str(tmp_path / "runs")]) != 0
    assert "run it with giraffe compare-variant or Compare variant in Try one" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()
    result = next_run(compare_report(), tmp_path / "run", ["correctness"])
    assert result["from"] is None and result["portable"] is None


def test_reference_choice_errors_come_before_the_pack():
    with pytest.raises(ValueError) as error:
        cv.compare_config(draft(), target_name="local", questions=["refund.v2", "refund"], reference="refund")
    assert str(error.value) == "Question 'refund' is the reference; choose other questions to compare"
    with pytest.raises(ValueError) as error:
        cv.compare_config(draft(), target_name="local", questions=["refund.v2", "refund.v2"])
    assert str(error.value) == "Choose each question once"


@pytest.mark.parametrize("value,text", [(None, "not measured"), (0.004, "0.0040 ms"), (0.42, "0.42 ms"),
                                        (1.005, "1.01 ms"), (12.25, "12.3 ms"), (150.5, "151 ms"),
                                        (1234.5, "1,235 ms")])
def test_durations_use_one_rule(value, text):
    assert cv._ms(value) == text


def test_signed_durations_and_token_counts():
    assert cv._signed_ms(-0.004) == "<0.01 ms" and cv._signed_ms(0.07) == "+0.070 ms"
    assert cv._signed_ms(-0.00052) == "<0.01 ms" and cv._signed_ms(0.0) == "0.00 ms"
    assert cv._signed_ms(-0.01) == "−0.010 ms"
    assert cv._signed_ms(None) == "not measured"
    assert cv._tokens(1234567.0) == "1,234,567" and cv._tokens(2.5) == "3"


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_formats_durations_like_the_cli():
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    values = [0.004, 0.42, 1.005, 9.999, 12.25, 150.5, 1234.5, 0, -0.004, 0.07, -12.2, 1234567, 2.5]
    module = (Path(__file__).parents[1] / "src/giraffe/static/run-view.mjs").as_uri()
    script = (f"import {{compareMs,compareSigned,compareTokens}} from '{module}';"
              f"const values={json.dumps(values)};"
              "console.log(JSON.stringify({ms:values.map(compareMs),signed:values.map(compareSigned),"
              "tokens:values.map(compareTokens),missing:[compareMs(null),compareSigned(null),compareTokens(null)]}));")
    shown = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True,
                                      check=True).stdout)
    assert shown["ms"] == [cv._ms(value) for value in values]
    assert shown["signed"] == [cv._signed_ms(value) for value in values]
    assert shown["tokens"] == [cv._tokens(value) for value in values]
    assert shown["missing"] == ["not measured"] * 3


def test_performance_hides_token_timing_rows_for_compare_runs(monkeypatch):
    from giraffe.performance import build_performance, default_window_summaries

    _, report = compare(monkeypatch, rounds=3)
    target = build_performance(report)["targets"][0]
    assert not {"tpot", "generation_pace", "itl"} & set(target["summaries"][target["default_window"]]["kpis"])
    labels = [label for entry in default_window_summaries(report) for label, _ in entry.rows]
    labels += [label for entry in default_window_summaries(report) for group in entry.unavailable
               for label in group.metrics]
    assert labels and not any("TPOT" in label or "Generation pace" in label or "ITL" in label for label in labels)


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_verdict_columns_and_no_report_page():
    from tests.test_ux_results import run_render_checks

    saved = json.loads(compare_report().model_copy(update={"overall": "blocked"}).model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + r""";
state.detail={id:'r1',state:'completed',kind:'compare_variant',report:saved};renderDetail();
const main=document.querySelector('#main'),html=main.innerHTML;
const head=main.querySelectorAll('.compare-table thead tr');
assert.equal(head.length,2);
assert.deepEqual(Array.from(head[1].querySelectorAll('th'),th=>th.textContent.trim()),['First output','Per output token','Answers']);
const variant=main.querySelector('tr[data-compare-question="refund.v2"]');
assert.equal(variant.querySelectorAll('.compare-verdict-cell').length,3);
assert.match(variant.textContent,/median difference/);
assert.doesNotMatch(variant.textContent,/Cache use not reported|Cache reuse differed/);  // said once, under the table
assert.match(main.querySelector('.compare-variant').textContent,/Cache use not reported/);
assert.match(main.querySelector('.compare-variant-heading').getAttribute('class'),/blocked/);
assert.doesNotMatch(html,/data-action="rerun"/);
state.detail={id:'r2',state:'error',kind:'compare_variant',config:saved.manifest.config,error:'Runner failed'};renderDetail();
const page=document.querySelector('#main').innerHTML;
assert.doesNotMatch(page,/data-action="rerun"/);
assert.match(page,/Compare variant · Run/);
assert.match(page,/0 of 3 rounds completed/);
""", dom=True)


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_cache_line_sits_under_uncached_input_tokens():
    from tests.test_ux_results import run_render_checks

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record(name, number, position, score=True, elapsed_ms=10.0, input_tokens=50,
                      cached_prompt_tokens=40 if name == "refund" or number == 1 else 0)
               for number in (1, 2, 3) for position, name in enumerate(("refund", "refund.v2"))]
    saved = json.loads(compare_report().model_copy(update={
        "requests": records, "observations": {"compare_variant": cv.build_comparison(config, records)}}).model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + r""";
state.detail={id:'r1',state:'completed',kind:'compare_variant',report:saved};renderDetail();
const main=document.querySelector('#main');
const heads=Array.from(main.querySelectorAll('.compare-table thead tr:first-child th'),th=>th.textContent.trim());
const uncached=heads.findIndex(text=>text.startsWith('Uncached input tokens'));
assert.ok(uncached>0);
const variant=main.querySelector('tr[data-compare-question="refund.v2"]');
const cells=Array.from(variant.querySelectorAll('td'));
const note=variant.querySelector('.compare-cache-note');
assert.equal(note.textContent,'Cache reuse differed in 2 of 3 rounds');
assert.equal(cells.findIndex(cell=>cell.querySelector('.compare-cache-note')),uncached+1);  // after the row th; Verdicts spans three cells
assert.doesNotMatch(Array.from(variant.querySelectorAll('.compare-verdict-cell'),cell=>cell.textContent).join(' '),/Cache/);
assert.equal(main.querySelector('tr[data-compare-question="refund"] .compare-cache-note'),null);
""", dom=True)


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_choice_reads_bounds_from_the_schema():
    from tests.test_ux_results import run_render_checks

    run_render_checks(r"""
const html=renderCompareChoice({fixture_id:'a'},{root:'a',members:['a','a.v2','a.v3']});
assert.match(html,/Questions to send <span class="hint">up to 10</);
assert.match(html,/min="3" max="30" step="1" value="10"/);
""")


# Second review round

def test_recovered_run_keeps_completed_rounds(tmp_path):
    from giraffe.evidence import EvidenceWriter, recover_evidence

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=30)
    writer = EvidenceWriter(tmp_path, {"config": config.model_dump(mode="json")}, run_id="killed")
    for number in range(1, 20):
        for position, name in enumerate(("refund", "refund.v2")):
            writer.record_finished(record(name, number, position, score=True, elapsed_ms=10.0, input_tokens=5))
    writer.record_finished(record("refund", 20, 0, score=True, elapsed_ms=10.0))  # killed during round 20
    writer.close()  # the process disappears before the report is written
    report = recover_evidence(tmp_path, {})
    section = report.observations["compare_variant"]
    assert section["rounds_completed"] == 19 and section["rounds_text"] == "19 of 30 rounds completed"
    assert section["rows"][1]["answers"]["text"] == "19/19 correct"
    assert [item["complete"] for item in section["rounds"]][-2:] == [True, False]
    assert report.overall == "skipped" and report.checks == []  # no pass/fail result, as on a normal finish
    assert report.observations["interrupted"]
    assert "19 of 30 rounds completed" in cv.comparison_lines(section)[1]


def test_resend_without_streaming_is_outside_the_request_limit(monkeypatch):
    endpoint = JSONOnlyEndpoint(monkeypatch)
    config = cv.compare_config(draft(max_requests=6), target_name="local", questions=["refund.v2"], rounds=3)
    assert cv.preview(config)["refusal"] is None
    report = run_virtual(monkeypatch, runner.run_suite(config))
    assert len(endpoint.streamed) == 7  # 6 planned requests and the one resend
    section = report.observations["compare_variant"]
    assert section["rounds_text"] == "3 of 3 rounds completed" and section["successful_replies"] == 6
    counts = report.observations["request_counts"]
    assert counts["budget_counted"] == 6 and counts["budget_exempt_by_reason"] == {"stream_resend": 1}


def test_reasoning_that_used_up_the_output_limit_keeps_first_output():
    from giraffe.client import REASONING_BUDGET_ERROR

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record("refund", number, 0, score=True, first_output_ms=100.0, elapsed_ms=200.0, stream=True)
               for number in (1, 2, 3)]
    records += [record("refund.v2", number, 1, score=True, first_output_ms=90.0, elapsed_ms=150.0, stream=True)
                for number in (1, 2)]
    records.append(record("refund.v2", 3, 1, valid=False, stream=True, finish_reason="length", output="",
                          reasoning="thinking...", first_reasoning_ms=40.0, reasoning_tokens=64,
                          error=REASONING_BUDGET_ERROR))
    section = cv.build_comparison(config, records)
    variant = section["rows"][1]
    assert variant["answers"]["errors"] == 1 and section["successful_replies"] == 5  # still not successful
    assert variant["verdicts"]["first_output"]["rounds"] == 3  # the round's first output still counts
    result = next(item for item in section["rounds"][2]["results"] if item["question"] == "refund.v2")
    assert result["outcome"] == "budget_exhausted" and result["first_output_ms"] == 40.0
    assert result["total_ms"] is None and result["error"] == REASONING_BUDGET_ERROR
    text = cv.comparison_lines(section, replies=True)
    assert f"      Error: {REASONING_BUDGET_ERROR} · Reasoning budget exhausted" in text
    assert not any("Not received" in line for line in text)


def test_cache_omitted_in_some_rounds_counts_as_zero():
    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record("refund", number, 0, score=True, elapsed_ms=10.0, input_tokens=50,
                      cached_prompt_tokens=40 if number == 1 else None) for number in (1, 2, 3)]
    records += [record("refund.v2", number, 1, score=True, elapsed_ms=10.0, input_tokens=60) for number in (1, 2, 3)]
    reference, variant = cv.build_comparison(config, records)["rows"]
    assert variant["verdicts"]["cache"]["text"] == "Cache reuse differed in 1 of 3 rounds"
    assert reference["uncached_input_tokens"] == 50 and variant["uncached_input_tokens"] == 60
    # Never reported in any round: still "Cache use not reported".
    plain = [record.model_copy(update={"cached_prompt_tokens": None}) for record in records]
    assert cv.build_comparison(config, plain)["rows"][1]["verdicts"]["cache"]["text"] == cv.CACHE_NOT_REPORTED


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_reasoning_budget_reply_is_not_not_received():
    from giraffe.client import REASONING_BUDGET_ERROR
    from tests.test_ux_results import run_render_checks

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record(name, number, position, score=True, elapsed_ms=10.0, input_tokens=5)
               for number in (1, 2, 3) for position, name in enumerate(("refund", "refund.v2"))]
    records[-1] = record("refund.v2", 3, 1, valid=False, stream=True, finish_reason="length", output="",
                         reasoning="thinking...", first_reasoning_ms=40.0, error=REASONING_BUDGET_ERROR)
    saved = json.loads(RunReport(
        run_id="r1", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
        overall="skipped", manifest={"config": config.model_dump(mode="json")}, requests=records,
        observations={"compare_variant": cv.build_comparison(config, records)}).model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + r""";
state.detail={id:'r1',state:'completed',kind:'compare_variant',report:saved};renderDetail();
const rounds=document.querySelector('#main').querySelectorAll('.compare-round');
const last=rounds[rounds.length-1].textContent;
assert.match(last,/Reasoning budget exhausted/);assert.match(last,/first output 40/);
assert.doesNotMatch(last,/Not received/);
""", dom=True)


def test_resend_is_listed_as_exempt_in_summary_report_and_ci_output(monkeypatch, tmp_path, capsys):
    from giraffe.ci_output import write_junit, write_summary_md
    from giraffe.reporting import request_count_lines, write_report

    JSONOnlyEndpoint(monkeypatch)
    config = cv.compare_config(draft(max_requests=None), target_name="local", questions=["refund.v2"], rounds=3)
    report = run_virtual(monkeypatch, runner.run_suite(config))
    assert request_count_lines(report)[-1] == "Exempt: 1 Compare variant resend without streaming"
    write_report(report, tmp_path / "run")
    write_junit(report, tmp_path / "junit.xml")
    write_summary_md(report, tmp_path / "summary.md")
    assert "Requests: 7 sent · 6 counted toward the limit · 1 exempt" in (tmp_path / "summary.md").read_text()
    assert (tmp_path / "junit.xml").is_file()
    capsys.readouterr()
    assert main(["report", str(tmp_path / "run")]) == 0
    out = capsys.readouterr().out
    assert "Requests: 7 sent · 6 counted toward the limit · 1 exempt" in out
    assert "The server cannot stream: 1 request resent without streaming" in out


@pytest.mark.realtime(reason="the CLI runs its own asyncio loop with real-loop timers")
def test_cli_compare_variant_prints_results_when_the_server_cannot_stream(tmp_path, capsys, monkeypatch):
    JSONOnlyEndpoint(monkeypatch)
    path = write_config(tmp_path, max_requests=None)
    assert main(["compare-variant", "--config", str(path), "--target", "local", "--case", "refund.v2",
                 "--rounds", "3", "--output", str(tmp_path / "run"), "--runs-dir", str(tmp_path / "runs")]) == 0
    captured = capsys.readouterr()
    assert "stream_resend" not in captured.err
    assert "refund.v2 · message [0] edited" in captured.out


def test_storage_limit_also_drops_compare_reply_copies(tmp_path):
    from giraffe.reporting import write_report

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    long = "K7P4 " + "x" * 20000
    records = [record(name, number, position, score=True, output=long, elapsed_ms=10.0, input_tokens=5)
               for number in (1, 2, 3) for position, name in enumerate(("refund", "refund.v2"))]
    section = cv.build_comparison(config, records)
    report = RunReport(run_id="r", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
                       overall="skipped", manifest={"config": config.model_dump(mode="json")}, requests=records,
                       checks=[], observations={"compare_variant": section})
    write_report(report, tmp_path / "full")
    full = (tmp_path / "full" / "report.json").stat().st_size
    # Room for the metadata but not for the six replies held twice.
    write_report(report, tmp_path / "run", max_run_storage=full - 100_000)
    saved = json.loads((tmp_path / "run" / "report.json").read_text())
    assert (tmp_path / "run" / "report.json").stat().st_size <= full - 100_000
    storage = saved["manifest"]["storage"]
    assert storage["reason"] == "Response bodies omitted to fit the per-run JSON limit on disk."
    kept = saved["observations"]["compare_variant"]
    results = [result for item in kept["rounds"] for result in item["results"]]
    removed = [result for result in results if not result["reply_saved"]]
    assert removed and all(result["reply"] is None for result in removed)
    assert len(removed) == storage["response_bodies_omitted"]
    assert kept["rows"] == json.loads(json.dumps(section["rows"]))
    assert all("score" in result and result["total_ms"] == 10.0 for result in results)
    # The in-memory report (used for report.html) keeps its replies.
    assert all(result["reply"] == long for item in report.observations["compare_variant"]["rounds"]
               for result in item["results"])
    assert "Reply not saved" in "\n".join(cv.comparison_lines(kept, replies=True))


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_answers_cell_and_not_streamed_line_match_the_cli():
    from tests.test_ux_results import run_render_checks

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record("refund", n, 0, score=True, elapsed_ms=10.0, input_tokens=5) for n in (1, 2, 3)]
    records += [record("refund.v2", 1, 1, status="timeout", valid=False, error="timed out"),
                record("refund.v2", 2, 1, status="failed", valid=False, error="HTTP 500"),
                record("refund.v2", 3, 1, score=False, tool_calls=[{"id": "c", "function": {"name": "f", "arguments": "{}"}}])]
    records[0].workload["compare_resent"] = True
    section = cv.build_comparison(config, records)
    cli = cv.comparison_lines(section)
    assert "  Answers: 0/1 correct · 2 errors · 1 answered with a tool call · " in "\n".join(cli)
    assert section["not_streamed"] + "." in cli
    saved = json.loads(RunReport(
        run_id="r1", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
        overall="skipped", manifest={"config": config.model_dump(mode="json")}, requests=records, checks=[],
        observations={"compare_variant": section}).model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + r""";
state.detail={id:'r1',state:'completed',kind:'compare_variant',report:saved};renderDetail();
const main=document.querySelector('#main');
const answers=[...main.querySelectorAll('.compare-answers')].map(cell=>cell.textContent);
assert.deepEqual(answers,['3/3 correct','0/1 correct · 2 errors · 1 answered with a tool call']);
const hints=[...main.querySelectorAll('.compare-body > p.hint')].map(p=>p.textContent);
assert.ok(hints.includes('The server cannot stream: 1 request resent without streaming; first output and time per output token are not measured.'));
const body=main.querySelector('.compare-body').innerHTML;
assert.ok(body.indexOf('The server cannot stream')<body.indexOf('compare-table'));
""", dom=True)


def test_cli_dry_run_warns_when_max_duration_has_no_estimate(tmp_path, capsys):
    path = write_config(tmp_path, max_requests=None, max_duration_seconds=60)
    assert main(["compare-variant", "--config", str(path), "--target", "local", "--case", "refund.v2",
                 "--rounds", "3", "--dry-run", "--runs-dir", str(tmp_path / "runs")]) == 0
    assert ("Warning: No latency estimate from earlier runs: the run's maximum duration (60 s, Max duration) may "
            "stop the comparison early; completed rounds are kept.") in capsys.readouterr().out


# Review round 3 (R3-308-1..4)

LOOKUP = [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"capitals"}'}}]


def review_records():
    """Round 1: the variant answered with text and a tool call. Round 2: the variant hit the output limit
    (ok, unscored). Round 3: the variant errored after streaming part of a reply."""
    records = [record("refund", n, 0, score=True, elapsed_ms=10.0, input_tokens=5) for n in (1, 2, 3)]
    records += [record("refund.v2", 1, 1, score=None, output="Let me look that up.", tool_calls=LOOKUP,
                       elapsed_ms=10.0, input_tokens=5),
                record("refund.v2", 2, 1, score=None, output="K7", finish_reason="length", elapsed_ms=10.0,
                       input_tokens=5),
                record("refund.v2", 3, 1, status="failed", valid=False, error="stream broke", output="K7")]
    return records


def review_section(save_answers=True):
    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3,
                               save_answers=save_answers)
    return config, cv.build_comparison(config, review_records())


def test_tool_call_reply_text_not_scored_and_reply_not_saved_in_cli():
    _, section = review_section()
    lines = cv.comparison_lines(section, replies=True)
    # R3-308-1: both the calls and the text, calls first (as in the request views).
    assert '      Answered with a tool call: lookup({"q":"capitals"}) · Reply: "Let me look that up."' in lines
    # R3-308-2: a reply cut off by the output limit is counted, not dropped.
    variant = section["rows"][1]["answers"]
    assert variant["not_scored"] == 2 and variant["text"] == "0/0 correct · 2 not scored"
    assert section["rows"][0]["answers"]["text"] == "3/3 correct"
    assert "  Answers: 0/0 correct · 2 not scored · 1 error · 1 answered with a tool call · Unknown" in lines
    # R3-308-4: an errored request that streamed output was received; with Save answers off it was not kept.
    assert "      Error: stream broke" in lines
    _, unsaved = review_section(save_answers=False)
    assert "      Error: stream broke · Reply not saved" in cv.comparison_lines(unsaved, replies=True)


def test_storage_trim_keeps_errored_reply_received(tmp_path):
    from giraffe.reporting import _without_compare_reply

    config, section = review_section()
    report = RunReport(run_id="r", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
                       overall="skipped", manifest={"config": config.model_dump(mode="json")},
                       requests=review_records(), checks=[], observations={"compare_variant": section})
    assert _without_compare_reply(report, "refund.v2-3")
    lines = cv.comparison_lines(report.observations["compare_variant"], replies=True)
    assert "      Error: stream broke · Reply not saved" in lines and not any("Not received" in line for line in lines)


def test_cache_reuse_means_more_than_half_of_the_input_cached():
    # Live llama.cpp numbers: it always reuses the shared chat-template prefix, so cached > 0 every time.
    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record("refund", n, 0, score=True, elapsed_ms=10.0, input_tokens=31, cached_prompt_tokens=7)
               for n in (1, 2, 3)]
    records += [record("refund.v2", n, 1, score=True, elapsed_ms=10.0, input_tokens=47,
                       cached_prompt_tokens=46 if n < 3 else 23) for n in (1, 2, 3)]
    variant = cv.build_comparison(config, records)["rows"][1]
    assert variant["verdicts"]["cache"]["text"] == "Cache reuse differed in 2 of 3 rounds"  # 23 of 47 is not reuse


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_tool_call_reply_not_scored_and_reply_not_saved_match_the_cli():
    from giraffe.reporting import _without_compare_reply
    from tests.test_ux_results import run_render_checks

    config, section = review_section()
    report = RunReport(run_id="r1", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
                       overall="skipped", manifest={"config": config.model_dump(mode="json")},
                       requests=review_records(), checks=[], observations={"compare_variant": section})
    saved = json.loads(report.model_dump_json())
    _without_compare_reply(report, "refund.v2-3")
    trimmed = json.loads(report.model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + ";const trimmed=" + json.dumps(trimmed) + r""";
const variantReply=(report,round)=>{state.detail={id:'r1',state:'completed',kind:'compare_variant',report};
  renderDetail();
  const main=document.querySelector('#main');
  return {main,text:main.querySelectorAll('.compare-round')[round].querySelectorAll('.compare-reply')[1].textContent};};
let {main,text}=variantReply(saved,0);
assert.equal(text,'lookup({"q":"capitals"})\n\nLet me look that up.');
const answers=[...main.querySelectorAll('.compare-answers')].map(cell=>cell.textContent);
assert.deepEqual(answers,['3/3 correct','0/0 correct · 2 not scored · 1 error · 1 answered with a tool call']);
assert.equal(variantReply(saved,2).text,'K7');
assert.equal(variantReply(trimmed,2).text,'Reply not saved');
""", dom=True)


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_text_and_tool_call_cut_at_length_is_not_scored_not_a_tool_call_reply():
    # fixtures.tool_call_reply: a call cut off by the output limit follows the truncation rules.
    from giraffe.fixtures import TRUNCATED_ANSWER
    from tests.test_ux_results import run_render_checks

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    cut = [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"cap'}}]
    records = [record("refund", n, 0, score=True, elapsed_ms=10.0, input_tokens=5) for n in (1, 2, 3)]
    records += [record("refund.v2", n, 1, score=None, score_message=TRUNCATED_ANSWER, output="Let me look",
                       tool_calls=cut, finish_reason="length", stream=True, first_output_ms=4.0,
                       elapsed_ms=10.0, input_tokens=5) for n in (1, 2, 3)]
    section = cv.build_comparison(config, records)
    answers = section["rows"][1]["answers"]
    assert answers["tool_call_replies"] == 0 and answers["not_scored"] == 3
    result = section["rounds"][0]["results"][1]
    assert not result["answered_with_tool_call"] and result["first_output_ms"] == 4.0
    lines = cv.comparison_lines(section, replies=True)
    assert "  Answers: 0/0 correct · 3 not scored · Unknown" in lines
    assert '      Tool call cut off at the output limit: lookup({"q":"cap) · Reply: "Let me look"' in lines
    assert not any("answered with a tool call" in line.lower() for line in lines)
    saved = json.loads(RunReport(
        run_id="r1", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
        overall="skipped", manifest={"config": config.model_dump(mode="json")}, requests=records,
        observations={"compare_variant": section}).model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + r""";
state.detail={id:'r1',state:'completed',kind:'compare_variant',report:saved};renderDetail();
const main=document.querySelector('#main');
const answers=[...main.querySelectorAll('.compare-answers')].map(cell=>cell.textContent);
assert.deepEqual(answers,['3/3 correct','0/0 correct · 3 not scored']);
const result=main.querySelectorAll('.compare-round')[0].querySelectorAll('.compare-result')[1].textContent;
assert.match(result,/Unscored/);assert.doesNotMatch(result,/Answered with a tool call/);
""", dom=True)


# UI/UX review of PR 308

@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_change_after_input_keeps_the_preview_so_one_click_sends():
    from tests.test_ux_results import run_render_checks

    run_render_checks(r"""
let choices={target_name:'local',reference:'a',fixture_ids:['a.v2'],rounds:3,save_answers:true};
compareChoices=()=>choices;renderComparePreview=()=>{};
const draft={compare:{sequence:0,preview:null,pending:false,error:''}};state.datasetTry=draft;
syncCompareChoice();assert.equal(draft.compare.sequence,1);assert.equal(draft.compare.pending,true);
draft.compare.pending=false;draft.compare.preview={requests:6};
// The blur after typing fires change with the same choices: the preview (and the enabled button) stay.
syncCompareChoice();assert.equal(draft.compare.sequence,1);assert.deepEqual(draft.compare.preview,{requests:6});
choices={...choices,rounds:4};syncCompareChoice();
assert.equal(draft.compare.sequence,2);assert.equal(draft.compare.preview,null);
""", dom=True)


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_enter_in_compare_fields_never_sends_one_request():
    from tests.test_ux_results import run_render_checks

    run_render_checks(r"""
let started=0;startCompareVariant=()=>{started++;};
document.querySelector('#main').innerHTML='<form id="dataset-try-form"><section id="compare-variant-choice"><input id="rounds" name="compare_rounds" type="number"><button type="button" data-action="compare-variant">Send 6 requests</button></section><button type="submit">Send one request</button></form>';
const press=target=>{let prevented=false;listeners.keydown({key:'Enter',target,preventDefault(){prevented=true;}});return prevented;};
const rounds=document.querySelector('#rounds'),button=document.querySelector('[data-action="compare-variant"]');
assert.equal(press(rounds),true);assert.equal(started,1);
button.disabled=true;assert.equal(press(rounds),true);assert.equal(started,1);
""", dom=True)


@pytest.mark.realtime(reason="runs the browser modules in a node subprocess")
def test_ui_results_table_fits_neutral_same_verdict_labels_and_answers_help():
    from tests.test_ux_results import run_render_checks

    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    records = [record(name, number, position, score=True, elapsed_ms=10.0, input_tokens=5, cached_prompt_tokens=4)
               for number in (1, 2, 3) for position, name in enumerate(("refund", "refund.v2"))]
    section = cv.build_comparison(config, records)
    assert section["rows"][1]["verdicts"]["answers"]["verdict"] == "Same"
    section["judge_requests"] = {"completed": 2, "planned": 3, "errors": 0}
    saved = json.loads(RunReport(
        run_id="r1", started_at="2026-12-06T00:00:00+00:00", finished_at="2026-12-06T00:01:00+00:00",
        overall="skipped", manifest={"config": config.model_dump(mode="json")}, requests=records,
        observations={"compare_variant": section}).model_dump_json())
    run_render_checks("const saved=" + json.dumps(saved) + r""";
state.detail={id:'r1',state:'completed',kind:'compare_variant',report:saved};renderDetail();
const main=document.querySelector('#main');
const box=main.querySelector('.compare-table');
assert.equal(box.getAttribute('tabindex'),'0');assert.equal(box.getAttribute('role'),'region');
assert.equal(box.getAttribute('aria-label'),'Compare variant results');
const same=[...main.querySelectorAll('.compare-verdict')].find(pill=>/^Same/.test(pill.textContent));
assert.match(same.getAttribute('class'),/status measured/);
assert.match(main.querySelector('#field-compare_answers-help-text').textContent,/output limit/);
assert.match(main.innerHTML,/AI evaluator requests: 2 of 3/);
assert.match(main.querySelector('.compare-round').textContent,/uncached 1 token ·/);
const pick=main.querySelector('#condition-selection .eyebrow');
assert.equal(pick.textContent,'Individual requests');
""", dom=True)
    css = (Path(__file__).parents[1] / "src/giraffe/static/styles.css").read_text()
    assert ".compare-th { display: inline; }" in css  # headers wrap with their i button instead of widening columns
    assert "min-width: 96px; max-width: 150px;" in css


def test_cli_wording_matches_the_ui():
    config = cv.compare_config(draft(), target_name="local", questions=["refund.v2"], rounds=3)
    preview = {"reference": "refund", "variants": 1, "rounds": 3, "requests": 6, "questions": ["refund", "refund.v2"],
               "judge_requests": 3, "minimum_rounds": 6, "save_answers": True, "warnings": [], "refusal": None}
    assert "AI evaluator requests: 3 (separate from the request count)" in cv.preview_lines(config, preview)
    records = [record(name, number, position, score=True, elapsed_ms=10.0, input_tokens=5, cached_prompt_tokens=4)
               for number in (1, 2, 3) for position, name in enumerate(("refund", "refund.v2"))]
    text = "\n".join(cv.comparison_lines(cv.build_comparison(config, records)))
    assert "input 5 tokens · uncached 1 token" in text and "1 tokens" not in text
    assert "output limit" in cv.DEFINITIONS["answers"]
    root = Path(__file__).parents[1] / "src/giraffe"
    for path in ("static/app.js", "static/run-view.mjs", "compare_variant.py", "capabilities.py"):
        assert not {"AI judge requests", "AI evaluation requests"} & {
            phrase for phrase in ("AI judge requests", "AI evaluation requests") if phrase in (root / path).read_text()}
