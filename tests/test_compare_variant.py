"""Compare variant: verdict statistics, run projection, shuffled rounds, results, exclusions, CLI and web."""

import asyncio
import json
from pathlib import Path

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
    assert variant["answers"] == {"replies": 3, "errors": 1, "tool_call_replies": 1, "scored": 2, "correct": 1,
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
        started = await ui.post("/api/runs/compare-variant", json=body)
        assert started.status_code == 202, started.text
        identifier = started.json()["id"]
        detail = await finished(ui, identifier)
        assert detail["state"] == "completed" and detail["kind"] == "compare_variant"
        section = detail["report"]["observations"]["compare_variant"]
        assert section["rounds_text"] == "3 of 3 rounds completed"
        runs = (await ui.get("/api/runs")).json()["runs"]
        assert [run["kind"] for run in runs if run["id"] == identifier] == ["compare_variant"]
        saved = await ui.post("/api/baselines", json={"run_id": identifier, "name": "fast"})
        assert saved.status_code == 422 and saved.json()["detail"] == "A Compare variant run cannot be a baseline."
        assert (await ui.get("/api/baselines")).json()["baselines"] == []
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
