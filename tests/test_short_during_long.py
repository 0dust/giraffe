"""Short requests arriving after a long answer starts, with deterministic time."""

import asyncio
import json

import pytest
import yaml

from giraffe import load_test
from giraffe.models import RunConfig
from giraffe.runner import _Run
from tests.reasons import assert_reasons
from tests.test_load_test_phase_a import TARGET, record
from tests.virtual_clock import run_virtual


pytestmark = pytest.mark.usefixtures("local_tokenizer")


def configuration(mode="short_during_long"):
    settings = yaml.safe_load("""
checks: [load]
max_memory_mb: 0
load_test:
  workloads:
    combinations: {enabled: false}
    interference: {enabled: true}
  patterns:
    concurrent: {enabled: true, levels: [2]}
    constant: {enabled: false}
  pass_criteria:
    min_valid_responses: 1
    max_first_answer_ms: 1000
    max_completion_ms: 1000
""")
    settings["targets"] = [TARGET]
    if mode is not None:
        settings["load_test"]["workloads"]["interference"]["mode"] = mode
    result = RunConfig.model_validate(settings)
    result.load_test.schedule.duration_seconds = 1
    return result


class StreamingClient:
    def __init__(self, *, queued=False, buffered=False, early=False, missing_usage=False,
                 short_durations=(.005, .005)):
        self.queued, self.buffered, self.early, self.missing_usage = queued, buffered, early, missing_usage
        self.short_durations = short_durations
        self.calls, self.long_answers, self.dispatch_chunks = [], [], []

    async def execute(self, spec, first_output_event=None):
        loop = asyncio.get_running_loop()
        start = loop.time()
        shape, phase = spec.load_point["shape"], spec.load_point["phase"]
        active = [item for item in self.long_answers if item["started"] and not item["done"].is_set()]
        self.calls.append((shape, phase, bool(active)))
        if shape == "short_short" and phase == "probe":
            self.dispatch_chunks.append(min(item["progress"].chunks for item in active))
        if shape == "short_long":
            state = {"started": False, "done": asyncio.Event(), "progress": first_output_event}
            self.long_answers.append(state)
            await asyncio.sleep(.005)
            state["started"] = True
            first = (loop.time() - start) * 1000
            if not self.buffered:
                first_output_event.set()
                first_output_event.on_answer_chunk()
            for _ in range(1 if self.buffered else 9):
                await asyncio.sleep(.01)
                if not self.buffered:
                    first_output_event.on_answer_chunk()
            if self.buffered:
                first_output_event.set()
                first_output_event.on_answer_chunk()
            first_output_event.on_stream_finished()
            state["done"].set()
        else:
            if self.queued and active:
                await asyncio.gather(*(item["done"].wait() for item in active))
            await asyncio.sleep(self.short_durations[phase == "probe"])
            first = (loop.time() - start) * 1000 - 1
        elapsed = (loop.time() - start) * 1000
        result = record().model_copy(update={
            "id": f"r{len(self.calls)}-{start}", "fixture_id": spec.fixture_id,
            "scenario": spec.scenario, "load_point": spec.load_point,
            "elapsed_ms": elapsed, "first_output_ms": first,
            "last_output_ms": elapsed, "stream_end_ms": elapsed,
            "answer_chunks": 1 if self.buffered and shape == "short_long" else 10,
            "answer_reads": 1 if self.buffered and shape == "short_long" else 10,
            "output_tokens": 64 if self.early else spec.max_tokens,
            "completion_tokens": 64 if self.early else spec.max_tokens,
            "input_tokens": 128, "stream": True, "requested_max_tokens": spec.max_tokens,
            "max_stream_gap_ms": 10, "answer_chars": 20, "output_chars": 20,
            "first_read_answer_chars": 2,
            "output": "K7P4",
        })
        if self.missing_usage and shape == "short_long":
            result.output_tokens = result.completion_tokens = None
        return result


def test_yaml_mode_and_default_keep_distinct_preparation_and_labels():
    reverse = configuration()
    default = configuration(None)
    assert default.load_test.workloads.interference.mode == "long_input_during_short"
    assert reverse.model_dump()["load_test"]["workloads"]["interference"]["mode"] == "short_during_long"
    assert load_test.running_shapes(reverse.load_test) == ["short_short", "short_long"]
    assert load_test.calibration_keys(reverse.load_test) == [("short", "short_answer"), ("short", "long_output")]
    assert load_test.running_shapes(default.load_test) == ["short_short", "long_short"]
    point, = load_test.test_points(reverse.load_test)
    assert "long answer" in load_test.point_label(point).lower()


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("trigger,chunks", [("streaming_started", 1), ("after_five_chunks", 5)])
def test_short_dispatch_follows_live_long_output_and_keeps_queued_delay(monkeypatch, queued, trigger, chunks):
    async def scenario():
        config = configuration()
        config.load_test.workloads.interference.trigger = trigger
        events = []
        run, client = _Run(config, events.append, None), StreamingClient(queued=queued)
        observation = await load_test.execute(run, config.targets[0], client)
        point, = observation["points"]
        evidence = point["interference"]
        shorts = [call for call in client.calls if call[:2] == ("short_short", "probe")]
        assert shorts and all(active for _, _, active in shorts)
        assert all(count >= chunks for count in client.dispatch_chunks)
        assert all(shape == "short_short" for shape, phase, _ in client.calls if phase == "baseline")
        assert evidence["probe"]["matched_count"] > 0
        assert evidence["baseline"]["matched_count"] > 0
        assert evidence["probe"]["first_answer_median_ms"] is not None
        assert evidence["mode"] == "short_during_long"
        if queued:
            assert evidence["probe"]["matched_count"] == len(shorts)
            assert evidence["slowdown"] > 10
            assert evidence["first_answer_slowdown"] > 10
            assert point["status"] == "fail"
        else:
            assert point["status"] == "pass", point["reason"]
        published = [(event["scenario"], row["load_workload_summary"])
                     for event in events if "load_workload_summary" in (row := event.get("condition_summary", {}))]
        check = load_test.result(run, config.targets[0])
        if queued:
            assert "completion slowdown exceeded the workload limit" in check.finding_summary
        [(scenario_id, workload)] = published
        assert scenario_id == point["id"] + ".probe"
        assert workload["status"] == point["status"]
        if queued:
            assert "completion slowdown exceeded the workload limit" in workload["reason"]
        assert check.metrics["workloads"] == [workload]
        assert run.slots.qsize() == run.slots.maxsize

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize(("probe_seconds", "limit", "expected_status"), [
    (.15045, 1.504, "fail"),
    (.15051, 1.5052, "pass"),
    (.150000002, 1.50000001, "fail"),
])
def test_displayed_completion_slowdown_agrees_with_measured_limit(
    monkeypatch, probe_seconds, limit, expected_status,
):
    async def scenario():
        config = configuration()
        config.load_test.workloads.interference.max_slowdown = limit
        run = _Run(config, None, None)
        target = config.targets[0]
        await load_test.execute(run, target, StreamingClient(short_durations=(.1, probe_seconds)))
        check = load_test.result(run, target)

        point, = check.metrics["points"]
        assert point["interference"]["baseline"]["completion_median_ms"] == pytest.approx(100)
        assert point["interference"]["probe"]["completion_median_ms"] == pytest.approx(probe_seconds * 1000)
        assert point["status"] == expected_status, point["reason"]
        assert check.status == expected_status
        if expected_status == "fail":
            assert point["reason_code"] == "interference_slowdown"
            assert_reasons(check, "interference_slowdown_exceeded",
                           sentence="short-answer completion slowdown exceeded the workload limit",
                           slowdown=pytest.approx(probe_seconds / .1), max_slowdown=limit)
        else:
            assert not check.reasons
        workload, = check.metrics["workloads"]
        completion = next(line for line in workload["key_results"] if line["label"] == "Completion median")
        shown = {item["name"]: item["value_text"] for item in completion["items"]}
        assert shown["slowdown"] == point["interference"]["slowdown_text"]
        assert shown["limit"] == point["interference"]["slowdown_limit_text"]
        assert (float(shown["slowdown"].removesuffix("×")) > float(shown["limit"].removesuffix("×"))) == (
            expected_status == "fail"
        ), shown

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("client_options", [{"buffered": True}, {"early": True}, {"missing_usage": True}])
def test_unexercised_long_answer_cannot_pass(monkeypatch, client_options):
    async def scenario():
        config = configuration()
        run = _Run(config, None, None)
        point, = (await load_test.execute(run, config.targets[0], StreamingClient(**client_options)))["points"]
        assert point["status"] == "inconclusive", point["reason"]
        check = load_test.result(run, config.targets[0])
        assert check.status == "inconclusive"
        assert_reasons(check, "interference_comparison", sentence="comparison workload not sufficiently exercised",
                       causes=["long_answers_not_exercised"])
        workload, = check.metrics["workloads"]
        assert "slowdown exceeded" not in workload["reason"]

    run_virtual(monkeypatch, scenario())


def test_blocked_comparison_keeps_unmeasured_counts_unknown_live_and_final(monkeypatch):
    async def scenario():
        config = configuration()
        target = config.targets[0]
        target.deployment.serving["context_limit"] = 256
        events = []
        run = _Run(config, events.append, None)
        point, = (await load_test.execute(run, target, StreamingClient()))["points"]
        assert point["not_run"] and point["status"] == "blocked"
        live, = [row["load_workload_summary"] for event in events
                 if "load_workload_summary" in (row := event.get("condition_summary", {}))]
        final, = load_test.result(run, target).metrics["workloads"]
        assert live == final
        assert [item["value_text"] for item in final["key_results"][0]["items"]] == ["unknown", "unknown", "1"]
        assert all(point["interference"][phase]["matched_count"] is None for phase in ("baseline", "probe"))

    run_virtual(monkeypatch, scenario())


def test_interrupted_comparison_needs_both_windows_to_measure_matches():
    windows = [{"phase": "baseline", "sending_start_ms": 0}]
    evidence = load_test.interference_measurements([], windows)
    assert evidence["baseline"]["matched_count"] is evidence["probe"]["matched_count"] is None
    windows.append({"phase": "probe", "sending_start_ms": 1000, "cut_short": True, "request_ids": []})
    evidence = load_test.interference_measurements([], windows)
    assert evidence["baseline"]["matched_count"] is evidence["probe"]["matched_count"] is None


def test_delayed_matched_slowdown_reports_client_delay(monkeypatch):
    async def scenario():
        config = configuration()
        target = config.targets[0]
        run = _Run(config, None, None)
        run.timing_health.sample(run.start + .075)
        run.timing_health.sample(run.start + .275)
        client = StreamingClient(short_durations=(.05, .2))
        await load_test.execute(run, target, client)
        check = load_test.result(run, target)
        point, = check.metrics["points"]
        assert point["interference"]["timing_quality"]["affected_request_ids"]
        assert point["status"] == "inconclusive" and "scheduling delay" in point["reason"]
        assert check.status == "inconclusive"
        assert_reasons(check, "client_delayed", sentence="client scheduling delay", slowdown=pytest.approx(4),
                       max_slowdown=config.load_test.workloads.interference.max_slowdown)
        assert "client scheduling delay" in check.metrics["workloads"][0]["reason"]

    run_virtual(monkeypatch, scenario())


def test_finished_long_answer_is_rechecked_at_request_admission(monkeypatch):
    async def scenario():
        config = configuration()
        run, client = _Run(config, None, None), StreamingClient()
        original = run.request

        async def request(target, endpoint, spec, **kwargs):
            if spec.load_point["phase"] == "probe" and spec.load_point["shape"] == "short_short":
                for state in client.long_answers:
                    state["progress"].on_stream_finished()
            return await original(target, endpoint, spec, **kwargs)

        monkeypatch.setattr(run, "request", request)
        point, = (await load_test.execute(run, config.targets[0], client))["points"]
        assert not any(shape == "short_short" and phase == "probe" for shape, phase, _ in client.calls)
        assert point["interference"]["triggered"] == 0
        assert point["status"] == "inconclusive"
        assert point["interference"]["probe"]["matched_count"] == 0
        workload, = load_test.result(run, config.targets[0]).metrics["workloads"]
        assert workload["key_results"][0]["items"][1]["value_text"] == "0"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("difference", ["fixture", "budget", "actual_length"])
def test_different_short_work_cannot_be_reported_as_interference(difference):
    config = configuration()
    point, = load_test.test_points(config.load_test)
    cap = 512 if difference == "actual_length" else 64
    baseline = [record().model_copy(update={
        "id": f"baseline-{i}", "fixture_id": "saved-a", "requested_max_tokens": cap,
        "input_tokens": 128, "output_tokens": 64, "completion_tokens": 64,
        "dispatch_ms": i * 10, "timing_start_ms": i * 10,
        "completed_ms": i * 10 + 10, "elapsed_ms": 10, "first_output_ms": 1,
        "last_output_ms": 10, "stream_end_ms": 10, "answer_chunks": 2, "stream": True,
        "load_point": {"shape": "short_short", "role": "short_stream", "phase": "baseline"},
    }) for i in range(99)]
    short = baseline[0].model_copy(deep=True, update={
        "id": "short", "dispatch_ms": 1100, "timing_start_ms": 1100, "completed_ms": 1200,
        "elapsed_ms": 100, "last_output_ms": 100, "stream_end_ms": 100,
        "load_point": {"shape": "short_short", "role": "short_stream", "phase": "probe"},
    })
    if difference == "fixture":
        short.fixture_id = "saved-b"
    elif difference == "budget":
        short.requested_max_tokens = 512
    else:
        short.output_tokens = short.completion_tokens = 256
    long = short.model_copy(deep=True, update={
        "id": "long", "fixture_id": "long", "requested_max_tokens": 512,
        "dispatch_ms": 1000, "timing_start_ms": 1000, "completed_ms": 2000,
        "elapsed_ms": 1000, "last_output_ms": 1000, "stream_end_ms": 1000,
        "output_tokens": 512, "completion_tokens": 512,
        "load_point": {"shape": "short_long", "role": "long_stream", "phase": "probe"},
    })
    point.update(cut_short=False, sending_start_ms=0, sending_end_ms=2000,
                 delivered_window_seconds=2, observation_seconds=2, measurement_windows=[
                     {"phase": "baseline", "sending_start_ms": 0, "sending_end_ms": 990},
                     {"phase": "probe", "sending_start_ms": 1000, "sending_end_ms": 2000, "triggered": 1},
                 ])
    run = _Run(config, None, None)
    run.records = baseline + [short, long]
    target = config.targets[0]
    for row in run.records:
        row.load_point["point_id"] = point["id"]
    load_test.assess_point(run, target, config.load_test, point, run.records)
    assert point["interference"]["slowdown"] == 10
    assert point["status"] == "inconclusive", point["reason"]
    assert "comparable" in point["reason"].lower()
    run.observations[target.name]["load_test"] = {"points": [point]}
    check = load_test.result(run, target)
    assert check.status == "inconclusive"
    assert_reasons(check, "interference_comparison", sentence="Matched short work is not comparable",
                   causes=["work_mismatch"])
    workload, = check.metrics["workloads"]
    assert workload["reason"].endswith(point["interference"]["work_comparison"]["reason"])


def test_all_background_streams_need_long_output_coverage(monkeypatch):
    class MixedCoverageClient(StreamingClient):
        sequence = 0

        async def execute(self, spec, first_output_event=None):
            self.sequence += spec.load_point["shape"] == "short_long"
            sequence = self.sequence
            response = await super().execute(spec, first_output_event)
            if spec.load_point["shape"] == "short_long" and sequence % 3 != 1:
                response.output_tokens = response.completion_tokens = 64
            return response

    async def scenario():
        config = configuration()
        config.load_test.patterns.concurrent.levels = [4]
        run = _Run(config, None, None)
        point, = (await load_test.execute(run, config.targets[0], MixedCoverageClient()))["points"]
        assert point["status"] == "inconclusive", point["reason"]

    run_virtual(monkeypatch, scenario())


def test_reverse_initial_budget_uses_one_baseline_short_and_requested_population():
    config = configuration()
    values = config.model_dump()
    values["load_test"]["patterns"]["concurrent"]["levels"] = [4]
    values["max_requests"] = 5
    restored = RunConfig.model_validate(values)
    assert load_test.minimum_reservation(restored.load_test) == 5
    restored.load_test.workloads.interference.mode = "long_input_during_short"
    assert load_test.minimum_reservation(restored.load_test) == 7


def test_oversized_actual_answers_remain_rejected_after_budget_selection(monkeypatch):
    class OversizedAnswers(StreamingClient):
        async def execute(self, spec, first_output_event=None):
            response = await super().execute(spec, first_output_event)
            response.output_tokens = response.completion_tokens = 256
            return response

    async def scenario():
        config = saved_answer_config([("short-answer", 16), ("long-answer", 256)])
        run = _Run(config, None, None)
        point, = (await load_test.execute(run, config.targets[0], OversizedAnswers()))["points"]
        shorts = [r for r in run.records if r.load_point.get("role") == "short_stream"]
        assert shorts and all(r.requested_max_tokens == 16 and r.output_tokens == 256 for r in shorts)
        assert point["interference"]["baseline"]["matched_count"] > 0
        assert point["interference"]["probe"]["matched_count"] > 0
        assert point["interference"]["slowdown"] == pytest.approx(1)
        assert not point["interference"]["work_comparison"]["qualified"]
        assert "Short output cap" in point["interference"]["work_comparison"]["reason"]
        assert point["status"] == "fail", point["reason"]
        assert point["reason"] == "Endpoint exceeded the requested output cap."

    run_virtual(monkeypatch, scenario())


def saved_answer_config(budgets):
    values = configuration().model_dump()
    values.update(request_source="request_pack", request_pack={"version": 1, "cases": [{
        "fixture_id": name, "messages": [{"role": "user", "content": "Say K7P4"}],
        "scorer": "exact", "expected": "K7P4", "max_tokens": budget, "weight": 1,
    } for name, budget in budgets]})
    return RunConfig.model_validate(values)


def test_saved_short_and_long_cases_supply_only_their_matching_roles(monkeypatch):
    async def scenario():
        config = saved_answer_config([("short-answer", 16), ("long-answer", 256)])
        run = _Run(config, None, None)
        point, = (await load_test.execute(run, config.targets[0], StreamingClient()))["points"]
        for shape, case_id, budget in (("short_short", "short-answer", 16),
                                       ("short_long", "long-answer", 256)):
            rows = [r for r in run.records if r.load_point["shape"] == shape]
            assert rows and {r.workload["case_id"] for r in rows} == {case_id}
            assert all(r.requested_max_tokens == r.output_tokens == budget for r in rows)
            group = next(group for group in point["groups"] if group["shape"] == shape)
            assert set(group["case_coverage"]) == {case_id}
            assert group["case_coverage"][case_id] > 0
        assert point["status"] == "pass", point["reason"]

    run_virtual(monkeypatch, scenario())


def test_reverse_mode_does_not_filter_other_selected_workloads(monkeypatch):
    async def scenario():
        config = saved_answer_config([("short-answer", 16), ("long-answer", 256)])
        config.load_test.workloads.combinations.enabled = True
        config.load_test.workloads.combinations.selected = ["short_short"]
        run = _Run(config, None, None)
        points = (await load_test.execute(run, config.targets[0], StreamingClient()))["points"]
        point = next(point for point in points if point["type"] == "combinations")
        rows = [row for row in run.records if row.load_point["point_id"] == point["id"]]
        assert {row.workload["case_id"] for row in rows} == {"short-answer", "long-answer"}
        assert {row.requested_max_tokens for row in rows} == {16, 256}
        assert set(point["groups"][0]["case_coverage"]) == {"short-answer", "long-answer"}

    run_virtual(monkeypatch, scenario())


def test_filtered_custom_pools_do_not_starve_short_cases_when_probes_queue(monkeypatch, tmp_path):
    source = tmp_path / "saved-answers.json"
    source.write_text(json.dumps([{
        "fixture_id": name, "messages": [{"role": "user", "content": "Say K7P4"}],
        "scorer": "exact", "expected": "K7P4", "max_tokens": budget,
    } for name, budget in (("short-a", 16), ("short-b", 16), ("long", 256))]))

    async def scenario():
        values = configuration().model_dump()
        values["custom_fixtures"] = str(source)
        config = RunConfig.model_validate(values)
        run = _Run(config, None, None)
        point, = (await load_test.execute(run, config.targets[0], StreamingClient(queued=True)))["points"]
        assert not run.pack_specs
        assert len(run.load_custom_specs) == 3
        for phase in ("baseline", "probe"):
            shorts = [row for row in run.records if row.load_point["shape"] == "short_short"
                      and row.load_point["phase"] == phase]
            assert {row.fixture_id for row in shorts} == {"short-a", "short-b"}
            assert all(row.requested_max_tokens == row.output_tokens == 16 for row in shorts)
        evidence = point["interference"]
        assert evidence["work_comparison"]["qualified"]
        assert evidence["slowdown"] > 10
        assert point["status"] == "fail", point["reason"]
        assert "slowdown" in point["reason"].lower()

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("budget,shape", [(16, "short_short"), (256, "short_long")])
def test_missing_saved_role_pool_stays_unexercised(monkeypatch, budget, shape):
    async def scenario():
        config = saved_answer_config([("only-case", budget)])
        run = _Run(config, None, None)
        point, = (await load_test.execute(run, config.targets[0], StreamingClient()))["points"]
        assert run.records and all(r.load_point["shape"] == shape for r in run.records)
        assert all(r.requested_max_tokens == budget for r in run.records)
        assert point["status"] == "inconclusive", point["reason"]

    run_virtual(monkeypatch, scenario())


def test_single_chunk_serial_control_preserves_measured_queue_slowdown(monkeypatch):
    class OneReadClient(StreamingClient):
        async def execute(self, spec, first_output_event=None):
            response = await super().execute(spec, first_output_event)
            if spec.load_point["shape"] == "short_short":
                response.answer_chunks = response.answer_reads = 1
                response.output_tokens = response.completion_tokens = 1
                response.first_output_ms = response.last_output_ms = response.stream_end_ms = response.elapsed_ms
                response.max_stream_gap_ms = None
            return response

    async def scenario():
        config = configuration()
        run = _Run(config, None, None)
        point, = (await load_test.execute(run, config.targets[0], OneReadClient(queued=True)))["points"]
        evidence = point["interference"]
        control = next(window for window in evidence["background_load"] if window["phase"] == "baseline")
        assert control["evidenced_concurrency"] == 0
        assert control["mean_inflight"] >= .9
        assert evidence["baseline"]["matched_count"] > evidence["probe"]["matched_count"] > 0
        assert evidence["slowdown"] > 10
        assert evidence["first_answer_slowdown"] > 10
        assert point["status"] == "fail", point["reason"]
        assert "slowdown" in point["reason"].lower()

    run_virtual(monkeypatch, scenario())
