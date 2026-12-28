"""Exercise adaptive traffic through the real suite, scheduler and request engine."""

import asyncio
import json
import math
import random
from collections import Counter
from math import ceil

import pytest

from giraffe import clock, runner, states
from giraffe.knee import window_size
from giraffe.models import RunConfig
from tests.reasons import assert_reasons
from tests.test_runner import FakeClient, check, load_config
from tests.virtual_clock import run_virtual


TARGET = {"name": "service", "model": "test", "url": "http://localhost:1/v1"}


def configured(**options):
    return RunConfig(**({"targets": [TARGET], "checks": ["knee"], "limits": {"min_samples": 4}} | options))


def simulate(monkeypatch, config, *, behavior="plateau", capacity=None, seed=None, repeat_speed=None):
    stop = asyncio.Event()
    rng = random.Random(seed) if seed is not None else None
    workers = asyncio.Semaphore(capacity) if capacity else None
    sent, updates = [], []

    class SimulatedClient(FakeClient):
        active = peak = 0
        closed = []
        scenarios = []

        async def execute(self, spec, **kwargs):
            sent.append(spec)
            if spec.scenario != "knee":
                return await super().execute(spec, **kwargs)
            if workers:
                type(self).delay = .125
                start = clock.monotonic()
                repeat = spec.workload.get("repeat")
                if repeat and spec.workload["concurrency"] == 2 and behavior in ("speedup", "slowdown"):
                    type(self).delay /= 1.5 if behavior == "speedup" else .6
                if repeat and behavior == "stop":
                    stop.set()
                async with workers:
                    if repeat and behavior == "noisy" and spec.workload["window"] == 2:
                        await asyncio.sleep(.125)
                    if repeat_speed is not None:
                        # A noisy pilot with different order rates, then a
                        # persistent shift in both orders of the same mix.
                        speed = repeat_speed if repeat else (1.06 if spec.workload["window"] == 1 else .94)
                        type(self).delay *= (.8, 1., 1.2)[(len(sent) - 1) // 2 % 3] / speed
                    if rng:
                        await asyncio.sleep(rng.uniform(.01, .15))
                    if spec.messages[-1]["content"] == "long":
                        await asyncio.sleep(type(self).delay)
                    record = await super().execute(spec, **kwargs)
                record.elapsed_ms = (clock.monotonic() - start) * 1000
                return record
            level = spec.workload["concurrency"]
            # 8 completions/s per worker, limited to 32 completions/s in aggregate.
            type(self).delay = .125 * max(1, level / 4)
            if behavior == "slower_after_ramp":
                if level == 16:
                    self.slow = True
                speed = 1 if getattr(self, "slow", False) else 1.09
                type(self).delay = level / (min(level, 9) * speed)
            if behavior == "noisy" and level == 2 and spec.workload["window"] == 2:
                type(self).delay *= 2
            if behavior == "borderline" and level == 4 and spec.workload["window"] == 2:
                type(self).delay *= 1.08
            if behavior == "timeout" and level == 2:
                type(self).delay = 1
            if behavior == "stop_confirmation" and spec.workload["repeat"]:
                stop.set()
            if behavior == "stop" and level == 2:
                stop.set()
            record = await super().execute(spec, **kwargs)
            if behavior == "failure" and level == 2:
                record.status, record.valid, record.http_status = "failed", False, 500
            return record

    def progress(event):
        if "knee" in event:
            updates.append(event["knee"].copy())

    monkeypatch.setattr(runner, "LLMClient", SimulatedClient)
    report = run_virtual(monkeypatch, runner.run_suite(config, progress=progress, stop_event=stop))
    assert SimulatedClient.active == 0
    assert sorted(SimulatedClient.closed) == sorted(target.name for target in config.targets)
    assert report.observations["request_counts"]["budget_counted"] == len(sent)
    return report, sent, updates, SimulatedClient.peak


def test_discovers_measured_plateau_and_reports_actual_progress(monkeypatch):
    config = RunConfig.model_validate_json(configured(
        request_timeout_seconds=3, max_output_tokens=27, request_options={"temperature": .4},
    ).model_dump_json())
    report, sent, updates, peak = simulate(monkeypatch, config)
    result = check(report, "knee")
    assert result.status == "pass", result.summary
    metrics = result.metrics
    assert metrics["knee"] == 4 and metrics["cap"] == 64
    assert metrics["max_requests"] is metrics["max_duration_seconds"] is None
    assert metrics["stop_reason"]
    assert set(result.evidence_ids) == {record.id for record in report.requests}
    assert all(spec.check_ids == ["knee"] and spec.scenario == "knee" for spec in sent)
    assert all(spec.request_timeout_seconds == 3 and spec.max_tokens == 27
               and (config.request_options | spec.options)["temperature"] == .4 for spec in sent)
    points = metrics["points"]
    levels = [p["concurrency"] for p in points]
    assert levels[:3] == [1, 2, 4]
    assert levels[-2:] == [3, 4]
    assert [p.get("superseded", False) for p in points if p["concurrency"] == 4] == [True, False]
    assert metrics["tested_range"] == [1, peak] and peak == max(levels) < 64
    attempts = Counter()
    for point in points:
        level = point["concurrency"]
        attempts[level] += 1
        assert point["complete"] and point["errors"] == 0
        assert point["peak_concurrency"] == level
        count = point["sent"] // 2
        waves = ceil(count / level)
        assert point["average_concurrency"] == pytest.approx(count / waves)
        assert point["throughput_rps"] == pytest.approx(count / (waves * .125 * max(1, level / 4)))
        assert point["p95_ms"] == pytest.approx(125 * max(1, level / 4))
        assert point["completed"] == point["sent"] == 2 * count >= 8 * level
        assert point["seconds"] == pytest.approx(point["completed"] / point["throughput_rps"])
        fixtures = Counter((s.workload["window"], s.fixture_id) for s in sent
                           if s.workload["concurrency"] == level and s.workload["attempt"] == attempts[level])
        assert len(fixtures) == 4 and set(fixtures.values()) == {count // 2}
    assert updates[-1]["measurements"] == len(points)
    assert updates[-1]["concurrency"] == levels[-1]
    assert updates[-1]["target"] == TARGET["name"]
    assert updates[-1]["throughput_rps"] == pytest.approx(points[-1]["throughput_rps"])
    assert any(u["concurrency"] == 2 and u["throughput_concurrency"] == 1 and
               u["throughput_rps"] == pytest.approx(8) for u in updates)


@pytest.mark.parametrize(("capacity", "minimum"), [(3, 5), (5, 5), (5, 40), (5, 100), (7, 5)])
def test_partial_final_service_batch_does_not_move_the_knee(monkeypatch, capacity, minimum):
    report, _, _, _ = simulate(monkeypatch, configured(limits={"min_samples": minimum}), capacity=capacity)
    result = check(report, "knee")
    assert result.status == "pass", result.summary
    assert result.metrics["knee"] == capacity
    for point in result.metrics["points"]:
        slots = min(capacity, point["concurrency"])
        count = point["completed"] // 2
        assert point["throughput_rps"] == pytest.approx(count / (.125 * ceil(count / slots)))
        assert point["throughput_rps"] >= .95 * 8 * slots
        if point["concurrency"] == capacity:
            assert point["p95_ms"] == pytest.approx(125)


def mixed_queue(ids="ab", minimum=5, **options):
    cases = [{"fixture_id": fid, "messages": [{"role": "user", "content": text}], "scorer": "none"}
             for fid, text in zip(ids, ("short", "long"), strict=True)]
    return configured(request_source="request_pack", request_pack={"version": 1, "cases": cases},
                      limits={"min_samples": minimum}, **options)


@pytest.mark.parametrize(("ids", "minimum"), [("ab", 5), ("ba", 5), ("ab", 100), ("ba", 100), ("ab", 512)])
def test_mixed_queue_cannot_certify_a_later_knee_by_renaming_fixtures(monkeypatch, ids, minimum):
    report, sent, _, _ = simulate(monkeypatch, mixed_queue(ids, minimum), capacity=2)
    result = check(report, "knee")
    orders = [[s.messages[-1]["content"] for s in sent
               if s.workload["concurrency"] == 2 and s.workload["window"] == w] for w in (1, 2)]
    assert orders[0] == orders[1][::-1]
    assert result.status == "pass" and result.metrics["knee"] == 2
    pairs = [p for p in result.metrics["points"] if p["concurrency"] == 2]
    assert len(pairs) == (3 if minimum == 5 else 2)
    assert all(p["superseded"] for p in pairs[:-1]) and not pairs[-1].get("superseded")
    assert pairs[-1]["p95_ms"] == pytest.approx(250)
    assert f"{pairs[-1]['throughput_rps']:.3g} completions/s" in result.summary
    if minimum == 5:
        assert pairs[0]["superseded"] and pairs[0]["sent"] == 16
        assert pairs[1]["sent"] == 80
    if minimum == 512:
        assert pairs[0]["sent"] == pairs[1]["sent"] == 2 * minimum


@pytest.mark.parametrize(("behavior", "limits", "cause"), [
    ("plateau", {"max_requests": 31}, states.STOP_REQUEST_BUDGET),
    ("plateau", {"max_duration_seconds": 4.5}, states.STOP_MAX_DURATION),
    ("stop", {}, states.STOP_CANCELLED_BY_USER),
    ("noisy", {}, "Throughput measurements at concurrency 2"),
])
def test_remeasurement_cannot_override_a_stop_or_persistent_noise(monkeypatch, behavior, limits, cause):
    report, sent, _, _ = simulate(monkeypatch, mixed_queue(**limits), capacity=2, behavior=behavior)
    result = check(report, "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert result.metrics["stop_reason"].startswith(cause)
    first, short, repeat = result.metrics["points"]
    assert short["superseded"] and short["concurrency"] == repeat["concurrency"] == 2
    assert repeat["complete"] == (behavior == "noisy")
    assert first["sent"] + short["sent"] + repeat["sent"] == len(sent) == len(result.evidence_ids)
    if "max_requests" in limits:
        assert len(sent) == 31


@pytest.mark.parametrize("behavior", ["speedup", "slowdown"])
def test_repeat_must_agree_with_the_original_after_allowing_for_idle_slots(monkeypatch, behavior):
    report, _, _, _ = simulate(monkeypatch, mixed_queue(), capacity=3, behavior=behavior)
    result = check(report, "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert_reasons(result, "knee_not_established", sentence="differ by over 10%")
    assert [point["concurrency"] for point in result.metrics["points"]] == [1, 2, 2]


@pytest.mark.parametrize("speed", [.8, .85, 1.15, 1.2])
def test_noisy_mixed_pilot_cannot_hide_a_persistent_speed_change(monkeypatch, speed):
    report, _, _, _ = simulate(monkeypatch, mixed_queue(), capacity=2, repeat_speed=speed)
    result = check(report, "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert_reasons(result, "knee_not_established", sentence="differ by over 10%")
    first, second = result.metrics["points"]
    assert first["superseded"] and first["concurrency"] == second["concurrency"] == 1
    assert all(w["relative_error"] > .025 for w in first["windows"])


@pytest.mark.parametrize("budget", [None, 279])
def test_symmetric_drain_bias_revisits_the_lower_level(monkeypatch, budget):
    cases = [{"fixture_id": str(i), "messages": [{"role": "user", "content": text}], "scorer": "none"}
             for i, text in enumerate(("long", "short", "long"))]
    config = configured(request_source="request_pack", request_pack={"version": 1, "cases": cases},
                        max_requests=budget)
    report, _, _, _ = simulate(monkeypatch, config, capacity=2)
    result = check(report, "knee")
    points = result.metrics["points"]
    short, *middle, longer = [p for p in points if p["concurrency"] == 2]
    assert all(p["superseded"] for p in middle)
    assert short["superseded"] and not longer.get("superseded")
    assert any(p["concurrency"] == 4 and not p.get("superseded") for p in points)
    if budget:
        assert len(report.requests) == sum(p["sent"] for p in points) == budget
        assert longer is points[-1] and not longer["complete"]
        assert result.status == "inconclusive" and result.metrics["knee"] is None
        assert result.metrics["stop_reason"] == states.STOP_REQUEST_BUDGET
        return
    assert result.status == "pass" and result.metrics["knee"] == 2
    assert longer["sent"] > short["sent"]
    for point in result.metrics["points"]:
        first, second = point["windows"]
        assert point["complete"]
        assert first["throughput_rps"] == pytest.approx(second["throughput_rps"])


def test_each_window_must_support_the_pooled_boundary_even_within_noise_tolerance(monkeypatch):
    report, _, _, _ = simulate(monkeypatch, configured(), behavior="borderline")
    result = check(report, "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert_reasons(result, "knee_not_established", sentence="windows did not establish the same knee")
    assert "window size limit" in result.metrics["stop_reason"]
    attempts = [p for p in result.metrics["points"] if p["concurrency"] == 4]
    sizes = [p["windows"][0]["sent"] for p in attempts]
    assert len(sizes) >= 3 and sizes == sorted(set(sizes)) and sizes[-1] == 512
    assert all(p.get("superseded") for p in attempts[:-1]) and not attempts[-1].get("superseded")


@pytest.mark.parametrize("capacity", [2, 4, 8, 12])
def test_stable_queues_with_variable_request_times(monkeypatch, capacity):
    report, _, _, peak = simulate(monkeypatch, mixed_queue(), capacity=capacity, seed=12345)
    result = check(report, "knee")
    assert result.status == "pass" and result.metrics["knee"] == capacity, result.summary
    points = result.metrics["points"]
    assert any(p.get("superseded") for p in points)
    assert len(report.requests) == sum(p["sent"] for p in points)
    assert peak <= result.metrics["cap"]
    for point in points:
        if not point.get("superseded"):
            rates = [w["throughput_rps"] for w in point["windows"]]
            assert max(rates) <= 1.1 * min(rates)


def test_large_user_minimum_or_fixture_cycle_cannot_repeat_at_the_same_size():
    config = configured(limits={"min_samples": 1000})
    for width in (2, 1200):
        count = window_size(config, 2, width)
        assert count >= 1000 and count % width == 0
        assert window_size(config, 2, width, previous=count) is None


@pytest.mark.parametrize(("level", "width"), [(4, 2), (8, 3), (16, 37), (64, 7), (512, 1)])
def test_smallest_whole_fixture_window_with_bounded_drain(level, width):
    config = configured()
    count = window_size(config, level, width)
    assert count % width == 0 and count >= 4 * level
    slots = range(1, level + 1)
    assert all(count >= .95 * (ceil(count / k) * k) for k in slots)
    previous = count - width
    assert previous < 4 * level or any(previous < .95 * (ceil(previous / k) * k) for k in slots)


@pytest.mark.parametrize("behavior", ["failure", "noisy", "timeout"])
def test_unreliable_second_measurement_cannot_support_a_knee(monkeypatch, behavior):
    config = configured(request_timeout_seconds=.2 if behavior == "timeout" else 3)
    report, _, _, peak = simulate(monkeypatch, config, behavior=behavior)
    result = check(report, "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert result.metrics["stop_reason"] and peak == 2
    first, last = result.metrics["points"]
    if behavior == "noisy":
        assert "differ by over 10%" in result.metrics["stop_reason"]
    assert first["complete"] and first["errors"] == 0
    assert (last["errors"] > 0) == (behavior != "noisy")
    assert_reasons(result, "knee_not_established", sentence="No knee established.")


@pytest.mark.parametrize(("behavior", "limits", "cause"), [
    ("plateau", {"max_requests": 11}, states.STOP_REQUEST_BUDGET),
    ("plateau", {"max_duration_seconds": 1.06}, states.STOP_MAX_DURATION),
    # All C2 requests were sent, but the last two are still draining.
    ("plateau", {"max_duration_seconds": 1.97}, states.STOP_MAX_DURATION),
    ("stop", {}, states.STOP_CANCELLED_BY_USER),
])
def test_interruption_preserves_finished_and_partial_measurements(monkeypatch, behavior, limits, cause):
    report, sent, _, peak = simulate(monkeypatch, configured(**limits), behavior=behavior)
    assert report.abort_reason == cause
    result = check(report, "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert result.metrics["stop_reason"] == cause and peak <= 2
    assert result.metrics["max_requests"] == limits.get("max_requests")
    assert result.metrics["max_duration_seconds"] == limits.get("max_duration_seconds")
    first, last = result.metrics["points"]
    assert first["complete"] and first["throughput_rps"] == pytest.approx(8)
    assert last["concurrency"] == 2 and not last["complete"]
    assert first["sent"] + last["sent"] == len(sent) == len(report.requests)
    assert set(result.evidence_ids) == {r.id for r in report.requests}
    if cause == states.STOP_REQUEST_BUDGET:
        assert len(sent) == 11
    else:
        assert any(r.status == "cancelled" for r in report.requests)


def test_overlapping_targets_share_cap_without_combining_evidence(monkeypatch):
    report, _, _, peak = simulate(monkeypatch, configured(
        targets=[TARGET, TARGET | {"name": "two"}], overlap_models=True, concurrency=6))
    assert peak == 6
    for name in ("service", "two"):
        result = check(report, "knee", name)
        assert result.status == "inconclusive" and result.metrics["knee"] is None
        assert result.metrics["cap"] == 3 and result.metrics["tested_range"] == [1, 3]
        assert set(result.evidence_ids) == {r.id for r in report.requests if r.target == name}


def test_knee_only_repeats_whole_pack_without_judging(monkeypatch):
    cases = [{"fixture_id": text, "messages": [{"role": "user", "content": text}],
              "scorer": "judge", "expected": text} for text in ("alpha", "beta", "gamma")]
    config = configured(request_source="request_pack", request_pack={"version": 1, "cases": cases},
                        concurrency=2, limits={"min_samples": 7})
    report, sent, _, _ = simulate(monkeypatch, config)
    assert check(report, "knee").metrics["tested_range"] == [1, 2]
    assert all(s.scorer == "none" and s.check_ids == ["knee"] for s in sent)
    for level in (1, 2):
        for window in (1, 2):
            mix = Counter(s.messages[0]["content"] for s in sent
                          if s.workload["concurrency"] == level and s.workload["window"] == window)
            assert set(mix) == {"alpha", "beta", "gamma"}
            assert len(set(mix.values())) == 1 and mix.total() >= 7


def test_load_and_knee_keep_separate_pack_traffic_and_deadlines(monkeypatch, local_tokenizer):
    class Judge(FakeClient):
        closed = []
        scenarios = []

        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            record.output = '{"verdict":true,"reason":"Correct"}'
            return record

    monkeypatch.setattr("giraffe.judging.LLMClient", Judge)
    case = {"fixture_id": "a", "messages": [{"role": "user", "content": "Reply with A"}],
            "scorer": "judge", "expected": "A", "max_tokens": 9}
    config = load_config(duration=1, rate=4, checks=["load", "knee"], request_source="request_pack",
                         judging={"judges": [TARGET | {"name": "judge"}]},
                         request_pack={"version": 1, "cases": [case]}, request_timeout_seconds=3)
    config.load_test.request_timeout_seconds = 7
    report, sent, _, _ = simulate(monkeypatch, config)
    knee = [s for s in sent if s.scenario == "knee"]
    load = [s for s in sent if s.scenario.startswith("load_")]
    assert knee and len(load) == len(Judge.scenarios) == 4
    assert all(s.messages == case["messages"] and s.max_tokens == 9 for s in knee + load)
    assert all(s.request_timeout_seconds == 3 and s.check_ids == ["knee"] for s in knee)
    assert all(s.request_timeout_seconds == 7 and "knee" not in s.check_ids for s in load)
    assert set(check(report, "knee").evidence_ids).isdisjoint(check(report, "load").evidence_ids)
    assert check(report, "load").status == "pass"
    assert check(report, "knee").status == "inconclusive"


def test_custom_fixture_preserves_its_own_settings(monkeypatch, tmp_path):
    case = {"fixture_id": "custom", "messages": [{"role": "user", "content": "Example"}],
            "scorer": "none", "request_timeout_seconds": 7, "max_tokens": 42, "stream": False}
    path = tmp_path / "custom.json"
    path.write_text(json.dumps([case]), encoding="utf-8")
    report, sent, _, _ = simulate(monkeypatch, configured(custom_fixtures=str(path), concurrency=1))
    assert sent and all(s.messages == case["messages"] and s.max_tokens == 42 and not s.stream
                        and s.request_timeout_seconds == 7 and s.check_ids == ["knee"] for s in sent)
    assert check(report, "knee").status == "inconclusive"


def test_knee_per_target_quota_explains_partial_measurement(monkeypatch):
    report, _, _, _ = simulate(monkeypatch, configured(
        targets=[TARGET, TARGET | {"name": "two"}], max_requests=11))
    for name, count in (("service", 6), ("two", 5)):
        result = check(report, "knee", name)
        assert len(result.evidence_ids) == count
        assert result.metrics["stop_reason"] == states.STOP_REQUEST_BUDGET
        assert_reasons(result, "budget_limited", sentence="maximum request budget reached")


def test_baseline_does_not_pool_different_concurrency_levels(monkeypatch):
    from giraffe.reporting import compare_baseline

    report, _, _, _ = simulate(monkeypatch, configured())
    baseline = report.model_copy(deep=True, update={"run_id": "previous"})
    compared = check(compare_baseline(report, baseline), "baseline")
    assert compared.status == "inconclusive"
    assert_reasons(compared, "baseline_nothing_comparable", missing_checks=[],
                   reason_codes=["knee_unsupported"], sentence="Knee discovery is excluded")
    assert "samples per metric" not in compared.summary


def test_excluding_knee_preserves_other_baseline_regressions(monkeypatch):
    from giraffe.reporting import compare_baseline

    report, _, _, _ = simulate(monkeypatch, configured(checks=["serving", "knee"], concurrency=1))
    baseline = report.model_copy(deep=True, update={"run_id": "previous"})
    for request in report.requests:
        if "serving" in request.check_ids:
            request.status, request.valid, request.http_status = "failed", False, 500
    compared = check(compare_baseline(report, baseline), "baseline")
    assert compared.status == "fail" and compared.metrics["regressions"] > 0
    assert_reasons(compared, "baseline_regression", uncompared_reason_codes=["knee_unsupported"],
                   sentence="Knee discovery is excluded")


@pytest.mark.parametrize("transition", [54, 55, 56])
def test_serial_speed_change_cannot_masquerade_as_scaling(monkeypatch, transition):
    worker = asyncio.Semaphore(1)

    class ChangingClient(FakeClient):
        delay = 0
        closed = []
        scenarios = []

        async def execute(self, spec, **kwargs):
            async with worker:
                n = len(self.scenarios) + 1
                await asyncio.sleep(.160 if n <= 6 else .144 if n <= transition else .100)
                return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", ChangingClient)
    config = configured(limits={"min_samples": 5})
    result = check(run_virtual(monkeypatch, runner.run_suite(config)), "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert_reasons(result, "knee_not_established", sentence="differ by over 10%")
    assert len(result.evidence_ids) == 12 and result.metrics["tested_range"] == [1, 1]


def run_queue(monkeypatch, capacity, service_time, *, client_delay=0):
    workers = asyncio.Semaphore(capacity)
    start = None

    class Queue(FakeClient):
        delay = 0
        closed = []
        scenarios = []

        async def execute(self, spec, **kwargs):
            nonlocal start
            if start is None:
                start = clock.monotonic()
            async with workers:
                await asyncio.sleep(service_time(clock.monotonic() - start))
            if client_delay:
                await asyncio.sleep(client_delay)
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", Queue)
    config = configured(limits={"min_samples": 5})
    return check(run_virtual(monkeypatch, runner.run_suite(config)), "knee")


@pytest.mark.parametrize(("capacity", "factor", "seed", "jitter", "shift"), [
    (2, 1, 15, .05, 46),
    (2, .9, 15, .05, 46),
    (4, .8, 27, .05, 13.015),
    (8, .7, 19, .05, 18.534),
    (2, .8, 4, .1, 75),
])
def test_recheck_adjacent_levels_after_service_speeds_up(monkeypatch, capacity, factor, seed, jitter, shift):
    rng = random.Random(seed)
    variance = math.log1p(jitter ** 2)

    def service_time(elapsed):
        scale = factor if elapsed > shift else 1
        return .4 * scale * rng.lognormvariate(-variance / 2, math.sqrt(variance))

    result = run_queue(monkeypatch, capacity, service_time)
    if factor == 1:
        assert result.status == "pass" and result.metrics["knee"] == capacity
        assert {p["concurrency"] for p in result.metrics["points"][-2:]} == {capacity - 1, capacity}
    else:
        assert result.status == "inconclusive" and result.metrics["knee"] is None
        assert_reasons(result, "knee_not_established", sentence="differ by over 10%")


@pytest.mark.parametrize(("behavior", "limits", "cause"), [
    ("plateau", {"max_requests": 520}, states.STOP_REQUEST_BUDGET),
    ("plateau", {"max_duration_seconds": 18}, states.STOP_MAX_DURATION),
    ("stop_confirmation", {}, states.STOP_CANCELLED_BY_USER),
])
def test_interrupted_boundary_confirmation_keeps_partial_evidence(monkeypatch, behavior, limits, cause):
    report, sent, _, _ = simulate(monkeypatch, configured(**limits), behavior=behavior)
    result = check(report, "knee")
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert result.metrics["stop_reason"] == cause
    points = result.metrics["points"]
    original, confirmation = [p for p in points if p["concurrency"] == 4]
    assert original["superseded"] and not confirmation["complete"] and confirmation["sent"]
    assert len(sent) == len(result.evidence_ids) == sum(p["sent"] for p in points)


@pytest.mark.parametrize(("limits", "cause"), [
    ({}, None),
    ({"max_requests": 324}, states.STOP_REQUEST_BUDGET),
    ({"max_duration_seconds": 21.25}, states.STOP_MAX_DURATION),
    ({}, states.STOP_CANCELLED_BY_USER),
    ({}, "drift"),
])
def test_larger_peak_measurement_displaces_a_capped_confirmation(monkeypatch, limits, cause):
    # Reach the size limit early at two so the real search and scheduler
    # can exercise the second confirmation with a small request budget.
    from giraffe import knee, knee_search

    monkeypatch.setattr(knee, "window_limit", lambda level: 8 if level == 2 else 512)
    monkeypatch.setattr(knee_search, "window_limit", knee.window_limit)
    stop = asyncio.Event()

    class Queue(FakeClient):
        closed = []
        scenarios = []

        async def execute(self, spec, **kwargs):
            level, attempt = spec.workload["concurrency"], spec.workload["attempt"]
            delay = .125 * max(1, level / 2)
            # One order at two falls below 95% of the original peak at
            # four. A larger measurement at four resolves the disagreement.
            if level == 2 and attempt > 1 and spec.workload["window"] == 2:
                delay *= 1.0625
            if level == 8 or (level == 4 and attempt > 1):
                delay *= 1.03125
            if level == 2 and attempt == 3:
                if cause == states.STOP_CANCELLED_BY_USER:
                    stop.set()
                if cause == "drift":
                    delay *= 1.25
            type(self).delay = delay
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", Queue)
    report = run_virtual(monkeypatch, runner.run_suite(configured(**limits), stop_event=stop))
    result = check(report, "knee")
    points = result.metrics["points"]
    assert [p["sent"] for p in points if p["concurrency"] == 4] == [40, 160]
    first, displaced, renewed = [p for p in points if p["concurrency"] == 2]
    assert first["superseded"] and displaced["superseded"]
    assert len(report.requests) == len(result.evidence_ids) == sum(p["sent"] for p in points)
    if cause is None:
        assert result.status == "pass" and result.metrics["knee"] == 2
        assert [p["concurrency"] for p in points[-3:]] == [4, 2, 1]
        assert first["sent"] == displaced["sent"] == renewed["sent"] == 16
        return
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    if cause == "drift":
        assert_reasons(result, "knee_not_established", sentence="differ by over 10%")
    else:
        assert result.metrics["stop_reason"] == cause
        assert points[-1] is renewed and not renewed["complete"] and 0 < renewed["sent"] < 16
        if cause == states.STOP_REQUEST_BUDGET:
            assert len(report.requests) == limits["max_requests"]


@pytest.mark.parametrize("minimum", [4, 512])
def test_confirmation_cannot_replace_a_previously_supported_boundary(monkeypatch, minimum):
    # The initial rate at eight is 8.72, close enough to the later peak
    # of nine to look like a plateau. Rechecking seven alone would miss it.
    config = configured(concurrency=24, limits={"min_samples": minimum})
    report, _, _, _ = simulate(monkeypatch, config, behavior="slower_after_ramp")
    result = check(report, "knee")
    points = result.metrics["points"]
    assert result.status == "inconclusive" and result.metrics["knee"] is None
    assert_reasons(result, "knee_not_established", sentence="changed from 8 to 9")
    if minimum == 512:
        # Eight already used its one same-size confirmation alongside seven.
        first, last = [p for p in points if p["concurrency"] == 8]
        assert first["superseded"] and first["sent"] == last["sent"] == 2 * minimum


@pytest.mark.parametrize("shift", [0, 15, None])
def test_refreshed_boundary_cannot_shift_against_an_earlier_peak(monkeypatch, shift):
    # With 3 ms of client latency, two slots deliver ~97% of peak at
    # either speed, but only 94.4% if we mix the two service speeds.
    def service_time(elapsed):
        return .103 if shift is not None and elapsed >= shift else .100

    result = run_queue(monkeypatch, 2, service_time, client_delay=.003)
    if shift == 15:
        assert result.status == "inconclusive" and result.metrics["knee"] is None
        assert_reasons(result, "knee_not_established", sentence="changed from 2 to 3")
    else:
        assert result.status == "pass" and result.metrics["knee"] == 2
