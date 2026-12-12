"""One stage model for every consumer, checked on real producer shapes.

``assert_stage_invariants`` states I1–I8 once. The fault matrix drives the real
executors on the virtual clock (latency longer than the offer period and not
dividing the window, so drains are non-zero), plus hand-built rows that mirror
exact producer rows for shapes the executors do not reach under that clock.
"""

import asyncio
import math
import tempfile
from pathlib import Path

import pytest

from giraffe import load_test, runner
from giraffe.models import RunConfig, RunReport
from giraffe.performance import _identities, build_performance, concurrency_series
from giraffe.request_outcome import request_outcome
from tests.test_concurrent_load import run_load_virtual
from tests.test_performance import record, report as make_report
from tests.test_runner import FakeClient
from tests.virtual_clock import run_virtual


pytestmark = pytest.mark.usefixtures("local_tokenizer")

DELAY = .12
WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
THROUGHPUTS = ("request_throughput", "output_throughput", "input_throughput", "completion_throughput", "total_throughput")
ACCOUNTING = ("attempted", "completed", "dispatch_rate", *THROUGHPUTS, "output_per_in_flight", "total_per_in_flight")
LEDGER = ("id", "scheduled", "dispatched", "not_sent", "local_drops", "late_drops", "not_offered", "window_reason", "reason", "reason_code")


def _records(value, target):
    return sorted((r for r in value.requests if r.target == target and r.identity is None),
                  key=lambda r: (r.dispatch_ms is None, r.dispatch_ms or 0, r.started_at, r.id))


def _sending_runs(rows):
    """Consecutive sending rows sharing one stage id, as (stage id, [indices])."""
    runs = []
    for index, row in enumerate(rows):
        if row.get("kind") == "drain":
            runs.append((None, [index]))
        elif runs and runs[-1][0] == row.get("stage_id"):
            runs[-1][1].append(index)
        else:
            runs.append((row.get("stage_id"), [index]))
    return [run for run in runs if run[0] is not None]


def _value(summary, key):
    metric = summary["metrics"][key]
    return metric["value"], metric["sample_count"]


def assert_stage_invariants(value, *, partial=False):
    """I1–I8 for every target and cohort; ``partial`` keeps I1–I4 (I8)."""
    observations = value.observations.get("targets", {})
    for name in dict.fromkeys(r.target for r in value.requests if r.identity is None):
        target = build_performance(value, target=name)["targets"][0]
        rows = observations.get(name, {}).get("schedule_transitions", [])
        records = _records(value, name)
        series = target["request_series"]
        assert [row["request_id"] for row in series] == [r.id for r in records]
        # I3 (harness): a stage id names one run of consecutive sending rows.
        seen = [stage_id for stage_id, _ in _sending_runs(rows)]
        assert len(seen) == len(set(seen)), f"stage id reused by non-consecutive sending rows: {seen}"
        windows = target["windows"]
        summaries = {}
        for window in windows:
            summaries[window["id"]] = build_performance(value, target=name, window=window["id"])["targets"][0]["summaries"][window["id"]]
        for full in [w for w in windows if w["kind"] == "full"]:
            cohort = full["cohort_id"]
            stages = [w for w in windows if w["kind"] == "stage" and w["cohort_id"] == cohort]
            # I1: selector == overview.
            assert full["stage_count"] == len(stages), (cohort, full["stage_labels"], [s["label"] for s in stages])
            assert full["stage_labels"] == [s["label"] for s in stages]
            if len(stages) <= 1:
                assert full["stages_description"] is None
            else:
                word = full["stages_description"].split()[0]
                assert WORDS.get(word, word) in (len(stages), str(len(stages))), full["stages_description"]
            cohort_rows = [number for number, row in enumerate(series) if row["cohort_id"] == cohort]
            members = {}
            for window in [full, *stages]:
                summary = summaries[window["id"]]
                population = [records[number] for number in summary["request_row_indices"]]
                # I2: catalog counts == summary counts.
                assert summary["window"] == window
                assert _value(summary, "attempted")[0] == window["request_count"] == len(population)
                assert sum(r.dispatch_ms is not None for r in population) == window["dispatch_count"]
                assert sum(r.completed_ms is not None for r in population) == window["completion_count"]
                if window["kind"] == "full":
                    continue
                assert _value(summary, "dispatch_rate")[1] == window["dispatch_count"]
                members[window["id"]] = set(summary["request_row_indices"])
                # I4: ordered bounds; completions inside; recorded drain is the end.
                assert window["end_ms"] >= window["sending_end_ms"] >= window["start_ms"], window
                assert all(r.completed_ms <= window["end_ms"] for r in population if r.completed_ms is not None), window["id"]
                sending = [index for index in window["schedule_indices"] if rows[index].get("kind") != "drain"]
                drains = [index for index in window["schedule_indices"] if rows[index].get("kind") == "drain"]
                if drains and rows[drains[0]].get("end_ms") is not None:
                    assert window["end_ms"] == rows[drains[0]]["end_ms"], window["id"]
                after = sending[-1] + 1
                if (after < len(rows) and rows[after].get("kind") == "drain" and rows[after].get("end_ms") is not None
                        and rows[after].get("stage_id") == str(window["stage_id"]) + ".drain"):
                    assert after in window["schedule_indices"], f"recorded drain {after} not paired with {window['id']}"
                if partial:
                    continue
                # I6: per in-flight uses the stage's own occupancy.
                own = concurrency_series(population, window["start_ms"], window["end_ms"])["average"]
                for prefix in ("output", "total"):
                    rate = _value(summary, prefix + "_throughput")[0]
                    ratio = _value(summary, prefix + "_per_in_flight")[0]
                    if rate is None or not own:
                        assert ratio is None
                    else:
                        assert ratio == pytest.approx(rate / own, rel=1e-9)
                _assert_load_table(value, name, window, summary, population)
            # I3: disjoint populations; each record naming a present stage is in exactly that stage.
            for left in members:
                for right in members:
                    assert left == right or not members[left] & members[right], (left, right)
            present = {str(s["stage_id"]): s["id"] for s in stages}
            for number in cohort_rows:
                named = _identities([records[number]]) & set(present)
                inside = [wid for wid, numbers in members.items() if number in numbers]
                if named:
                    assert sorted(inside) == sorted(present[stage_id] for stage_id in named), (records[number].id, named, inside)
                else:
                    assert inside == [], (records[number].id, inside)
    if not partial:
        _assert_round_trip(value)


def _assert_load_table(value, name, window, summary, population):
    """I5: load stages agree with the load table; ledgers equal the check's."""
    checks = {c.id: c.metrics for c in value.checks if c.target == name}
    points = [p for p in checks.get("load", {}).get("points", []) if str(p.get("id")) == str(window["stage_id"])]
    drops = summary["metrics"]["drops"]["value"]
    if points:
        point, = points
        assert drops == [{key: point.get(key) for key in LEDGER}]
        shapes = {(r.load_point or {}).get("shape") for r in population}
        groups = [g for g in point.get("groups", []) if g.get("shape") in shapes]
        all_valid = population and all(request_outcome(r) == "ok" for r in population)
        full_usage = all(r.output_tokens is not None for r in population)
        if len(groups) == 1 and all_valid and full_usage and point.get("pattern") != "interference" and not point.get("interference"):
            group, = groups
            completed = sum(r.status == "completed" for r in population)
            assert group["completed_requests_per_second"] * group["throughput_window_seconds"] == pytest.approx(completed)
            assert _value(summary, "request_throughput")[0] == pytest.approx(group["completed_requests_per_second"])
            assert _value(summary, "output_throughput")[0] == pytest.approx(group["aggregate_output_tokens_per_second"])
        return
    user = checks.get("multi_user", {}).get("multi_user", {})
    user_window = next((w for w in user.get("windows", []) if w.get("phase") == "measurement" and w.get("id") == window["cohort_id"]), None)
    if user_window is not None and user_window.get("offer_accounting"):
        assert drops == [{"id": window["cohort_id"], **user_window["offer_accounting"]}]


def _assert_round_trip(value):
    """I7: saved reports rebuild the same catalog and stage accounting."""
    from giraffe.cli_parser import load_report
    from giraffe.reporting import write_report

    live = build_performance(value)
    with tempfile.TemporaryDirectory() as folder:
        saved = load_report(write_report(value, Path(folder) / "run"))
    again = build_performance(saved)
    for before, after in zip(live["targets"], again["targets"], strict=True):
        assert before["windows"] == after["windows"]
        default = after["default_window"]
        persisted = after["summaries"][default]
        assert persisted["window"] == next(w for w in after["windows"] if w["id"] == default)
        pairs = [(before["summaries"][default], persisted)]
        for window in after["windows"]:
            pairs.append((build_performance(value, target=before["target"], window=window["id"])["targets"][0]["summaries"][window["id"]],
                          build_performance(saved, target=after["target"], window=window["id"])["targets"][0]["summaries"][window["id"]]))
        for old, new in pairs:
            assert old["request_row_indices"] == new["request_row_indices"]
            for key in ACCOUNTING:
                assert old["metrics"][key]["value"] == new["metrics"][key]["value"], key


# Drivers ---------------------------------------------------------------------

def _suite(monkeypatch, config, *, load):
    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    monkeypatch.setattr(FakeClient, "delay", DELAY)
    drive = run_load_virtual if load else run_virtual
    return drive(monkeypatch, runner.run_suite(config))


def _load_config(patterns=None, workloads=None, **changes):
    from tests.test_load_test_phase_a import values

    settings = values()
    if patterns is not None:
        settings["load_test"]["patterns"] = patterns
    if workloads is not None:
        settings["load_test"]["workloads"] = workloads
    settings.update(changes)
    return RunConfig.model_validate(settings)


def _user_config(scenario="arrivals", **changes):
    from tests.test_multi_user import settings
    from tests.test_multi_user_scenarios import PROFILE

    return settings(levels=[2], scenarios=[scenario], profile=PROFILE, **changes).model_copy(update={"concurrency": 8})


def _assembled(run, config, checks=()):
    return RunReport(run_id="stages", suite_version="test", overall="inconclusive",
                     started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:09Z",
                     manifest={"config": config.model_dump(mode="json")}, requests=list(run.records),
                     checks=list(checks), observations={"targets": dict(run.observations)})


def _stages(value):
    return [w for w in build_performance(value)["targets"][0]["windows"] if w["kind"] == "stage"]


CONCURRENT_TWO = {"concurrent": {"enabled": True, "levels": [1, 2]}, "constant": {"enabled": False}}
ACTIVATIONS = {"requests_per_second": 20, "activations": {"user-02": .2}}
BURST = [{"user_id": "user-01", "at_seconds": .05, "requests": 3}]


def _row_1(monkeypatch):
    return _suite(monkeypatch, _load_config(CONCURRENT_TWO), load=True)


def _row_2_budget(monkeypatch):
    config = _load_config(CONCURRENT_TWO)
    config.max_requests = 8
    return _suite(monkeypatch, config, load=True)


def _row_2_deadline(monkeypatch):
    config = _load_config(CONCURRENT_TWO)
    config.max_duration_seconds = 1.5
    return _suite(monkeypatch, config, load=True)


def _row_3(monkeypatch):
    return _suite(monkeypatch, _load_config({"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [5, 10]}), load=True)


def _row_4(monkeypatch):
    return _suite(monkeypatch, _load_config({"concurrent": {"enabled": False}, "constant": {"enabled": False},
                                             "bursts": {"enabled": True, "size": 3, "first_seconds": .25, "gap_seconds": .35}}), load=True)


def _row_5(monkeypatch):
    return _suite(monkeypatch, _load_config({"concurrent": {"enabled": True, "levels": [2]}, "constant": {"enabled": False}},
                                            {"combinations": {"enabled": False}, "mixed": {"enabled": True}}), load=True)


def _row_6(monkeypatch):
    from tests.test_short_during_long import StreamingClient, configuration

    async def scenario():
        config = configuration("short_during_long")
        run = runner._Run(config, None, None)
        await load_test.execute(run, config.targets[0], StreamingClient())
        return _assembled(run, config)
    return run_virtual(monkeypatch, scenario())


def _row_7(monkeypatch):
    return _suite(monkeypatch, _user_config(duration_seconds=.4, arrivals=ACTIVATIONS), load=False)


def _row_8(monkeypatch):
    return _suite(monkeypatch, _user_config(duration_seconds=.4, arrivals={**ACTIVATIONS, "bursts": BURST}), load=False)


def _row_9(monkeypatch):
    return _suite(monkeypatch, _user_config("recovery", duration_seconds=.3, recovery={
        "control_seconds": .2, "sustained_seconds": .2, "lighter_seconds": .2,
        "sustained_requests_per_second": 10, "lighter_requests_per_second": 5}), load=False)


def _row_10(monkeypatch):
    from giraffe.scale_down import execute, result
    from tests.test_scale_down_runner import make_run, seam_time

    async def scenario():
        monkeypatch.setattr("tests.test_scale_down_runner.time", seam_time())
        run, target, client, fixtures, _ = make_run()
        await execute(run, target, client, fixtures)
        return _assembled(run, run.config, [result(run, target)])
    return run_virtual(monkeypatch, scenario())


def _row_11(monkeypatch):
    from giraffe.multi_user import execute, result

    monkeypatch.setattr(FakeClient, "delay", DELAY)

    async def scenario():
        config = _user_config(duration_seconds=.4, arrivals=ACTIVATIONS)
        run, target = runner._Run(config, None, None), config.targets[0]
        task = asyncio.create_task(execute(run, target, FakeClient(target, config)))
        await asyncio.sleep(.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return _assembled(run, config, [result(run, target)])
    return run_virtual(monkeypatch, scenario())


EXECUTED = {"1 load concurrency levels": _row_1, "2 load request budget": _row_2_budget, "2 load deadline": _row_2_deadline,
            "3 load arrival constant": _row_3, "4 load bursts": _row_4, "5 load mixed": _row_5,
            "6 interference short_during_long": _row_6, "7 multi-user activations": _row_7,
            "8 multi-user activations + bursts": _row_8, "9 multi-user recovery": _row_9,
            "10 scale-down follow-up": _row_10, "11 interrupted multi-user activation": _row_11}


@pytest.mark.parametrize("row", EXECUTED)
def test_executor_rows_hold_every_stage_invariant(monkeypatch, row):
    value = EXECUTED[row](monkeypatch)
    stages = _stages(value)
    assert stages, "every executed row records at least one stage"
    rows = value.observations["targets"][value.requests[0].target]["schedule_transitions"]
    if not row.startswith(("10", "11")):
        # Latency rule. Scale-down cancels follow-ups at its completion allowance and
        # the interrupted window closes a zero-length drain, so neither drains here.
        assert any(r.get("kind") == "drain" and r["end_ms"] > r["start_ms"] for r in rows), "latency rule: non-zero drains"
    assert_stage_invariants(value)
    if row.startswith(("7", "11")):
        # The P3 case: activation steps share one drain and are one stage.
        stage, = [s for s in stages if len(s["schedule_indices"]) > 1]
        assert stage["label"] == "20 requests/s → 40 requests/s"
        assert rows[stage["schedule_indices"][-1]]["kind"] == "drain"
        full, = [w for w in build_performance(value)["targets"][0]["windows"] if w["kind"] == "full" and w["cohort_id"] == stage["cohort_id"]]
        assert (full["stage_count"], full["stage_labels"], full["stages_description"]) == (1, [stage["label"]], None)
        summary = build_performance(value, window=stage["id"])["targets"][0]["summaries"][stage["id"]]
        assert summary["metrics"]["offered_rate"]["value"] == [20, 40]
        # Chart view lists each activation step by its own rate (a zero-length drain draws no band).
        bands = [band["label"] for band in summary["schedule_intervals"]]
        assert bands == ["20 requests/s", "40 requests/s"] + (["Drain"] if row.startswith("7") else [])
        assert [r["label"] for r in rows[:2]] == ["arrivals", "arrivals"], "persisted rows keep the producer label"


# Hand-built rows: exact producer row shapes --------------------------------

POINT = "load_primary_combinations_short_short_concurrent_c2"


def _load_record(identifier, start, end, point=POINT, **changes):
    values = dict(scenario=point, condition_id=point, check_ids=["load"], output_tokens=10, completion_tokens=10,
                  load_point={"point_id": point, "shape": "short_short", "pattern": "concurrent", "level": 2})
    values.update(changes)
    if start is None:
        values.update(dispatch_ms=None, completed_ms=None, elapsed_ms=0)
    return record(identifier, start=start or 0, end=end or 0).model_copy(update=values)


def _row(stage_id, kind, start, end, level=2):
    # traffic.ScheduleObservation: sending row on entry, ``<id>.drain`` at begin_drain.
    return dict(stage_id=stage_id, check_id="load", kind=kind, label="Drain" if kind == "drain" else "Short → Short · 2 at once",
                pattern="concurrent", start_ms=start, end_ms=end,
                intended_concurrency=0 if kind == "drain" else level, intended_rate_rps=None)


def _hand(records, rows):
    return make_report(records, observations={"targets": {"t": {"schedule_transitions": rows}}})


def test_row_12_dispatch_at_or_after_sending_end_stays_in_its_stage():
    # Concurrency extension (load_test.py:774): admitted work reaches transport at
    # or after the sending end; the next point's row has no admitted request.
    records = [_load_record("a", 0, 600), _load_record("b", 400, 1300),
               _load_record("c", 1000, 1500), _load_record("d", 1200, 1700)]
    rows = [_row(POINT, "concurrency", 0, 1000), _row(POINT + ".drain", "drain", 1000, 1700),
            _row(POINT[:-1] + "4", "concurrency", 1700, 1700, 4),
            _row(POINT[:-1] + "4.drain", "drain", 1700, 1700, 4)]
    value = _hand(records, rows)
    assert_stage_invariants(value, partial=True)
    stage, = _stages(value)
    assert (stage["request_count"], stage["dispatch_count"], stage["schedule_indices"]) == (4, 4, [0, 1])


def _live(value, at_ms):
    snapshot = value.model_copy(deep=True)
    for observation in snapshot.observations["targets"].values():
        kept = []
        for row in observation["schedule_transitions"]:
            if row["start_ms"] > at_ms:
                continue
            kept.append({**row, "end_ms": None if row["end_ms"] is None or row["end_ms"] > at_ms else row["end_ms"]})
        observation["schedule_transitions"] = kept
    snapshot.requests = [r if r.completed_ms is None or r.completed_ms <= at_ms else r.model_copy(update={"completed_ms": None})
                         for r in snapshot.requests if r.dispatch_ms is not None and r.dispatch_ms <= at_ms]
    return snapshot


@pytest.mark.parametrize("at_ms", [0, 300, 700, 1000, 1100, 1600, 2400])
def test_row_13_live_snapshot_never_raises_and_holds_for_present_stages(at_ms):
    first, second = POINT.replace("c2", "c1"), POINT
    records = [_load_record("a", 0, 500, first), _load_record("b", 200, 1100, first),
               _load_record("c", 1200, 1700, second), _load_record("d", 1300, 2100, second)]
    rows = [_row(first, "concurrency", 0, 1000, 1), _row(first + ".drain", "drain", 1000, 1100, 1),
            _row(second, "concurrency", 1150, 1900), _row(second + ".drain", "drain", 1900, 2100)]
    snapshot = _live(_hand(records, rows), at_ms)
    if not snapshot.requests:
        assert build_performance(snapshot)["targets"][0]["windows"][0]["stage_count"] == 0
        return
    assert_stage_invariants(snapshot, partial=True)


def test_row_14_zero_length_named_sending_row_is_a_stage():
    records = [_load_record("a", 0, 500), _load_record("b", None, None, status="failed", valid=False)]
    rows = [_row(POINT, "concurrency", 1000, 1000), _row(POINT + ".drain", "drain", 1000, 1000)]
    records[0] = records[0].model_copy(update={"dispatch_ms": 1000, "completed_ms": 1000})
    value = _hand(records, rows)
    assert_stage_invariants(value, partial=True)
    stage, = _stages(value)
    assert (stage["sending_s"], stage["schedule_indices"], stage["request_count"]) == (0, [0, 1], 2)
    metrics = build_performance(value, window=stage["id"])["targets"][0]["summaries"][stage["id"]]["metrics"]
    assert metrics["dispatch_rate"]["value"] is None
    assert metrics["request_throughput"]["value"] is None


def test_row_15_stage_ends_at_its_drain_after_the_last_completion():
    records = [_load_record("a", 0, 600), _load_record("b", 300, 1200)]
    rows = [_row(POINT, "concurrency", 0, 1000), _row(POINT + ".drain", "drain", 1000, 1500)]
    value = _hand(records, rows)
    stage, = _stages(value)
    # The drain closes after the last completion (1200 ms), so end equality alone
    # pins the pairing here.
    assert (stage["end_ms"], stage["drain_s"]) == (1500, .5)
    assert_stage_invariants(value, partial=True)
    metrics = build_performance(value, window=stage["id"])["targets"][0]["summaries"][stage["id"]]["metrics"]
    assert metrics["request_throughput"]["value"] == pytest.approx(2 / 1.5)
    assert not math.isclose(stage["end_ms"], max(r.completed_ms for r in records))
