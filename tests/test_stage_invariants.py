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
from giraffe.load_observations import WINDOW_TOLERANCE_MS, observe_load
from giraffe.models import RunConfig, RunReport
from giraffe.performance import _identities, build_performance, concurrency_series
from giraffe.request_outcome import request_outcome
from tests.test_concurrent_load import run_load_virtual
from tests.test_performance import record, report as make_report
from tests.test_runner import FakeClient
from tests.virtual_clock import run_virtual
from tests.window_advice import assert_window_advice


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
    """I1–I8 for every target and cohort; ``partial`` keeps I1–I4 (I8).

    Returns how I5 treated each stage window: ``(window id, outcome)``.
    """
    observations = value.observations.get("targets", {})
    outcomes = []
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
                outcomes.append((window["id"], _assert_load_table(value, name, window, summary, population)))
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
    return outcomes


def _assert_load_table(value, name, window, summary, population):
    """I5: load stages agree with the load table; ledgers equal the check's."""
    checks = {c.id: c.metrics for c in value.checks if c.target == name}
    load_points = checks.get("load", {}).get("points", [])
    points = [p for p in load_points if str(p.get("id")) == str(window["stage_id"])]
    drops = summary["metrics"]["drops"]["value"]
    if points:
        point, = points
        assert point.get("pattern") != "interference" and not point.get("interference")
        assert drops == [{key: point.get(key) for key in LEDGER}]
        shapes = {(r.load_point or {}).get("shape") for r in population}
        groups = [g for g in point.get("groups", []) if g.get("shape") in shapes]
        all_valid = population and all(request_outcome(r) == "ok" for r in population)
        full_usage = all(r.output_tokens is not None for r in population)
        if not (len(groups) == 1 and all_valid and full_usage):
            return "load: not comparable"
        group, = groups
        completed = sum(r.status == "completed" for r in population)
        assert group["completed_requests_per_second"] * group["throughput_window_seconds"] == pytest.approx(completed)
        assert _value(summary, "request_throughput")[0] == pytest.approx(group["completed_requests_per_second"])
        assert _value(summary, "output_throughput")[0] == pytest.approx(group["aggregate_output_tokens_per_second"])
        # Average/peak concurrency are measured while sending, as the Load table's in-flight.
        assert _value(summary, "average_concurrency")[0] == pytest.approx(group["client_mean_inflight"])
        assert _value(summary, "peak_concurrency")[0] == group["client_peak_inflight"]
        return "load: agrees"
    named = {str((r.load_point or {}).get("point_id")) for r in population if r.load_point}
    interference = [p for p in load_points if str(p.get("id")) in named]
    if interference:
        # Interference phases own ``<point>.<phase>`` stages; the Load table reports
        # the point (both phases) as one row, so there is no per-stage agreement.
        point, = interference
        assert point.get("pattern") == "interference" and point.get("interference"), point.get("id")
        assert str(window["stage_id"]).startswith(str(point["id"]) + "."), window["stage_id"]
        return "load: interference phase"
    user = checks.get("multi_user", {}).get("multi_user", {})
    user_window = next((w for w in user.get("windows", []) if w.get("phase") == "measurement" and w.get("id") == window["cohort_id"]), None)
    if user_window is not None and user_window.get("offer_accounting"):
        assert drops == [{"id": window["cohort_id"], **user_window["offer_accounting"]}]
        return "multi-user ledger"
    return "no check"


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

def _suite(monkeypatch, config, *, load, delay=DELAY):
    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    monkeypatch.setattr(FakeClient, "delay", delay)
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
        return _assembled(run, config, [load_test.result(run, config.targets[0])])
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


def _row_16(monkeypatch):
    return _suite(monkeypatch, _load_config({"concurrent": {"enabled": True, "levels": [1, 2, 4]}, "constant": {"enabled": True}, "rates": [5, 10]}), load=True)


def _row_17(monkeypatch):
    # Latency far above the offer period: the arrival stage drains for longer than
    # it sends at its end, so sending-only and sending + drain concurrency differ.
    return _suite(monkeypatch, _load_config({"concurrent": {"enabled": True, "levels": [3]}, "constant": {"enabled": True}, "rates": [10]}),
                  load=True, delay=.45)


def _row_18(monkeypatch):
    # Every user activates late, so the first activation step offers 0 requests/s.
    return _suite(monkeypatch, _user_config(duration_seconds=.5, arrivals={"requests_per_second": 20, "activations": {"user-01": .1, "user-02": .25}}),
                  load=False)


def _row_19(monkeypatch):
    # C4 sends 1.6–2.6 s; the 2.9 s deadline cancels its requests mid-drain.
    config = _load_config({"concurrent": {"enabled": True, "levels": [2, 4]}, "constant": {"enabled": True}, "rates": [10]},
                          max_duration_seconds=2.9)
    return _suite(monkeypatch, config, load=True, delay=.8)


EXECUTED = {"1 load concurrency levels": _row_1, "2 load request budget": _row_2_budget, "2 load deadline": _row_2_deadline,
            "3 load arrival constant": _row_3, "4 load bursts": _row_4, "5 load mixed": _row_5,
            "6 interference short_during_long": _row_6, "7 multi-user activations": _row_7,
            "8 multi-user activations + bursts": _row_8, "9 multi-user recovery": _row_9,
            "10 scale-down follow-up": _row_10, "11 interrupted multi-user activation": _row_11,
            "16 three levels mixed concurrency/arrival": _row_16, "17 arrival long drain": _row_17,
            "18 all-late multi-user activations": _row_18, "19 deadline mid-drain": _row_19}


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
    outcomes = dict(assert_stage_invariants(value))
    assert_window_advice(value)
    if row.startswith(("1 ", "3 ", "16", "17")):
        assert "load: agrees" in outcomes.values(), outcomes
    if row.startswith("19"):
        drain = rows[-1]
        assert drain["kind"] == "drain" and drain["start_ms"] < drain["end_ms"] == 2900, drain
        stage = next(s for s in stages if len(rows) - 1 in s["schedule_indices"])
        records = {r.id: r for r in value.requests}
        population = [record for record in records.values() if str(stage["stage_id"]) in _identities([record])]
        assert any(record.status == "cancelled" for record in population), "cut mid-drain"
        completed = sum(request_outcome(record) == "ok" for record in population)
        assert _value(_summary(value, stage["id"]), "request_throughput")[0] == pytest.approx(
            completed / stage["duration_s"]
        )
    if row.startswith("6"):
        # The interference skip is explicit: both phases are interference stages.
        assert set(outcomes.values()) == {"load: interference phase"}, outcomes
        check, = (check for check in value.checks if check.id == "load")
        point, = check.metrics["points"]
        short, = (group for group in point["groups"] if group["shape"] == "short_short")
        # The saved point's correct work includes baseline and probe responses.
        assert short["correct_work_meeting_limits"] == 400
        probe, = (stage for stage in stages if stage["stage_id"] == f"{point['id']}.probe"
                  and "role=short_stream" in stage["cohort_id"])
        metrics = _summary(value, probe["id"])["metrics"]
        assert metrics["completed"]["value"] == 200
        assert metrics["request_throughput"]["value"] == pytest.approx(200 / probe["duration_s"])
        goodput = metrics["goodput"]
        assert goodput["value"] is None
        assert goodput["state"] == "insufficient_evidence"
        assert "whole interference point" in goodput["reason"]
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


def test_row_13_open_live_sending_row_still_draws_its_band():
    # B2: only closed zero-width rows are left off the chart; an open row draws to now.
    first = POINT.replace("c2", "c1")
    records = [_load_record("a", 0, 500, first), _load_record("b", 200, 1100, first)]
    rows = [_row(first, "concurrency", 0, 1000, 1), _row(first + ".drain", "drain", 1000, 1100, 1)]
    snapshot = _live(_hand(records, rows), 700)
    assert snapshot.observations["targets"][snapshot.requests[0].target]["schedule_transitions"][0]["end_ms"] is None
    stage, = _stages(snapshot)
    summary = _summary(snapshot, stage["id"])
    bands = summary["schedule_intervals"]
    assert len(bands) == 1 and bands[0]["end_elapsed_s"] > bands[0]["elapsed_s"], bands
    assert _value(summary, "request_throughput")[0] == pytest.approx(1 / stage["duration_s"])


@pytest.mark.parametrize(("snapshot_at", "open_kind", "completions", "duration"), [
    (.7, "arrival_rate", 2, .65),
    (1.1, "drain", 4, 1.05),
])
def test_live_load_stage_displays_measured_rates_with_an_unfinished_point(
    monkeypatch, snapshot_at, open_kind, completions, duration,
):
    config = _load_config({"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [5]})
    monkeypatch.setattr(FakeClient, "delay", .45)

    async def scenario():
        run, target = runner._Run(config, None, None), config.targets[0]
        task = asyncio.create_task(load_test.execute(run, target, FakeClient(target, config)))
        try:
            await asyncio.sleep(snapshot_at)
            assert not task.done()
            snapshot = _assembled(run, config)
            observation = snapshot.observations["targets"][target.name]
            point, = observation["load_test"]["points"]
            assert point["not_run"] and point["observation_seconds"] == 0
            row = observation["schedule_transitions"][-1]
            assert row["kind"] == open_kind and row["end_ms"] is None
            stage, = _stages(snapshot)
            summary = _summary(snapshot, stage["id"])
            assert stage["duration_s"] == pytest.approx(duration)
            assert _value(summary, "request_throughput") == (pytest.approx(completions / duration), completions)
            assert summary["metrics"]["request_throughput"]["state"] == "measured"
        finally:
            await task

    run_load_virtual(monkeypatch, scenario())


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


def _summary(value, window_id):
    return build_performance(value, window=window_id)["targets"][0]["summaries"][window_id]


@pytest.mark.parametrize("fault", [
    None, "missing completion", "arrival clock", "late completion", "saved drain", "schedule drain", "missing drain",
])
def test_saved_load_stage_reconciles_its_rates_with_the_observation_window(monkeypatch, tmp_path, fault):
    from giraffe.cli_parser import load_report
    from giraffe.reporting import write_report

    config = _load_config({"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [5, 10]})
    report = _suite(monkeypatch, config, load=True, delay=.45)
    check, = (check for check in report.checks if check.id == "load")
    first_point, second_point = check.metrics["points"]
    member = next(row for row in report.requests if row.id == first_point["request_ids"][0])
    assert member.arrival_elapsed_ms == pytest.approx(member.elapsed_ms + member.dispatch_lag_ms)
    if fault == "missing completion":
        assert member.completed_ms is not None
        member.completed_ms = None
    elif fault == "arrival clock":
        # This request still ends inside the observation window. Its two clocks disagree.
        member.arrival_elapsed_ms += 10
    elif fault == "late completion":
        member.completed_ms = first_point["sending_start_ms"] + first_point["observation_seconds"] * 1000 + 10
    elif fault == "saved drain":
        first_point["drain_seconds"] += .01
    elif fault in ("schedule drain", "missing drain"):
        rows = report.observations["targets"][check.target]["schedule_transitions"]
        drain_row, = (row for row in rows if row["stage_id"] == first_point["id"] + ".drain")
        if fault == "schedule drain":
            drain_row["end_ms"] += 10
        else:
            rows.remove(drain_row)
            first_point["drain_seconds"] += .01
            first_point["observation_seconds"] += .01
    saved = load_report(write_report(report, tmp_path / "run"))

    target = build_performance(saved)["targets"][0]
    first, second = [window for window in target["windows"] if window["kind"] == "stage"]
    assert first["cohort_id"] == second["cohort_id"]
    if fault == "missing completion":
        full, = [window for window in target["windows"] if window["kind"] == "full"]
        # The Full view needs an absolute completion timestamp to select work.
        rate = _value(_summary(saved, full["id"]), "request_throughput")[0]
        assert rate == pytest.approx(14 / full["duration_s"])
    for stage, point, count, drain in ((first, first_point, 5, .25), (second, second_point, 10, .35)):
        observation = observe_load(saved, target=check.target, point_id=point["id"])
        assert stage["sending_s"] == pytest.approx(1)
        assert stage["drain_s"] == pytest.approx(drain + (.01 if stage is first and fault == "schedule drain" else 0))
        summary = _summary(saved, stage["id"])
        metrics = summary["metrics"]
        assert stage["request_count"] == observation["counts"]["completed"] == count
        assert metrics["attempted"]["value"] == metrics["completed"]["value"] == count
        assert metrics["drops"]["value"][0]["dispatched"] == count
        assert {target["request_series"][index]["request_id"] for index in summary["request_row_indices"]} == set(point["request_ids"])

        consistent = stage is second or fault in (None, "missing completion")
        point_consistent = consistent or fault in ("schedule drain", "missing drain")
        assert observation["window"]["consistent"] is point_consistent
        if consistent:
            rates = observation["rates"]
            assert metrics["dispatch_rate"]["value"] == pytest.approx(count)
            assert metrics["request_throughput"]["value"] == pytest.approx(count / (1 + drain))
            assert metrics["request_throughput"]["value"] == pytest.approx(rates["completed_requests_per_second"])
            assert metrics["output_throughput"]["value"] == pytest.approx(rates["aggregate_output_tokens_per_second"])
            assert metrics["request_throughput"]["sample_count"] == metrics["output_throughput"]["sample_count"] == count
            assert rates["correct_work_per_second"] == pytest.approx(count / (1 + drain))
            assert metrics["goodput"]["value"] == pytest.approx(rates["correct_work_per_second"])
            assert metrics["highest_acceptable_rate"]["value"] == point["rate"]
            if stage is first and fault == "missing completion":
                for key in ("average_concurrency", "peak_concurrency", "output_per_in_flight", "total_per_in_flight"):
                    assert _value(summary, key) == (None, 0), key
                    assert metrics[key]["state"] == "insufficient_evidence", key
                    assert metrics[key]["reason"], key
            else:
                assert metrics["average_concurrency"]["value"] > 0
                assert metrics["output_per_in_flight"]["value"] > 0
                if stage is second and fault in (None, "missing completion"):
                    assert metrics["average_concurrency"]["value"] == pytest.approx(3.7)
                    assert metrics["peak_concurrency"]["value"] == 5
        else:
            if not point_consistent:
                assert observation["rates"]["completed_requests_per_second"] is None
            for key in ("dispatch_rate", *THROUGHPUTS, "output_per_in_flight", "total_per_in_flight",
                        "goodput", "highest_acceptable_rate"):
                assert metrics[key]["value"] is None, key
                assert metrics[key]["state"] == "insufficient_evidence", key
                assert metrics[key]["reason"], key


def _close_rates(monkeypatch, *, max_completion_ms=1000):
    config = _load_config({"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [5, 5.000001]})
    config.load_test.pass_criteria.max_completion_ms = max_completion_ms
    return _suite(monkeypatch, config, load=True)


def test_distinct_arrival_rates_keep_separate_stages_and_load_points(monkeypatch):
    value = _close_rates(monkeypatch)
    first, second = _stages(value)
    assert first["cohort_id"] == second["cohort_id"]
    assert first["stage_id"].endswith("_r5") and first["stage_id"] != second["stage_id"]
    assert (first["label"], second["label"]) == ("5 requests/s", "5.000001 requests/s")
    assert (first["request_count"], second["request_count"]) == (5, 6)
    assert [outcome for _, outcome in assert_stage_invariants(value)] == ["load: agrees"] * 2


def test_saved_rounded_stage_ids_use_the_recorded_arrival_rate(monkeypatch):
    from giraffe.reporting import compare_baseline

    value = _close_rates(monkeypatch)
    value = compare_baseline(value, value.model_copy(deep=True))
    first, second = _stages(value)
    # Older writers rounded both IDs to _r5 but recorded the exact rates on
    # requests, schedule rows and load points. The last dispatch is at cutoff.
    value.requests[-1].dispatch_ms = second["sending_end_ms"]
    value.performance["performance_schema"] = 2
    saved = RunReport.model_validate_json(value.model_dump_json().replace(second["stage_id"], first["stage_id"]))
    first, second = _stages(saved)
    for stage, indices in ((first, range(5)), (second, range(5, 11))):
        summary = _summary(saved, stage["id"])
        assert stage["request_count"] == len(indices)
        assert summary["request_row_indices"] == list(indices)
        assert _value(summary, "request_throughput")[0] == pytest.approx(len(indices) / stage["duration_s"])
        ledger, = _value(summary, "drops")[0]
        assert ledger["scheduled"] == len(indices)
        capacity, = _value(summary, "baseline_capacity")[0]
        assert capacity["current"]["rate"] == saved.requests[indices.start].load_point["rate"]


@pytest.fixture
def pooled_close_rates(monkeypatch):
    # Reproduce the old writer before the Load check recomputes its results.
    test_points = load_test.test_points

    def rounded_points(settings):
        points = test_points(settings)
        points[1]["id"] = points[0]["id"]
        return points

    with monkeypatch.context() as patch:
        patch.setattr(load_test, "test_points", rounded_points)
        value = _close_rates(patch, max_completion_ms=50)
    points = next(check.metrics["points"] for check in value.checks if check.id == "load")
    assert points[0]["request_ids"] == points[1]["request_ids"]
    return value


def test_pooled_legacy_load_evidence_is_not_attributed_to_either_stage(pooled_close_rates):
    for stage, count in zip(_stages(pooled_close_rates), (5, 6), strict=True):
        summary = _summary(pooled_close_rates, stage["id"])
        assert _value(summary, "attempted")[0] == count
        drops = summary["metrics"]["drops"]
        assert drops["value"] is None and drops["cause"] == "data_missing"
        assert "No reliable scheduled-arrival ledger" in drops["reason"]
        assert _value(summary, "latency_attainment")[0] is None


@pytest.mark.parametrize("pooled_side", ["current", "baseline"])
def test_capacity_excludes_pooled_legacy_snapshots(monkeypatch, pooled_close_rates, pooled_side):
    from giraffe.reporting import compare_baseline

    clean = _close_rates(monkeypatch, max_completion_ms=50)
    compared = (compare_baseline(pooled_close_rates, clean) if pooled_side == "current"
                else compare_baseline(clean, pooled_close_rates))
    # Older comparisons classified two failed points as unchanged even when
    # more requests were counted than scheduled. Replay that persisted result.
    points = compared.baseline["targets"][0]["load_test"]["points"]
    assert len(points) == 2
    for point in points:
        assert point[pooled_side]["dispatched"] > point[pooled_side]["scheduled"]
        point["acceptance_change"] = "unchanged_not_accepted"
    # Schema 4 also cached those rows in the default full-window summary.
    compared.performance["performance_schema"] = 4
    target = compared.performance["targets"][0]
    cached = target["summaries"][target["default_window"]]["metrics"]["baseline_capacity"]
    cached.update(value=points, state="measured")
    saved = RunReport.model_validate_json(compared.model_dump_json())
    target = build_performance(saved)["targets"][0]
    assert _value(target["summaries"][target["default_window"]], "baseline_capacity")[0] is None
    assert [window["kind"] for window in target["windows"]] == ["full", "stage", "stage"]
    for window in target["windows"]:
        assert _value(_summary(saved, window["id"]), "baseline_capacity")[0] is None


def test_row_16_zero_width_rows_draw_no_band_but_still_pair(monkeypatch):
    # F4: the constant 5 requests/s stage closes a zero-width drain strictly inside
    # the full window; it pairs with its stage but is not a chart band.
    value = _row_16(monkeypatch)
    rows = value.observations["targets"][value.requests[0].target]["schedule_transitions"]
    target = build_performance(value)["targets"][0]
    full, = [w for w in target["windows"] if w["kind"] == "full"]
    inside = [index for index, row in enumerate(rows)
              if row["end_ms"] <= row["start_ms"] and full["start_ms"] < row["start_ms"] < full["end_ms"]]
    assert inside, "the three-level run records a zero-width row inside the full window"
    assert all(any(index in w["schedule_indices"] for w in target["windows"] if w["kind"] == "stage") for index in inside)
    bands = _summary(value, full["id"])["schedule_intervals"]
    assert [(b["stage_id"], b["label"]) for b in bands] == [(r["stage_id"], r["label"]) for r in rows if r["end_ms"] > r["start_ms"]]
    assert all(b["end_elapsed_s"] > b["elapsed_s"] for b in bands)


def test_row_18_all_late_activations_omit_the_idle_step(monkeypatch):
    # F3: nobody is due before the first activation, so the 0 requests/s step is
    # not part of any label, offered rate or band, and no time is negative.
    value = _row_18(monkeypatch)
    rows = value.observations["targets"][value.requests[0].target]["schedule_transitions"]
    assert rows[0]["intended_rate_rps"] == 0 and min(r.dispatch_ms for r in value.requests) > rows[0]["start_ms"]
    target = build_performance(value)["targets"][0]
    stage, = [w for w in target["windows"] if w["kind"] == "stage"]
    full, = [w for w in target["windows"] if w["kind"] == "full" and w["cohort_id"] == stage["cohort_id"]]
    assert stage["label"] == "20 requests/s → 40 requests/s"
    assert full["stage_labels"] == [stage["label"]]
    # The idle step stays in the stage: it starts at the first row and sends over it.
    assert stage["schedule_indices"][0] == 0 and stage["start_ms"] == rows[0]["start_ms"]
    for window in target["windows"]:
        assert "–" in window["selection_label"] and "(-" not in window["selection_label"], window["selection_label"]
    # The full window and its stage share one origin: the earlier stage start.
    assert f"({(full['start_ms'] - stage['start_ms']) / 1000:,.2f}–" in full["selection_label"], full["selection_label"]
    assert full["start_ms"] > stage["start_ms"]
    for window in (stage, full):
        summary = _summary(value, window["id"])
        assert summary["metrics"]["offered_rate"]["value"] == [20, 40]
        assert [b["label"] for b in summary["schedule_intervals"]] == ["20 requests/s", "40 requests/s", "Drain"]


def test_per_in_flight_divides_by_own_sending_and_drain_occupancy():
    # R1: shown Average concurrency covers sending only (as the Load table);
    # per-in-flight keeps the stage's own sending + drain occupancy.
    records = [_load_record("a", 0, 600), _load_record("b", 300, 1200)]
    value = _hand(records, [_row(POINT, "concurrency", 0, 1000), _row(POINT + ".drain", "drain", 1000, 1500)])
    stage, = _stages(value)
    metrics = _summary(value, stage["id"])["metrics"]
    own = concurrency_series(records, 0, 1500)["average"]
    assert (own, metrics["average_concurrency"]["value"]) == (1.0, 1.3)
    throughput = metrics["output_throughput"]["value"]
    assert metrics["output_per_in_flight"]["value"] == pytest.approx(throughput / own)
    assert metrics["output_per_in_flight"]["value"] != pytest.approx(throughput / metrics["average_concurrency"]["value"])
    assert "sending + drain" in metrics["output_per_in_flight"]["source"]


def test_per_in_flight_without_a_value_reports_no_samples():
    # F2: no input tokens, so no total throughput and no total per-in-flight ratio.
    records = [_load_record("a", 0, 600), _load_record("b", 300, 1200)]
    value = _hand(records, [_row(POINT, "concurrency", 0, 1000), _row(POINT + ".drain", "drain", 1000, 1500)])
    assert all(r.input_tokens is None for r in records)
    for window in build_performance(value)["targets"][0]["windows"]:
        metrics = _summary(value, window["id"])["metrics"]
        assert metrics["total_per_in_flight"]["value"] is None
        assert metrics["total_per_in_flight"]["sample_count"] == 0, window["id"]
        assert metrics["output_per_in_flight"]["sample_count"] == 2, window["id"]


@pytest.mark.parametrize(("gap", "paired"), [(WINDOW_TOLERANCE_MS / 2, True), (WINDOW_TOLERANCE_MS * 2, False)])
def test_drain_pairs_only_within_the_observation_window_tolerance(gap, paired):
    records = [_load_record("a", 0, 600), _load_record("b", 300, 1200)]
    value = _hand(records, [_row(POINT, "concurrency", 0, 1000), _row(POINT + ".drain", "drain", 1000 + gap, 1500)])
    stage, = _stages(value)
    assert stage["schedule_indices"] == ([0, 1] if paired else [0])
    assert stage["end_ms"] == (1500 if paired else 1200)
    if paired:
        # The harness pairing clause assumes producer rows (drain at the sending end).
        assert_stage_invariants(value, partial=True)


def test_unnamed_row_overlapping_a_stage_never_becomes_a_stage():
    # T3: ownership is identity only. A row no record names, overlapping this
    # stage's dispatches in time, is neither a stage nor a source of requests.
    other = POINT[:-1] + "8"
    records = [_load_record("a", 0, 600), _load_record("b", 300, 1200), _load_record("c", 500, 900)]
    rows = [_row(POINT, "concurrency", 0, 1000), _row(POINT + ".drain", "drain", 1000, 1500),
            _row(other, "concurrency", 200, 800, 8), _row(other + ".drain", "drain", 800, 900, 8)]
    value = _hand(records, rows)
    assert any(200 <= r.dispatch_ms <= 800 for r in records)
    target = build_performance(value)["targets"][0]
    stage, = _stages(value)
    full, = [w for w in target["windows"] if w["kind"] == "full"]
    assert (stage["stage_id"], stage["request_count"], stage["schedule_indices"]) == (POINT, 3, [0, 1])
    assert (full["stage_count"], full["schedule_indices"]) == (1, [0, 1])
    assert_stage_invariants(value, partial=True)


def test_idle_step_does_not_change_the_band_label_of_a_one_step_stage():
    # An idle (0 requests/s) step is dropped before step labelling, so a stage
    # left with one active step keeps the producer label, as without the idle step.
    from tests.test_performance import record, report as make_report
    window = "multi_user_2_arrivals"

    def request(identifier, start, end):
        return record(identifier, start=start, end=end).model_copy(update=dict(
            scenario=window, condition_id=window, check_ids=["multi_user"], output_tokens=5,
            workload={"window_id": window, "role": "arrivals"}))

    def row(start, end, rate, kind="arrival_rate"):
        return dict(stage_id=window + (".drain" if kind == "drain" else ""), check_id="multi_user", kind=kind,
                    label="Drain" if kind == "drain" else "arrivals", pattern="steady_with_bursts",
                    start_ms=start, end_ms=end, intended_concurrency=None, intended_rate_rps=rate)

    bands = {}
    for name, rows in (("idle first", [row(0, 100, 0), row(100, 200, 20), row(200, 300, 0, "drain")]),
                       ("no idle", [row(0, 200, 20), row(200, 300, 0, "drain")])):
        value = make_report([request("a", 120, 150), request("b", 150, 260)],
                            observations={"targets": {"t": {"schedule_transitions": rows}}})
        stage, = _stages(value)
        bands[name] = [band["label"] for band in _summary(value, stage["id"])["schedule_intervals"]]
    assert bands["idle first"] == bands["no idle"] == ["arrivals", "Drain"], bands
