"""Metric value presence agrees with its declared state."""
import pytest

from giraffe import performance, states, telemetry
from tests.performance_fixture import synthetic_report_1000
from tests.test_performance import record, report
from tests.test_performance_telemetry import counters, snapshot


def metric(value=None, **kwargs):
    return performance.metric(value, label="Test", unit="ms", source="test", target="t", window="full", **kwargs)


def metric_rows(value):
    if isinstance(value, dict):
        if {"value", "state", "reason", "action"} <= value.keys():
            yield value
        for child in value.values():
            yield from metric_rows(child)
    elif isinstance(value, list):
        for child in value:
            yield from metric_rows(child)


def assert_envelopes(value):
    rows = list(metric_rows(value))
    assert rows
    for row in rows:
        assert row["state"] in states.METRIC_STATES, row
        assert (row["value"] is not None) == (row["state"] in states.METRIC_VALUE_STATES), row


def test_value_states_are_declared():
    assert states.METRIC_VALUE_STATES == {"measured", "estimated"}
    assert states.METRIC_VALUE_STATES <= set(states.METRIC_STATES)
    assert states.describe()["metric_value_states"] == ["measured", "estimated"]


@pytest.mark.parametrize("value", [0, False, {}, [], 1.5])
def test_value_presence_is_not_truthiness(value):
    assert metric(value)["state"] == "measured"
    assert_envelopes(metric(value))


@pytest.mark.parametrize("state,value", [("unknown", None), ("measured", None), ("estimated", None),
                                         ("not_collected", 0), ("not_applicable", {})])
def test_strict_guard(state, value, monkeypatch):
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", True)
    with pytest.raises(AssertionError, match="metric"):
        states.check_metric_state(state, value)


def test_production_guard_warns(monkeypatch, caplog):
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    states.check_metric_state("not_measured", 0)
    assert "metric" in caplog.text


def test_all_states_enforce_value_presence():
    for state in states.METRIC_STATES:
        has_value = state in states.METRIC_VALUE_STATES
        states.check_metric_state(state, 0 if has_value else None)
        with pytest.raises(AssertionError, match="metric"):
            states.check_metric_state(state, None if has_value else 0)


def test_constructors_guard_invalid_rows():
    with pytest.raises(AssertionError, match="metric"):
        metric(1, state="not_collected")
    with pytest.raises(AssertionError, match="metric"):
        metric(state="unknown")
    with pytest.raises(AssertionError, match="metric"):
        telemetry._derived(None, "ms", "test", state="measured")
    with pytest.raises(AssertionError, match="metric"):
        telemetry._derived(0, "ms", "test", state="not_observed")
    for state in states.METRIC_STATES:
        row = telemetry._derived(0 if state in states.METRIC_VALUE_STATES else None, "ms", "test", state=state)
        assert_envelopes(row)


def recorder(monkeypatch):
    calls = []
    check = states.check_metric_state
    monkeypatch.setattr(states, "check_metric_state", lambda state, value: (calls.append((state, value is None)), check(state, value)))
    return calls


def test_window_guard_sees_availability_states(monkeypatch):
    calls = recorder(monkeypatch)
    target = performance.build_performance(report([record()]))["targets"][0]
    summary = target["summaries"][target["selected_window"]]
    rows = [*summary["metrics"].values(), *summary["distributions"].values()]
    assert any(row["state"] == "insufficient_evidence" for row in rows)
    for row in rows:
        assert (row["state"], row["value"] is None) in calls, row


def test_server_guard_covers_skipped_rows(monkeypatch):
    calls = recorder(monkeypatch)
    rows = telemetry.derive_server_metrics({}).values()
    assert {row["state"] for row in rows} == {"not_collected"}
    assert calls[-len(rows):] == [("not_collected", True)] * len(rows)


def test_representative_report_sweep():
    from tests.test_multi_user_reporting import user_report

    samples = [snapshot(counters("a", 1, 1), 0), snapshot(counters("a", 3, 2), 2)]
    for data in ({}, {"snapshots": samples}):
        assert_envelopes(telemetry.derive_server_metrics(data))
    reports = [report([]), report([record()]), synthetic_report_1000()]
    reports.extend([user_report(), user_report(missing=True)])
    reports.append(report([record()], observations={"targets": {"t": {"serving_telemetry": {"snapshots": samples}}}}))
    for saved in reports:
        output = performance.build_performance(saved)
        assert_envelopes(output)
        for target in output["targets"]:
            for window in target["windows"]:
                assert_envelopes(performance.build_performance(saved, target=target["target"], window=window["id"]))
