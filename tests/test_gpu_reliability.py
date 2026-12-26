"""GPU verdicts require fresh per-device evidence, and inspect adverse values."""

import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from giraffe import telemetry
from giraffe.models import Reason, RunConfig, Target


NAMES = ["DCGM_FI_DEV_FB_USED_BYTES", "DCGM_FI_DEV_GPU_UTIL_RATIO", "DCGM_FI_DEV_GPU_TEMP_CELSIUS",
         "DCGM_EXP_CLOCK_EVENTS_COUNT", "DCGM_FI_DEV_XID_ERROR"]
WINDOW_MS = 300000
BLANK = 9223372036854775794  # DCGM's int64 blank sentinel.
FIXTURE = Path(__file__).parent / "fixtures" / "dcgm_exporter_4.10.0_default.prom"


def gpu_lines(labels, values, *, timestamp=None, window=WINDOW_MS):
    """Values are memory, utilization, temperature, clock events, XID; clock events are a gpu_idle
    count, a (count, clock_event) pair (event None for the exporter's unlabeled row), a list of pairs,
    or None to omit DCGM_EXP_CLOCK_EVENTS_COUNT."""
    suffix = f" {timestamp}" if timestamp is not None else ""
    lines = []
    for name, value in zip(NAMES, values):
        if name != "DCGM_EXP_CLOCK_EVENTS_COUNT":
            lines.append(f"{name}{{{labels}}} {value}{suffix}")
            continue
        events = [] if value is None else value if isinstance(value, list) else [
            value if isinstance(value, tuple) else (value, "gpu_idle")]
        extra = f',window_size_in_ms="{window}"' if window is not None else ""
        lines += [f'{name}{{{labels}{extra}' + (f',clock_event="{event}"' if event else "") + f"}} {count}{suffix}"
                  for count, event in events]
    return lines


def snapshot(devices=None, *, timestamp=None, elapsed=0, window=WINDOW_MS):
    devices = {"0": [100, .3, 45, 0, 0]} if devices is None else devices
    body = "\n".join(line for gpu, values in devices.items()
                     for line in gpu_lines(f'gpu="{gpu}"', values, timestamp=timestamp, window=window))
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"])
    return {"elapsed_seconds": elapsed, "collected_at": telemetry.stamp(),
            **telemetry.parse(body, target, config)}


def clock_run(*events, gap=1, window=WINDOW_MS):
    """One fresh device whose DCGM_EXP_CLOCK_EVENTS_COUNT form changes per scrape."""
    return telemetry.assess_gpu([snapshot({"0": [100 + i, .3, 45, value, 0]}, elapsed=i * gap, window=window)
                                 for i, value in enumerate(events)], 600)


def test_gpu_frozen_untimestamped_values_have_unknown_freshness():
    metrics, status, summary, _reasons = telemetry.assess_gpu([snapshot(), snapshot(elapsed=1)], 60)
    assert status == "inconclusive"
    assert metrics["devices"][0]["freshness"] == "unknown"
    # Clock-event counts are rolling counts, not measurements, so they add no family.
    assert metrics["devices"][0]["unknown_freshness_families"] == ["device_errors", "memory", "temperature",
                                                                   "utilization"]
    assert "not device health certification" in summary


def test_gpu_fresh_timestamps_establish_freshness_without_value_changes():
    metrics, status, summary, _reasons = telemetry.assess_gpu([snapshot(timestamp=time.time() * 1000)], 60)
    assert status == "pass"
    assert metrics["devices"][0]["freshness"] == "source timestamps"
    assert "not device health certification" in summary


def test_gpu_value_changes_across_scrapes_establish_device_freshness():
    metrics, status, _, _reasons = telemetry.assess_gpu(
        [snapshot(), snapshot({"0": [101, .3, 45, 0, 0]}, elapsed=1)], 60)
    assert status == "pass"
    assert metrics["devices"][0]["freshness"] == "values changed across scrapes"


def test_gpu_new_label_series_is_not_a_value_change():
    first = snapshot()
    second = snapshot({"0": [101, .3, 45, 0, 0]}, elapsed=1)
    for sample in second["samples"]:
        sample["labels"]["pod"] = "replacement"
    assert telemetry.assess_gpu([first, second], 60)[1] == "inconclusive"


def test_gpu_each_device_requires_all_required_families():
    snap = snapshot({"0": [100, .3, 45, 0, 0], "1": [100]}, timestamp=time.time() * 1000)
    metrics, status, _, _reasons = telemetry.assess_gpu([snap], 60)
    assert status == "inconclusive"
    assert not metrics["devices"][0]["missing_families"]
    assert metrics["devices"][1]["missing_families"] == ["device_errors", "temperature", "utilization"]
    assert metrics["unavailable_families"] == ["device_errors", "temperature", "throttling", "utilization"]


def test_gpu_one_changing_device_cannot_establish_another_devices_freshness():
    first = snapshot({"0": [100, .3, 45, 0, 0], "1": [100, .3, 45, 0, 0]})
    second = snapshot({"0": [101, .3, 45, 0, 0], "1": [100, .3, 45, 0, 0]}, elapsed=1)
    metrics, status, _, _reasons = telemetry.assess_gpu([first, second], 60)
    assert status == "inconclusive"
    assert metrics["devices"][1]["freshness"] == "unknown"


def fixture_scrape(elapsed, *, memory=72031739904, utilization=0.42):
    body = FIXTURE.read_text()
    body = re.sub(r"^(DCGM_FI_DEV_FB_USED_BYTES\{.*\}) \S+$", rf"\g<1> {memory}", body, flags=re.M)
    body = re.sub(r"^(DCGM_FI_DEV_GPU_UTIL_RATIO\{.*\}) \S+$", rf"\g<1> {utilization}", body, flags=re.M)
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"])
    return {"elapsed_seconds": elapsed, "collected_at": telemetry.stamp(), **telemetry.parse(body, target, config)}


def test_gpu_dcgm_exporter_4_10_default_series_pass():
    snaps = [fixture_scrape(0), fixture_scrape(30, memory=72031739905, utilization=0.43)]
    metrics, status, summary, reasons = telemetry.assess_gpu(snaps, 60)
    assert status == "pass", summary
    assert reasons == []
    assert metrics["unavailable_families"] == ["throttling"]
    assert metrics["clock_events_published"] is False and "slowdown is not monitored on any device" in summary
    assert len(metrics["devices"]) == 2
    for row in metrics["devices"]:
        assert not row["missing_families"] and not row["unknown_freshness_families"]
        assert row["hostname"] == "gpu-node-01" and row["identity_verified"]
    units = {s["family"]: s["unit"] for s in snaps[0]["samples"]}
    assert units["memory"] == "bytes" and units["utilization"] == "ratio"


def test_gpu_pod_utilization_above_one_stays_a_ratio():
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"])
    snapshots = []
    for i, utilization in enumerate((.42, 1.2)):
        body = "\n".join(gpu_lines('gpu="0",pod="worker"', [100, utilization, 45, None, 0]))
        snapshots.append(telemetry.parse(body, target, config) |
                         {"phase": "during", "elapsed_seconds": i, "collected_at": telemetry.stamp()})

    metrics, status, _, reasons = telemetry.assess_gpu(snapshots, 60)
    assert status == "pass" and reasons == []
    assert metrics["devices"][0]["freshness"] == "values changed across scrapes"
    summary = telemetry.summarize({"snapshots": snapshots}, .9)
    metric = summary["derived"]["utilization"]
    assert (metric["value"], metric["unit"], metric["sample_count"]) == (1.2, "ratio", 2)
    series = next(row for row in summary["series"] if row["family"] == "utilization")
    assert (series["min"], series["max"], series["peak"]) == (.42, 1.2, 1.2)


@pytest.mark.parametrize("checks,discovery_status", [(["gpu"], "available"), (["serving"], "absent_families")])
def test_gpu_clock_event_rows_are_rolling_counts_not_samples(checks, discovery_status):
    # dcgm-exporter 4.10 emits the unlabeled row whenever its clock-event counts are empty, measured or not;
    # labeled rows count DCGM samples in the trailing window, so neither is a point-in-time measurement.
    placeholder = 'DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",UUID="GPU-0",window_size_in_ms="30000"} 0'
    labeled = 'DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",UUID="GPU-0",clock_event="gpu_idle"} 2 1700000000000'
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=checks, metrics_max_series=2)
    snap = telemetry.parse(placeholder + "\n" + labeled, target, config)
    assert not snap["samples"] and snap["status"] == discovery_status and not snap["series_limit_reached"]
    counts = snap["gpu_clock_counts"]
    assert [row["labels"] for row in counts] == [{"gpu": "0", "UUID": "GPU-0", "window_size_in_ms": "30000"},
                                                 {"gpu": "0", "UUID": "GPU-0", "clock_event": "gpu_idle"}]
    assert [(row["value"], row["stale"]) for row in counts] == [(0, False), (2, True)]
    assert counts[1]["sample_timestamp_ms"] == 1700000000000
    assert "gpu_clock_counts" not in telemetry.parse('DCGM_FI_DEV_FB_USED_BYTES{gpu="0"} 1', target, config)


@pytest.mark.parametrize("clock_first", [True, False])
def test_gpu_clock_count_rows_have_their_own_series_bound(clock_first):
    clock_rows = [f'DCGM_EXP_CLOCK_EVENTS_COUNT{{gpu="{gpu}",UUID="GPU-{gpu}"{event}}} 0'
                  for gpu, event in (("0", ""), ("1", ',clock_event="gpu_idle"'))]
    measured = ['DCGM_FI_DEV_FB_USED_BYTES{gpu="0",UUID="GPU-0"} 100']
    lines = clock_rows + measured if clock_first else measured + clock_rows
    target = Target(name="test", model="model", url="http://localhost:1234")
    snap = telemetry.parse("\n".join(lines), target, RunConfig(targets=[target], checks=["gpu"], metrics_max_series=1))
    assert [s["family"] for s in snap["samples"]] == ["memory"]
    assert [row["labels"] for row in snap["gpu_clock_counts"]] == [{"gpu": "0", "UUID": "GPU-0"}]
    assert snap["truncated_families"] == ["throttling"] and snap["series_limit_reached"]
    metric = telemetry.derive_server_metrics({"snapshots": [snap]})["throttling"]
    assert metric["details"]["partial_coverage"] is True
    assert metric["value"] is None and "reported no adverse" not in metric["reason"]


@pytest.mark.parametrize("loss", ["label_count", "label_value"])
def test_gpu_clock_count_labels_share_the_sample_label_pipeline(loss):
    labels = ('gpu="0",' + ','.join(f'extra{i}="x"' for i in range(16)) if loss == "label_count"
              else 'gpu="' + '0' * 257 + '"')
    target = Target(name="test", model="model", url="http://localhost:1234")
    snap = telemetry.parse(f"DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels}}} 0", target, RunConfig(targets=[target], checks=["gpu"]))
    assert snap["truncated_families"] == ["throttling"]
    assert len(snap["gpu_clock_counts"]) == 1
    assert all(len(v) <= 256 for v in snap["gpu_clock_counts"][0]["labels"].values())


def test_gpu_pre_4_9_exporter_names_give_no_samples_and_name_the_minimum():
    body = "\n".join(f'{name}{{gpu="0",UUID="GPU-0",hostname="h"}} {value}' for name, value in (
        ("DCGM_FI_DEV_FB_USED", 100), ("DCGM_FI_DEV_GPU_UTIL", 30), ("DCGM_FI_DEV_GPU_TEMP", 45),
        ("DCGM_FI_DEV_CLOCK_THROTTLE_REASONS", 0), ("DCGM_FI_DEV_XID_ERRORS", 0)))
    target = Target(name="test", model="model", url="http://localhost:1234")
    snap = telemetry.parse(body, target, RunConfig(targets=[target], checks=["gpu"]))
    assert not snap["samples"]
    metrics, status, summary, reasons = telemetry.assess_gpu([snap | {"elapsed_seconds": 0}], 60)
    assert status == "inconclusive"
    assert reasons == [Reason(code="gpu_measurements_absent")]
    assert "DCGM_FI_DEV_FB_USED_BYTES" in summary and "4.9.0 or newer" in summary


@pytest.mark.parametrize("snaps", [[], [{"status": "connection_failure", "samples": [], "elapsed_seconds": 0}]])
def test_gpu_no_successful_scrape_does_not_blame_exporter_names(snaps):
    metrics, status, summary, reasons = telemetry.assess_gpu(snaps, 60)
    assert status == "inconclusive" and summary.startswith("No GPU telemetry scrape succeeded; ")
    assert reasons == [Reason(code="gpu_no_successful_scrape")]


def test_gpu_successful_scrape_without_gpu_series_names_the_minimum():
    snap = {"status": "absent_families", "samples": [], "elapsed_seconds": 0}
    assert "4.9.0 or newer" in telemetry.assess_gpu([snap], 60)[2]


def test_gpu_frozen_new_xid_fails():
    before = snapshot({"0": [80000, 0, 99, 0, 0]})
    metrics, status, summary, reasons = telemetry.assess_gpu([before, snapshot({"0": [80000, 0, 99, 0, 79]})], 60)
    assert status == "fail"
    assert reasons == [Reason(code="gpu_device_errors", params={"alerts": ["device_errors"]})]
    assert metrics["alerts"][0]["value"] == 79
    assert "not device health certification" in summary


@pytest.mark.parametrize("event", sorted(telemetry.GPU_CLOCK_EVENTS))
def test_gpu_adverse_clock_events_rising_by_two_fail(event):
    before = snapshot({"0": [80000, 0, 99, 0, 0]})
    last = snapshot({"0": [80000, 0, 99, (2, event), 0]}, elapsed=1)
    metrics, status, summary, reasons = telemetry.assess_gpu([before, last], 60)
    assert status == "fail" and "repeated adverse clock events" in summary
    assert reasons == [Reason(code="gpu_device_errors", params={"alerts": ["throttling"]})]
    alert = metrics["alerts"][0]
    assert (alert["family"], alert["clock_event"], alert["value"]) == ("throttling", event, 2)
    assert alert["reasons"] == [telemetry.GPU_CLOCK_EVENTS[event]] and alert["snapshots"] == [1]


@pytest.mark.parametrize("events,gap,window", [
    (((1, "hw_slowdown"),) * 3, 1, WINDOW_MS),
    (((1, "hw_slowdown"), (1, "hw_slowdown"), 0), 30, 60000),
    (((3, "sw_thermal"),), 1, WINDOW_MS)])
def test_gpu_clock_events_before_observation_are_inconclusive_never_fail(events, gap, window):
    metrics, status, summary, reasons = clock_run(*events, gap=gap, window=window)
    assert status == "inconclusive" and not metrics["alerts"]
    assert reasons == [Reason(code="gpu_clock_history_unknown")]
    assert any(w.get("clock_history_unknown") for w in metrics["warnings"])
    assert not any(w.get("history_unknown") for w in metrics["warnings"])
    assert summary.startswith("Adverse clock events predate observation")


def test_gpu_aged_out_clock_events_then_new_ones_fail():
    metrics, status, _, _reasons = clock_run((3, "hw_slowdown"), 0, (3, "hw_slowdown"))
    assert status == "fail" and metrics["alerts"][0]["value"] == 3


def test_gpu_first_known_clock_snapshot_is_a_baseline():
    metrics, status, _, _reasons = clock_run(None, (4, "hw_thermal"))
    assert status == "inconclusive" and not metrics["alerts"]


def test_gpu_unknown_clock_snapshot_does_not_split_rises():
    metrics, status, _, _reasons = clock_run(0, None, (3, "hw_thermal"))
    assert status == "fail" and metrics["alerts"][0]["value"] == 3


@pytest.mark.parametrize("bad_count", ["stale", BLANK, "NaN"])
def test_gpu_unusable_adverse_row_cannot_become_zero_beside_idle(bad_count):
    thermal = (3, "hw_thermal")
    mixed = [(1, "gpu_idle"), thermal if bad_count == "stale" else (bad_count, "hw_thermal")]
    first = snapshot({"0": [100, .3, 45, mixed, 0]})
    if bad_count == "stale":
        collected = datetime.fromisoformat(first["collected_at"]).timestamp()
        first["gpu_clock_counts"][1].update(sample_timestamp_ms=(collected - 120) * 1000, age_seconds=120, stale=True)
    last = snapshot({"0": [101, .3, 45, thermal, 0]}, elapsed=1)
    metrics, status, _, _reasons = telemetry.assess_gpu([first, last], 60)
    assert status == "inconclusive" and not metrics["alerts"]


@pytest.mark.parametrize("label,duplicate", [
    ('clock_event = "hw_thermal"', False),
    ('clock_event="hw_thermal",clock_event="gpu_idle"', True),
])
def test_gpu_clock_event_label_syntax_cannot_invent_a_zero(label, duplicate):
    target = Target(name="test", model="model", url="http://localhost:1234")
    lines = gpu_lines('gpu="0"', [100, .3, 45, 2, 0])
    lines.append(f'DCGM_EXP_CLOCK_EVENTS_COUNT{{gpu="0",window_size_in_ms="{WINDOW_MS}",{label}}} 3')
    first = telemetry.parse("\n".join(lines), target, RunConfig(targets=[target], checks=["gpu"]))
    first.update(elapsed_seconds=0, collected_at=telemetry.stamp())
    last = snapshot({"0": [101, .3, 45, (3, "hw_thermal"), 0]}, elapsed=1)
    metrics, status, _, _reasons = telemetry.assess_gpu([first, last], 60)
    assert status == "inconclusive" and not metrics["alerts"]
    if duplicate:
        assert "throttling" in first["invalid_families"]
    else:
        assert first["gpu_clock_counts"][1]["labels"]["clock_event"] == "hw_thermal"


def test_gpu_unusable_clock_row_preserves_independent_event_and_rise_across_gap():
    # Thermal rises by two across the blank, slowdown by two from that same scrape.
    metrics, status, _, _reasons = clock_run([(1, "hw_thermal"), (3, "hw_slowdown")],
                                   [(BLANK, "hw_thermal"), (1, "hw_slowdown")],
                                   [(3, "hw_thermal"), (3, "hw_slowdown")])
    assert status == "fail"
    assert {a["clock_event"]: a["value"] for a in metrics["alerts"]} == {"hw_thermal": 2, "hw_slowdown": 2}


@pytest.mark.parametrize("history,verdict,evidence", [
    ([(0, -14, 3), (31, -14, 3)], "inconclusive", None),  # The same count aged from 14 to 45 s.
    ([(0, -14, 0), (1, 1, 3)], "inconclusive", None),  # A pre-run zero cannot anchor a rise.
    ([(0, 0, 3), (2, 2, 3), (3, 1, 0), (4, 4, 3)], "inconclusive", None),  # Regressed zero.
    # Conflicting counts for one source time cannot establish a baseline in either order.
    ([(0, 0, 0), (1, 0, 3)], "inconclusive", None),
    ([(0, 0, 0), (1, 0, 3), (2, 2, 3)], "inconclusive", None),
    ([(0, 0, 3), (1, 0, 0), (2, 2, 3)], "inconclusive", None),
    ([(0, 0, 0), (1, 1, 1), (2, 1, 1)], "pass", 1),  # Replaying a single rise adds no event.
    ([(0, 0, 0), (1, 1, 3)], "fail", 1),
    ([(0, 0, 3), (31, 30, 3)], "fail", 1),
    # A source clock starting 4 s ahead must advance to 34 s to cover a full window.
    ([(0, 4, 3), (26, 30, 3)], "inconclusive", None),
    ([(0, 4, 3), (30, 30, 3)], "inconclusive", None),
    ([(0, 4, 3), (26, 30, 3), (31, 30, 3)], "inconclusive", None),
    ([(0, 4, 3), (30, 34, 3)], "fail", 1),
    # A delayed reading can independently prove events if its whole window is in the run.
    ([(0, 0, 0), (40, 40, 0), (45, 35, 3)], "fail", 2),
    ([(0, 0, 0), (40, 40, 0), (45, 35, 1)], "pass", 2),
    ([(0, 0, 0), (40, 40, 0), (45, 25, 3)], "inconclusive", None),
])
def test_gpu_clock_attribution_uses_source_time(monkeypatch, history, verdict, evidence):
    start = 1700000000
    snaps = []
    for elapsed, source, count in history:
        monkeypatch.setattr(time, "time", lambda now=start + elapsed: now)
        snap = snapshot({"0": [100 + elapsed, .3, 45, (count, "hw_thermal"), 0]},
                        elapsed=elapsed, timestamp=(start + source) * 1000, window=30000)
        snap["collected_at"] = datetime.fromtimestamp(start + elapsed, timezone.utc).isoformat()
        snaps.append(snap)
    metrics, status, summary, _reasons = telemetry.assess_gpu(snaps, 60)
    assert status == verdict, summary
    expected_alerts = [(3, [evidence])] if verdict == "fail" else []
    assert [(a["value"], a["snapshots"]) for a in metrics["alerts"]] == expected_alerts
    if verdict == "pass":
        assert [(w["value"], w["snapshots"]) for w in metrics["warnings"]] == [(1, [evidence])]
    elif verdict == "inconclusive":
        assert any(w.get("clock_history_unknown") for w in metrics["warnings"])


def test_gpu_first_count_after_full_window_is_in_run_and_accumulates_once():
    slowdown = (1, "hw_slowdown")
    snaps = [snapshot({"0": [100 + t, .3, 45, event, 0]}, elapsed=t)
             for t, event in [(0, (0, None)), (305, slowdown), (609, 1), (640, slowdown)]]
    metrics, status, _, _reasons = telemetry.assess_gpu(snaps[:2], 60)
    assert status == "pass" and not metrics["alerts"]
    assert [w["snapshots"] for w in metrics["warnings"]] == [[1]]
    metrics, status, _, _reasons = telemetry.assess_gpu(snaps, 60)
    assert status == "fail" and [a["value"] for a in metrics["alerts"]] == [2]


def test_gpu_clock_window_change_starts_a_new_baseline():
    snaps = [snapshot(), snapshot({"0": [101, .3, 45, (3, "hw_slowdown"), 0]}, elapsed=1, window=60000)]
    metrics, status, _, _reasons = telemetry.assess_gpu(snaps, 600)
    assert status == "inconclusive" and not metrics["alerts"]


def test_gpu_flat_clock_events_spanning_the_window_fail():
    metrics, status, _, _reasons = clock_run((3, "hw_power_brake"), (3, "hw_power_brake"), gap=60, window=60000)
    assert status == "fail" and metrics["alerts"][0]["value"] == 3


@pytest.mark.parametrize("events,gap", [
    ([(2, "hw_slowdown"), (4, "hw_slowdown"), (6, "hw_slowdown")], 1),
    ([(5, "hw_slowdown")] * 3, 150), ([(5, "hw_slowdown")] * 3, 1)])
def test_gpu_sustained_slowdown_cannot_pass(events, gap):
    assert clock_run(*events, gap=gap)[1] != "pass"


def test_gpu_clock_event_falls_are_not_subtracted():
    metrics, status, _, _reasons = clock_run(0, (3, "hw_slowdown"), (1, "hw_slowdown"), (2, "hw_slowdown"))
    assert status == "fail" and metrics["alerts"][0]["value"] == 4
    assert metrics["alerts"][0]["snapshots"] == [1, 3]


def test_gpu_clock_event_label_changes_keep_one_timeline():
    snaps = [snapshot({"0": [100 + i, .3, 45, (2, "hw_thermal"), 0]}, elapsed=i) for i in range(2)]
    for snap, pod in zip(snaps, ("a", "b")):
        for sample in snap["samples"] + snap["gpu_clock_counts"]:
            sample["labels"]["pod"] = pod
    metrics, status, _, _reasons = telemetry.assess_gpu(snaps, 600)
    assert status == "inconclusive" and not metrics["alerts"]


@pytest.mark.parametrize("window", [None, "abc", "0"])
def test_gpu_missing_or_unparseable_clock_window_is_unknown(window):
    metrics, status, summary, _reasons = clock_run((3, "hw_slowdown"), (5, "hw_slowdown"), window=window)
    assert status == "pass" and not metrics["alerts"] and not metrics["warnings"]
    assert metrics["clock_events_published"] is True and "cannot prove none occurred" in summary


def test_gpu_duplicate_adverse_clock_series_is_unknown():
    duplicate = [(2, "hw_slowdown"), (2, "hw_slowdown")]
    metrics, status, _, _reasons = clock_run(duplicate, duplicate)
    assert status == "pass" and metrics["clock_events_published"] is True


def test_gpu_single_in_run_adverse_clock_sample_warns():
    metrics, status, _, _reasons = clock_run(0, (1, "sw_thermal"))
    assert status == "pass" and not metrics["alerts"]
    assert [w["clock_event"] for w in metrics["warnings"]] == ["sw_thermal"]


@pytest.mark.parametrize("event", ["gpu_idle", "clocks_setting", "power_cap", "sync_boost", "display_clocks", "new"])
def test_gpu_benign_clock_events_are_informational_and_deduplicated(event):
    metrics, status, _, _reasons = clock_run((4, event), [(6, event), (0, "hw_slowdown")], (5, event))
    assert status == "pass" and not metrics["alerts"]
    assert metrics["informational_clock_events"] == [
        {"gpu": "0", "hostname": "", "clock_event": event, "max_value": 6, "snapshots": [0, 1, 2]}]


def test_gpu_clock_events_on_one_of_two_devices_are_partially_published():
    now = time.time() * 1000
    snaps = [snapshot({"0": [100, .3, 45, 0, 0], "1": [100, .3, 45, None, 0]}, timestamp=now, elapsed=i)
             for i in range(2)]
    metrics, status, summary, _reasons = telemetry.assess_gpu(snaps, 600)
    assert status == "pass" and metrics["clock_events_published"] == "partial"
    assert metrics["unavailable_families"] == ["throttling"]
    assert "slowdown is not monitored on GPU 1;" in summary and "default counters" not in summary


@pytest.mark.parametrize("gap,window", [(61, 60000), (60, 60000), (30, 300000)])
def test_gpu_rolling_clock_counts_never_claim_coverage(gap, window):
    # F2 (review 4897166068): constant counts may all predate the run while every in-run sample was blank.
    metrics, status, summary, _reasons = clock_run(3, 3, gap=gap, window=window)
    assert status == "pass" and "clock_events_covered" not in metrics
    assert metrics["clock_events_published"] is True
    assert ("no new XID, configured temperature violation or repeated in-run adverse clock events were observed; "
            "rolling DCGM clock-event counts cannot prove none occurred;") in summary


def test_gpu_clock_late_window_starts_at_first_fresh_scrape():
    stale = snapshot(timestamp=1700000000000)
    fresh = [snapshot({"0": [100 + t, .3, 45, (3, "hw_slowdown"), 0]}, elapsed=t, window=60000)
             for t in (30, 60)]
    metrics, status, _, _reasons = telemetry.assess_gpu([stale, *fresh], 60)
    assert status == "inconclusive" and not metrics["alerts"]


def test_gpu_truncated_clock_snapshot_is_unknown():
    snaps = [snapshot({"0": [100 + i, .3, 45, value, 0]}, elapsed=i)
             for i, value in enumerate([0, (3, "hw_slowdown")])]
    snaps[1]["truncated_families"] = ["memory"]
    metrics, status, _, _reasons = telemetry.assess_gpu(snaps, 600)
    assert not metrics["alerts"] and status == "inconclusive"


def test_gpu_stale_timestamps_cannot_be_revived_by_value_changes():
    timestamp = (time.time() - 300) * 1000
    metrics, status, _, _reasons = telemetry.assess_gpu(
        [snapshot(timestamp=timestamp),
         snapshot({"0": [101, .3, 45, 0, 0]}, timestamp=timestamp, elapsed=1)], 60)
    assert status == "inconclusive"
    # The published clock-event rows keep throttling available; every measured family is stale.
    assert metrics["unavailable_families"] == ["device_errors", "memory", "temperature", "utilization"]


def test_gpu_explicit_freshness_limit_is_applied_at_assessment():
    snap = snapshot(timestamp=(time.time() - 30) * 1000)
    assert telemetry.assess_gpu([snap], 60)[1] == "pass"
    assert telemetry.assess_gpu([snap], 5)[1] == "inconclusive"


def test_gpu_unidentified_device_does_not_claim_per_device_coverage():
    snap = snapshot(timestamp=time.time() * 1000)
    for sample in snap["samples"] + snap["gpu_clock_counts"]:
        sample["labels"] = {}
    assert telemetry.assess_gpu([snap], 60)[1] == "inconclusive"


def test_gpu_multiple_benign_clock_reasons_are_informational():
    events = [(3, event) for event in ("gpu_idle", "clocks_setting", "power_cap", "sync_boost")]
    metrics, status, _, reasons = clock_run(0, events)
    assert status == "pass" and not metrics["alerts"] and reasons == []
    assert {row["clock_event"] for row in metrics["informational_clock_events"]} == {event for _, event in events}


def test_gpu_constant_preexisting_xid_is_historical():
    snap = snapshot({"0": [100, .3, 45, 0, 79]}, timestamp=time.time()*1000)
    metrics, status, _, _reasons = telemetry.assess_gpu([snap, snap], 60)
    assert status == "pass" and not metrics["alerts"]
    assert metrics["warnings"][0]["historical_xid"] == 79


def test_gpu_rejected_initial_xid_labels_leave_history_unknown():
    target = Target(name="test", model="model", url="http://localhost:1234")
    lines = gpu_lines('gpu="0"', [100, .3, 45, 0])
    lines.append('DCGM_FI_DEV_XID_ERROR{gpu="0",err_code="13",err_code="13"} 13')
    first = telemetry.parse("\n".join(lines), target, RunConfig(targets=[target], checks=["gpu"]))
    last = snapshot({"0": [101, .3, 45, 0, 13]}, elapsed=1)
    metrics, status, _, _reasons = telemetry.assess_gpu([first, last], 60)
    assert status == "inconclusive" and not metrics["alerts"]
    assert "device_errors" in first["invalid_families"]


@pytest.mark.parametrize("measured,slowdown", [(False, 0), (True, 0), (True, 3)])
def test_gpu_rejected_clock_labels_cannot_prove_absence_or_health(measured, slowdown):
    first = snapshot({"0": [100, .3, 45, (0, "hw_slowdown"), 0], "1": [100, .3, 45, 0, 0]})
    lines = gpu_lines('gpu="0"', [101, .3, 45, (slowdown, "hw_slowdown"), 0])
    if measured:
        lines += gpu_lines('gpu="1"', [101, .3, 45, None, 0])
    lines.append('DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="1",window_size_in_ms="300000",'
                 'clock_event="gpu_idle",clock_event="gpu_idle"} 2')
    target = Target(name="test", model="model", url="http://localhost:1234")
    last = telemetry.parse("\n".join(lines), target, RunConfig(targets=[target], checks=["gpu"]))
    last.update(elapsed_seconds=1, collected_at=telemetry.stamp())
    metrics, status, _, reasons = telemetry.assess_gpu([first, last], 60)
    assert status == ("fail" if slowdown else "inconclusive")
    assert reasons == ([Reason(code="gpu_device_errors", params={"alerts": ["throttling"]})]
                       if slowdown else [Reason(code="gpu_telemetry_malformed")])
    assert metrics["devices"][1]["disappeared_at_snapshot"] is None
    expected = [("0", "hw_slowdown", 3)] if slowdown else []
    assert [(a["gpu"], a["clock_event"], a["value"]) for a in metrics["alerts"]] == expected


def test_gpu_rejected_only_final_scrape_cannot_confirm_disappearance():
    first = snapshot({"0": [100, .3, 45, 0, 0], "1": [100, .3, 45, 0, 0]})
    middle = snapshot({"0": [101, .3, 45, 0, 0]}, elapsed=1)
    last = snapshot({"1": ["NaN"]}, elapsed=2)
    metrics, status, _, _reasons = telemetry.assess_gpu([first, middle, last], 60)
    assert status == "inconclusive" and not metrics["alerts"]
    assert metrics["completed"] == 2 and metrics["devices"][1]["disappeared_at_snapshot"] is None


def test_gpu_xid_after_driver_reset_is_a_new_event():
    snaps = [snapshot({'0': [100, .3, 45, 0, xid]}, timestamp=time.time()*1000)
             for xid in (79, 0, 79)]
    assert telemetry.assess_gpu(snaps, 60)[1] == 'fail'


def combined_snapshot(*, elapsed=0, engines=8, devices=8, limit=128, spec=True, xid=0, order="spec_first"):
    """A combined endpoint with ordinary serving, optional SD, and DCGM samples."""
    serving = [f'{name}{{engine="{engine}"}} {value}'
               for engine in range(engines)
               for name, value in (("vllm:kv_cache_usage_perc", .5), ("vllm:num_requests_running", 1),
                                   ("vllm:num_requests_waiting", 0), ("vllm:num_preemptions_total", 0),
                                   ("vllm:prefix_cache_hits_total", elapsed),
                                   ("vllm:prefix_cache_queries_total", elapsed * 2))]
    if engines:
        serving += [f"vllm:time_to_first_token_seconds_sum {elapsed}",
                    f"vllm:time_to_first_token_seconds_count {elapsed * 2}"]
    optional = [f'{name}{{engine="{engine}"{position}}} {elapsed * value}'
                for engine in range(max(engines, 1))
                for name, position, value in [
                    ("vllm:spec_decode_num_drafts_total", "", 1),
                    ("vllm:spec_decode_num_draft_tokens_total", "", 3),
                    ("vllm:spec_decode_num_accepted_tokens_total", "", 2),
                    *(('vllm:spec_decode_num_accepted_tokens_per_pos_total', f',position="{pos}"', int(pos < 2))
                      for pos in range(3))]] if spec else []
    gpu = [line for device in range(devices) for line in gpu_lines(
        f'gpu="{device}"', [100, .3, 45, 0, xid if device == devices - 1 else 0], timestamp=time.time() * 1000)]
    parts = {"spec_first": [optional, serving, gpu], "spec_last": [serving, gpu, optional],
             "gpu_first": [gpu, optional, serving]}[order]
    target = Target(name="test", model="model", url="http://localhost:1234", metrics_profile="vllm-v1")
    config = RunConfig(targets=[target], checks=["gpu"], metrics_max_series=limit,
                       gpu_min_observation_seconds=0)
    snap = telemetry.parse("\n".join(line for part in parts for line in part), target, config)
    return snap | {"elapsed_seconds": elapsed, "collected_at": telemetry.stamp()}, config


def gpu_check(snapshots, config):
    """Exercise the runner's actual GPU acceptance check without making requests."""
    import asyncio

    from giraffe import runner

    run = runner._Run(config, None, asyncio.Event())
    target = config.targets[0]
    assert target.deployment.hardware.get("gpu_count") is None
    run.observations[target.name]["metrics"] = [runner._gpu_snapshot(s) for s in snapshots]
    return next(result for result in runner._checks(run, target) if result.id == "gpu")


@pytest.mark.parametrize("order", ["spec_first", "spec_last", "gpu_first"])
def test_optional_spec_series_never_displace_failing_gpu_at_default_cap(order):
    for spec in (False, True):
        first, config = combined_snapshot(spec=spec, order=order)
        last, _ = combined_snapshot(elapsed=1, spec=spec, xid=79, order=order)
        result = gpu_check([first, last], config)
        assert result.metrics["observed_gpu_count"] == 8
        assert result.status == "fail"
        assert result.reasons == [Reason(code="gpu_device_errors", params={"alerts": ["device_errors"]})]
        assert any(a["gpu"] == "7" and a["value"] == 79 for a in result.metrics["alerts"])
        assert len(first["samples"]) <= 128


def test_optional_spec_series_preserve_complete_gpu_at_small_cap():
    for spec in (False, True):
        snap, config = combined_snapshot(engines=0, devices=1, limit=10, spec=spec)
        assert gpu_check([snap], config).status == "pass"
        assert len(snap["samples"]) <= 10


def test_actual_gpu_truncation_cannot_pass_without_declared_gpu_count():
    # Clock-event rows have their own bound; four samples hold only device 0's measurements.
    snap, config = combined_snapshot(engines=0, devices=2, limit=4, spec=False)
    result = gpu_check([snap], config)
    assert result.metrics["observed_gpu_count"] == 1
    assert result.status == "inconclusive"


@pytest.mark.parametrize("metadata", [None, [], "memory", [None], [""], ["bogus"], [["memory"]]])
def test_legacy_or_invalid_truncation_metadata_cannot_support_gpu_pass(metadata):
    snap = snapshot(timestamp=time.time() * 1000)
    snap["series_limit_reached"] = True
    if metadata is None:
        snap.pop("truncated_families", None)
    else:
        snap["truncated_families"] = metadata
    assert telemetry.assess_gpu([snap], 60)[1] == "inconclusive"


def test_observed_gpu_failure_still_fails_when_other_gpu_samples_are_lost():
    first, config = combined_snapshot(engines=0, devices=2, limit=4, spec=False)
    last = {**first, "samples": [dict(sample) for sample in first["samples"]]}
    last["samples"][-1]["value"] = 79
    assert gpu_check([first, last], config).status == "fail"


def test_zero_retained_gpu_samples_record_truncated_coverage():
    snap, config = combined_snapshot(engines=1, devices=1, limit=1)
    result = gpu_check([snap], config)
    assert result.status == "inconclusive"
    assert "truncated" in result.summary
    assert result.metrics["observed_gpu_count"] == 0


@pytest.mark.parametrize("loss", ["label_count", "label_value"])
def test_truncated_gpu_labels_cannot_support_gpu_pass(loss):
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"])
    labels = ('gpu="0",' + ','.join(f'extra{i}="x"' for i in range(16)) if loss == "label_count"
              else 'gpu="' + '0' * 257 + '"')
    body = '\n'.join(gpu_lines(labels, [100, .3, 45, 0, 0], timestamp=time.time() * 1000))
    snap = telemetry.parse(body, target, config)
    assert set(snap["truncated_families"]) == telemetry.GPU_FAMILIES
    assert gpu_check([snap], config).status == "inconclusive"


def test_optional_only_loss_does_not_hide_new_xid_label_series_or_disappearance():
    first, config = combined_snapshot(engines=0, devices=2, limit=12)
    last, _ = combined_snapshot(engines=0, devices=2, limit=12, xid=79, elapsed=1)
    for sample in first["samples"]:
        if sample["family"] == "device_errors":
            sample["labels"]["err_code"] = "0"
    for sample in last["samples"]:
        if sample["family"] == "device_errors":
            sample["labels"]["err_code"] = str(int(sample["value"]))
    assert gpu_check([first, last], config).status == "fail"
    disappeared, _ = combined_snapshot(engines=0, devices=1, limit=10, elapsed=1)
    assert gpu_check([first, disappeared], config).status == "fail"


# Placeholder listings (review round 3): a listing names a device without measuring it.
REQUIRED = ["DCGM_FI_DEV_FB_USED_BYTES", "DCGM_FI_DEV_GPU_UTIL_RATIO", "DCGM_FI_DEV_GPU_TEMP_CELSIUS",
            "DCGM_FI_DEV_XID_ERROR"]


def device_lines(gpu, state, xid=0):
    """One device's rows in one scrape. Fresh and stale rows carry source timestamps."""
    labels = f'gpu="{gpu}",UUID="GPU-{gpu}",hostname="h"'
    now = time.time() * 1000
    if state == "absent":
        return []
    if state == "placeholder":
        return [f'DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels},window_size_in_ms="{WINDOW_MS}"}} 0']
    if state == "labeled":
        # A GPU off the bus: regular rows stop, the windowed rolling counts go on for up to W.
        return [f'DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels},window_size_in_ms="{WINDOW_MS}",clock_event="{event}"}} '
                f'{count} {int(now)}' for event, count in (("gpu_idle", 280), ("power_cap", 40))]
    if state == "blank":
        return [f"{name}{{{labels}}} {BLANK} {int(now)}" for name in REQUIRED] + [
            f'DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels},window_size_in_ms="{WINDOW_MS}",clock_event="gpu_idle"}} '
            f'{BLANK} {int(now)}']
    stamp = int(now - 600000) if state == "stale" else int(now)
    return [f"{name}{{{labels}}} {value} {stamp}" for name, value in zip(REQUIRED, [100, .3, 45, xid])]


def listing_run(scrapes, *, max_age=60):
    """scrapes: per scrape, a {gpu: state} map. An unmapped DCGM row keeps every body a usable exposition."""
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"])
    snaps = []
    for i, states_ in enumerate(scrapes):
        body = "\n".join(['DCGM_FI_DEV_SM_CLOCK{gpu="9"} 1410'] + [
            line for gpu, state in states_.items()
            for line in (device_lines(gpu, state) if isinstance(state, str) else device_lines(gpu, *state))])
        snaps.append({"elapsed_seconds": i * 15, "collected_at": telemetry.stamp(), **telemetry.parse(body, target, config)})
    return telemetry.assess_gpu(snaps, max_age)


POSITIONS = {"first": 0, "middle": 1, "last": 2}
STATES = ["fresh", "stale", "blank", "placeholder", "labeled", "absent"]


def matrix_scrapes(devices, state, position):
    """Device 0 has `state` at `position` and is measured-fresh elsewhere; device 1 is always fresh."""
    return [{"0": state if i == POSITIONS[position] else "fresh", **({"1": "fresh"} if devices == 2 else {})}
            for i in range(3)]


def expected_verdict(devices, state, position):
    if state == "fresh" or position == "middle":
        return "pass"
    if state == "absent":
        # A scrape with no GPU row at all is not a GPU scrape; with another GPU it is.
        return "pass" if devices == 1 else "fail" if position == "last" else "inconclusive"
    if state in {"placeholder", "labeled"} and position == "first" and devices == 1:
        return "pass"  # A clock-count-only warm-up scrape does not move the first bound.
    return "inconclusive"


@pytest.mark.parametrize("devices", [1, 2])
@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("position", list(POSITIONS))
def test_gpu_device_state_matrix(devices, state, position):
    metrics, status, summary, _reasons = listing_run(matrix_scrapes(devices, state, position))
    assert status == expected_verdict(devices, state, position), summary
    disappeared = [row["gpu"] for row in metrics["devices"] if row["disappeared_at_snapshot"] is not None]
    assert disappeared == (["0"] if (devices, state, position) == (2, "absent", "last") else [])
    assert sorted(row["gpu"] for row in metrics["devices"]) == ["0", "1"][:devices]
    transient = [w for w in metrics["warnings"] if "transiently absent" in w.get("reason", "")]
    assert bool(transient) == ((devices, state, position) == (2, "absent", "middle"))
    assert metrics["gpu_samples_seen"] is True
    if status == "inconclusive" and state != "absent":
        assert summary.startswith("GPU device samples are stale or missing in the first or last successful scrape")


def comparable(result):
    metrics, status, summary, reasons = result
    # completed counts sample scrapes only, so it intentionally differs.
    return status, summary, reasons, metrics["devices"], metrics["alerts"], metrics["warnings"]


@pytest.mark.parametrize("devices", [1, 2])
@pytest.mark.parametrize("position", list(POSITIONS))
def test_gpu_placeholder_and_blank_sentinel_parity(devices, position):
    placeholder = listing_run(matrix_scrapes(devices, "placeholder", position))
    blank = listing_run(matrix_scrapes(devices, "blank", position))
    if (devices, position) == (1, "first"):
        # Intended difference: only samples set the first bound, so a placeholder-only warm-up is skipped.
        assert (placeholder[1], blank[1]) == ("pass", "inconclusive")
        assert placeholder[3] == [] and blank[3] == [Reason(code="gpu_samples_stale")]
        return
    assert comparable(placeholder) == comparable(blank)
    assert placeholder[0]["clock_events_published"] == blank[0]["clock_events_published"]


@pytest.mark.parametrize("devices", [1, 2])
@pytest.mark.parametrize("position", list(POSITIONS))
def test_gpu_labeled_rolling_counts_read_like_the_placeholder(devices, position):
    # Review V4-1: labeled counts outlive the GPU by up to W, so they never make a device fresh.
    labeled = listing_run(matrix_scrapes(devices, "labeled", position))
    placeholder = listing_run(matrix_scrapes(devices, "placeholder", position))
    assert comparable(labeled) == comparable(placeholder)
    assert labeled[0]["completed"] == placeholder[0]["completed"]


@pytest.mark.parametrize("order", [("0", "1"), ("1", "0")])
@pytest.mark.parametrize("final,verdict", [({"0": "labeled"}, "fail"),
                                           ({"0": "labeled", "1": "labeled"}, "inconclusive"),
                                           ({"0": "labeled", "1": "fresh"}, "inconclusive")])
def test_gpu_lost_gpu_keeping_labeled_counts_is_not_fresh(order, final, verdict):
    scrapes = [{gpu: "fresh" for gpu in order}] * 2 + [{gpu: final[gpu] for gpu in order if gpu in final}]
    metrics, status, summary, _reasons = listing_run(scrapes)
    assert status == verdict, summary
    rows = {row["gpu"]: row for row in metrics["devices"]}
    assert not rows["0"]["fresh_in_first_and_last_snapshot"] and rows["0"]["disappeared_at_snapshot"] is None
    # Device 1 missing entirely from the final scrape disappeared; GPU 0 is listed, so it never does.
    assert (rows["1"]["disappeared_at_snapshot"] is not None) == ("1" not in final)


def test_gpu_lost_gpu_with_power_cap_counts_over_four_scrapes_is_not_pass():
    scrapes = [{"0": "fresh", "1": "fresh"}] * 3 + [{"0": "labeled", "1": "fresh"}]
    metrics, status, summary, _reasons = listing_run(scrapes)
    assert status == "inconclusive" and summary.startswith("GPU device samples are stale or missing"), summary
    assert metrics["completed"] == 4 and metrics["clock_events_published"] == "partial"


def test_gpu_completed_counts_sample_scrapes_only():
    metrics, status, _, _reasons = listing_run([{"0": "placeholder"}, {"0": "labeled"}, {"0": "fresh"}, {"0": "fresh"}])
    assert status == "pass" and metrics["completed"] == 2 and metrics["attempted"] == 4


@pytest.mark.parametrize("devices", [1, 2])
def test_gpu_listed_only_in_every_scrape(devices):
    metrics, status, summary, _reasons = listing_run([{"0": "placeholder", **({"1": "fresh"} if devices == 2 else {})}] * 3)
    assert status == "inconclusive" and not metrics["alerts"]
    assert [row["gpu"] for row in metrics["devices"]][:1] == ["0"]
    assert metrics["devices"][0]["freshness"] == "unknown"
    assert all(row["disappeared_at_snapshot"] is None for row in metrics["devices"])
    if devices == 1:
        assert metrics["gpu_samples_seen"] is False
        assert summary.startswith("dcgm-exporter lists 1 GPU device(s) via DCGM_EXP_CLOCK_EVENTS_COUNT but publishes "
                                  "no GPU measurements (DCGM_FI_DEV_FB_USED_BYTES")
        assert "4.9.0" not in summary and metrics["observed_gpu_count"] == 0
    else:
        assert summary.startswith("GPU device samples are stale or missing")


def test_gpu_all_devices_listed_only_name_the_listing():
    metrics, status, summary, reasons = listing_run([{"0": "placeholder", "1": "placeholder"}] * 3)
    assert status == "inconclusive" and len(metrics["devices"]) == 2
    assert reasons == [Reason(code="gpu_clock_rows_only", params={"device_count": 2})]
    assert summary.startswith("dcgm-exporter lists 2 GPU device(s) via DCGM_EXP_CLOCK_EVENTS_COUNT")
    assert metrics["unavailable_families"] == ["device_errors", "memory", "temperature", "utilization"]


@pytest.mark.parametrize("state", ["blank", "stale"])
def test_gpu_blank_or_stale_rows_in_every_scrape_stay_stale_or_missing(state):
    metrics, status, summary, reasons = listing_run([{"0": state}] * 3)
    assert status == "inconclusive" and metrics["gpu_samples_seen"] is True
    assert reasons == [Reason(code="gpu_samples_stale")]
    assert summary.startswith("GPU device samples are stale or missing")


@pytest.mark.parametrize("devices", [1, 2])
def test_gpu_listed_only_first_scrape_then_historic_xid_is_not_new(devices):
    other = {"1": "fresh"} if devices == 2 else {}
    metrics, status, summary, _reasons = listing_run([{"0": "placeholder", **other}, {"0": ("fresh", 13), **other},
                                            {"0": ("fresh", 13), **other}])
    assert not metrics["alerts"], summary
    assert [w["historical_xid"] for w in metrics["warnings"] if "historical_xid" in w] == [13]
    # One GPU: the warm-up scrape is skipped. Two GPUs: device 0 is not fresh in the first bound.
    assert status == ("pass" if devices == 1 else "inconclusive")


def test_gpu_two_gpu_final_placeholder_and_absent_other_fails_for_the_absent_one():
    metrics, status, summary, reasons = listing_run([{"0": "fresh", "1": "fresh"}] * 2 + [{"0": "placeholder"}])
    assert status == "fail" and summary.startswith("GPU device disappeared")
    assert reasons == [Reason(code="gpu_device_disappeared")]
    rows = {row["gpu"]: row for row in metrics["devices"]}
    assert rows["0"]["disappeared_at_snapshot"] is None and rows["1"]["disappeared_at_snapshot"] == 2


def test_gpu_placeholder_and_blank_sentinel_in_one_scrape():
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"])
    bodies = ["\n".join(device_lines("0", "fresh")), "\n".join(device_lines("0", "blank") + device_lines("0", "placeholder"))]
    snaps = [{"elapsed_seconds": i, "collected_at": telemetry.stamp(), **telemetry.parse(body, target, config)}
             for i, body in enumerate(bodies)]
    metrics, status, summary, reasons = telemetry.assess_gpu(snaps, 60)
    assert status == "inconclusive" and summary.startswith("GPU device samples are stale or missing")
    assert reasons == [Reason(code="gpu_samples_stale")]
    assert len(metrics["devices"]) == 1 and metrics["devices"][0]["disappeared_at_snapshot"] is None


def test_gpu_stale_first_scrape_with_xid_keeps_unknown_history():
    metrics, status, summary, reasons = listing_run([{"0": ("stale", 13)}, {"0": ("fresh", 13)}, {"0": ("fresh", 13)}])
    assert status == "inconclusive" and summary.startswith("Initial XID history is unknown")
    assert reasons == [Reason(code="gpu_xid_history_unknown")]


@pytest.mark.parametrize("devices,published,text", [
    ({"0": None, "1": None}, False, "slowdown is not monitored on any device: DCGM_EXP_CLOCK_EVENTS_COUNT is not in "
                                    "dcgm-exporter's default counters;"),
    ({"0": 0, "1": 0}, True, "no new XID, configured temperature violation or repeated in-run adverse clock events "
                             "were observed; rolling DCGM clock-event counts cannot prove none occurred;"),
    ({"0": (0, None), "1": (0, None)}, True, "rolling DCGM clock-event counts cannot prove none occurred;"),
    ({"0": 0, "1": None}, "partial", "where DCGM_EXP_CLOCK_EVENTS_COUNT is published; slowdown is not monitored "
                                     "on GPU 1;"),
    ({"0": (0, None), "1": None}, "partial", "slowdown is not monitored on GPU 1;")])
def test_gpu_pass_text_states_clock_event_publication(devices, published, text):
    now = time.time() * 1000
    snaps = [snapshot({gpu: [100, .3, 45, clock, 0] for gpu, clock in devices.items()}, timestamp=now, elapsed=i)
             for i in range(2)]
    metrics, status, summary, _reasons = telemetry.assess_gpu(snaps, 600)
    assert status == "pass" and metrics["clock_events_published"] == published, summary
    assert text in summary and "clock_events_covered" not in metrics
    assert ("default counters" in summary) == (published is False)
    assert ("throttling" in metrics["unavailable_families"]) == (published is not True)


@pytest.mark.parametrize("clock,value,reason", [
    ([(3, "hw_slowdown"), (9, "gpu_idle")], 3, None),
    ([(9, "gpu_idle")], None, "publishes DCGM_EXP_CLOCK_EVENTS_COUNT but reported no adverse clock events"),
    ((0, None), None, "publishes DCGM_EXP_CLOCK_EVENTS_COUNT but reported no adverse clock events"),
    (None, None, "The exporter returned no DCGM_EXP_CLOCK_EVENTS_COUNT rows.")])
def test_gpu_server_throttling_metric_reads_adverse_rolling_counts(clock, value, reason):
    now = time.time() * 1000
    snaps = [snapshot({"0": [100, .3, 45, clock, 0]}, timestamp=now, elapsed=i) for i in range(2)]
    throttling = telemetry.derive_server_metrics({"snapshots": snaps})["throttling"]
    assert throttling["value"] == value
    assert "rolling count" in throttling["source"] and "gauge sample" not in throttling["source"]
    if reason is None:
        assert throttling["reason"] is None and throttling["state"] == "measured"
    else:
        assert reason in throttling["reason"]
        assert (throttling["action"] is None) == (clock is not None)


def test_gpu_blank_rows_preserve_raw_values_and_mark_them_invalid():
    snap = snapshot({
        "0": [BLANK, .3, 45, (BLANK, "hw_thermal"), 0],
        "1": [0, .3, 45, (0, "hw_thermal"), 0],
    })
    memory_rows = [row for row in snap["samples"] if row["family"] == "memory"]
    for rows in (memory_rows, snap["gpu_clock_counts"]):
        by_device = {row["labels"]["gpu"]: row for row in rows}
        assert by_device["0"]["value"] == float(BLANK)
        assert by_device["0"]["invalid_value"] is True
        assert by_device["1"]["value"] == 0
        assert "invalid_value" not in by_device["1"]

    metrics = telemetry.derive_server_metrics({"snapshots": [snap]})
    for family in ("memory", "throttling"):
        assert metrics[family]["value"] == 0
        assert metrics[family]["sample_count"] == 1


@pytest.mark.parametrize("valid_reading", [True, False])
def test_gpu_blank_sentinels_do_not_contribute_to_serving_gauges(valid_reading):
    target = Target(name="test", model="model", url="http://localhost:1234", metrics_profile="vllm-v1")
    config = RunConfig(targets=[target], checks=["gpu"])
    measurements = {"memory": 100, "utilization": .3, "temperature": 45, "device_errors": 0}
    readings = [list(measurements.values()), [BLANK] * 4] if valid_reading else [[BLANK] * 4] * 2
    snapshots = []
    for i, values in enumerate(readings, start=1):
        lines = gpu_lines('gpu="0"', [*values[:3], None, values[-1]])
        body = "\n".join([*lines, f"vllm:num_requests_running {i}"])
        snapshots.append(telemetry.parse(body, target, config) |
                         {"phase": "during", "elapsed_seconds": i, "collected_at": telemetry.stamp()})
    assert {sample["family"] for sample in snapshots[-1]["samples"]} == set(measurements) | {"running"}

    summary = telemetry.summarize({"snapshots": snapshots}, .9)
    series_by_family = {row["family"]: row for row in summary["series"]}
    for family, valid in measurements.items():
        metric = summary["derived"][family]
        assert metric["value"] == (valid if valid_reading else None)
        assert metric["sample_count"] == int(valid_reading)
        if valid_reading:
            series = series_by_family[family]
            assert series["samples"] == 1
            assert (series["min"], series["max"], series["peak"]) == (valid, valid, valid)
        else:
            assert family not in series_by_family
    assert summary["derived"]["running"]["value"] == 2
    assert series_by_family["running"]["samples"] == 2


def test_gpu_server_throttling_metric_distinguishes_stale_adverse_counts_from_absence():
    snap = snapshot({"0": [100, .3, 45, (3, "hw_slowdown"), 0]}, timestamp=1700000000000)
    metric = telemetry.derive_server_metrics({"snapshots": [snap]})["throttling"]
    assert metric["value"] is None and "no usable adverse" in metric["reason"]
    assert "reported no adverse" not in metric["reason"]


def clock_matrix_run(kind, window):
    """Three untimestamped scrapes at 0, W/2 and W; `kind` sets DCGM_EXP_CLOCK_EVENTS_COUNT per scrape."""
    slow = lambda value: (value, "hw_slowdown")  # noqa: E731
    clocks = {"none": [None] * 3, "placeholder": [(0, None)] * 3, "constant": [3] * 3,
              "rising": [slow(0), slow(1), slow(3)], "late": [slow(2)] * 3,
              "measured_placeholder_then_labeled": [(0, None), slow(3), slow(3)]}
    snaps = [snapshot({"0": [100 + i, .3, 45, clock, 0]}, elapsed=i * window / 2000, window=window)
             for i, clock in enumerate(clocks.get(kind, [None] * 3))]
    if kind in {"labeled_only_middle", "labeled_only_first"}:
        target = Target(name="test", model="model", url="http://localhost:1234")
        config = RunConfig(targets=[target], checks=["gpu"])
        values = [0, 3, 3] if kind == "labeled_only_middle" else [3, 3, 3]
        lone = 1 if kind == "labeled_only_middle" else 0
        snaps = [snapshot({"0": [100 + i, .3, 45, slow(value), 0]}, elapsed=i * window / 2000, window=window)
                 for i, value in enumerate(values)]
        body = (f'DCGM_EXP_CLOCK_EVENTS_COUNT{{gpu="0",window_size_in_ms="{window}",clock_event="hw_slowdown"}} '
                f'{values[lone]}')
        snaps[lone] = {"elapsed_seconds": lone * window / 2000, "collected_at": telemetry.stamp(),
                       **telemetry.parse(body, target, config)}
    if kind == "placeholder_only_then_labeled":
        target = Target(name="test", model="model", url="http://localhost:1234")
        config = RunConfig(targets=[target], checks=["gpu"])
        body = f'DCGM_EXP_CLOCK_EVENTS_COUNT{{gpu="0",window_size_in_ms="{window}"}} 0'
        snaps = [{"elapsed_seconds": 0, "collected_at": telemetry.stamp(), **telemetry.parse(body, target, config)}] + [
            snapshot({"0": [100 + i, .3, 45, slow(3), 0]}, elapsed=i * window / 2000, window=window)
            for i in (1, 2)]
    return telemetry.assess_gpu(snaps, 600)


@pytest.mark.parametrize("window", [30000, 300000])
@pytest.mark.parametrize("kind,verdict,published", [
    ("none", "pass", False), ("placeholder", "pass", True), ("constant", "pass", True),
    ("rising", "fail", True), ("late", "fail", True),
    # The device is measured from the first scrape, so the count read one window later is in-run.
    ("measured_placeholder_then_labeled", "fail", True),
    # The device is first measured at W/2, so the count read at W may predate the observation.
    ("placeholder_only_then_labeled", "inconclusive", True),
    # A clock-only scrape inside the measured span can establish the 0 -> 3 rise.
    ("labeled_only_middle", "fail", True),
    # A clock-count-only first scrape does not start attribution: it starts at W/2.
    ("labeled_only_first", "inconclusive", True)])
def test_gpu_clock_event_matrix(kind, verdict, published, window):
    metrics, status, summary, _reasons = clock_matrix_run(kind, window)
    assert status == verdict, summary
    assert metrics["clock_events_published"] is published and "clock_events_covered" not in metrics
    if verdict == "inconclusive":
        assert summary.startswith("Adverse clock events predate observation") and not metrics["alerts"]
    if verdict == "fail":
        assert [a["clock_event"] for a in metrics["alerts"]] == ["hw_slowdown"]
