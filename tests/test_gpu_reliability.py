"""GPU verdicts require fresh per-device evidence, and inspect adverse values."""

import re
import time
from pathlib import Path

import pytest

from giraffe import telemetry
from giraffe.models import RunConfig, Target


NAMES = ["DCGM_FI_DEV_FB_USED_BYTES", "DCGM_FI_DEV_GPU_UTIL_RATIO", "DCGM_FI_DEV_GPU_TEMP_CELSIUS",
         "DCGM_EXP_CLOCK_EVENTS_COUNT", "DCGM_FI_DEV_XID_ERROR"]
WINDOW_MS = 300000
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
    devices = {"0": [100, 30, 45, 0, 0]} if devices is None else devices
    body = "\n".join(line for gpu, values in devices.items()
                     for line in gpu_lines(f'gpu="{gpu}"', values, timestamp=timestamp, window=window))
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"])
    return {"elapsed_seconds": elapsed, "collected_at": telemetry.stamp(),
            **telemetry.parse(body, target, config)}


def clock_run(*events, gap=1, window=WINDOW_MS):
    """One fresh device whose DCGM_EXP_CLOCK_EVENTS_COUNT form changes per scrape."""
    now = time.time() * 1000
    return telemetry.assess_gpu([snapshot({"0": [100, 30, 45, value, 0]}, timestamp=now, elapsed=i * gap,
                                          window=window) for i, value in enumerate(events)], 600)


def test_gpu_frozen_untimestamped_values_have_unknown_freshness():
    metrics, status, summary = telemetry.assess_gpu([snapshot(), snapshot(elapsed=1)], 60)
    assert status == "inconclusive"
    assert metrics["devices"][0]["freshness"] == "unknown"
    assert len(metrics["devices"][0]["unknown_freshness_families"]) == 5
    assert "not device health certification" in summary


def test_gpu_fresh_timestamps_establish_freshness_without_value_changes():
    metrics, status, summary = telemetry.assess_gpu([snapshot(timestamp=time.time() * 1000)], 60)
    assert status == "pass"
    assert metrics["devices"][0]["freshness"] == "source timestamps"
    assert "not device health certification" in summary


def test_gpu_value_changes_across_scrapes_establish_device_freshness():
    metrics, status, _ = telemetry.assess_gpu(
        [snapshot(), snapshot({"0": [101, 30, 45, 0, 0]}, elapsed=1)], 60)
    assert status == "pass"
    assert metrics["devices"][0]["freshness"] == "values changed across scrapes"


def test_gpu_new_label_series_is_not_a_value_change():
    first = snapshot()
    second = snapshot({"0": [101, 30, 45, 0, 0]}, elapsed=1)
    for sample in second["samples"]:
        sample["labels"]["pod"] = "replacement"
    assert telemetry.assess_gpu([first, second], 60)[1] == "inconclusive"


def test_gpu_each_device_requires_all_required_families():
    snap = snapshot({"0": [100, 30, 45, 0, 0], "1": [100]}, timestamp=time.time() * 1000)
    metrics, status, _ = telemetry.assess_gpu([snap], 60)
    assert status == "inconclusive"
    assert not metrics["devices"][0]["missing_families"]
    assert metrics["devices"][1]["missing_families"] == ["device_errors", "temperature", "utilization"]
    assert metrics["unavailable_families"] == ["device_errors", "temperature", "throttling", "utilization"]


def test_gpu_one_changing_device_cannot_establish_another_devices_freshness():
    first = snapshot({"0": [100, 30, 45, 0, 0], "1": [100, 30, 45, 0, 0]})
    second = snapshot({"0": [101, 30, 45, 0, 0], "1": [100, 30, 45, 0, 0]}, elapsed=1)
    metrics, status, _ = telemetry.assess_gpu([first, second], 60)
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
    metrics, status, summary = telemetry.assess_gpu(snaps, 60)
    assert status == "pass", summary
    assert metrics["unavailable_families"] == ["throttling"]
    assert metrics["clock_events_covered"] is False and "slowdown is unknown" in summary
    assert len(metrics["devices"]) == 2
    for row in metrics["devices"]:
        assert not row["missing_families"] and not row["unknown_freshness_families"]
        assert row["hostname"] == "gpu-node-01" and row["identity_verified"]
    units = {s["family"]: s["unit"] for s in snaps[0]["samples"]}
    assert units["memory"] == "bytes" and units["utilization"] == "ratio"


def test_gpu_unlabeled_clock_event_placeholder_is_not_a_sample():
    # dcgm-exporter 4.10 emits it whenever its clock-event counts are empty, measured or not.
    placeholder = 'DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",UUID="GPU-0",window_size_in_ms="30000"} 0'
    labeled = 'DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",UUID="GPU-0",clock_event="gpu_idle"} 2'
    target = Target(name="test", model="model", url="http://localhost:1234")
    config = RunConfig(targets=[target], checks=["gpu"], metrics_max_series=1)
    snap = telemetry.parse(placeholder + "\n" + labeled, target, config)
    assert [s["labels"].get("clock_event") for s in snap["samples"]] == ["gpu_idle"]
    assert not snap["series_limit_reached"]
    alone = telemetry.parse(placeholder, target, config)
    assert not alone["samples"] and alone["status"] == "absent_families"


def test_gpu_pre_4_9_exporter_names_give_no_samples_and_name_the_minimum():
    body = "\n".join(f'{name}{{gpu="0",UUID="GPU-0",hostname="h"}} {value}' for name, value in (
        ("DCGM_FI_DEV_FB_USED", 100), ("DCGM_FI_DEV_GPU_UTIL", 30), ("DCGM_FI_DEV_GPU_TEMP", 45),
        ("DCGM_FI_DEV_CLOCK_THROTTLE_REASONS", 0), ("DCGM_FI_DEV_XID_ERRORS", 0)))
    target = Target(name="test", model="model", url="http://localhost:1234")
    snap = telemetry.parse(body, target, RunConfig(targets=[target], checks=["gpu"]))
    assert not snap["samples"]
    metrics, status, summary = telemetry.assess_gpu([snap | {"elapsed_seconds": 0}], 60)
    assert status == "inconclusive"
    assert "DCGM_FI_DEV_FB_USED_BYTES" in summary and "4.9.0 or newer" in summary


@pytest.mark.parametrize("snaps", [[], [{"status": "connection_failure", "samples": [], "elapsed_seconds": 0}]])
def test_gpu_no_successful_scrape_does_not_blame_exporter_names(snaps):
    metrics, status, summary = telemetry.assess_gpu(snaps, 60)
    assert status == "inconclusive" and summary.startswith("No GPU telemetry scrape succeeded; ")


def test_gpu_successful_scrape_without_gpu_series_names_the_minimum():
    snap = {"status": "absent_families", "samples": [], "elapsed_seconds": 0}
    assert "4.9.0 or newer" in telemetry.assess_gpu([snap], 60)[2]


def test_gpu_frozen_new_xid_fails():
    before = snapshot({"0": [80000, 0, 99, 0, 0]})
    metrics, status, summary = telemetry.assess_gpu([before, snapshot({"0": [80000, 0, 99, 0, 79]})], 60)
    assert status == "fail"
    assert metrics["alerts"][0]["value"] == 79
    assert "not device health certification" in summary


@pytest.mark.parametrize("event", sorted(telemetry.GPU_CLOCK_EVENTS))
def test_gpu_adverse_clock_events_rising_by_two_fail(event):
    metrics, status, summary = clock_run(0, (2, event))
    assert status == "fail" and "repeated adverse clock events" in summary
    alert = metrics["alerts"][0]
    assert (alert["family"], alert["clock_event"], alert["value"]) == ("throttling", event, 2)
    assert alert["reasons"] == [telemetry.GPU_CLOCK_EVENTS[event]] and alert["snapshots"] == [1]


@pytest.mark.parametrize("events,gap,window", [
    (((1, "hw_slowdown"),) * 3, 1, WINDOW_MS),
    (((1, "hw_slowdown"), (1, "hw_slowdown"), 0), 30, 60000),
    (((3, "sw_thermal"),), 1, WINDOW_MS)])
def test_gpu_clock_events_before_observation_are_inconclusive_never_fail(events, gap, window):
    metrics, status, summary = clock_run(*events, gap=gap, window=window)
    assert status == "inconclusive" and not metrics["alerts"]
    assert any(w.get("clock_history_unknown") for w in metrics["warnings"])
    assert not any(w.get("history_unknown") for w in metrics["warnings"])
    assert summary.startswith("Adverse clock events predate observation")


def test_gpu_aged_out_clock_events_then_new_ones_fail():
    metrics, status, _ = clock_run((3, "hw_slowdown"), 0, (3, "hw_slowdown"))
    assert status == "fail" and metrics["alerts"][0]["value"] == 3


def test_gpu_first_known_clock_snapshot_is_a_baseline():
    metrics, status, _ = clock_run(None, (4, "hw_thermal"))
    assert status == "inconclusive" and not metrics["alerts"]


def test_gpu_unknown_clock_snapshot_does_not_split_rises():
    metrics, status, _ = clock_run(0, None, (3, "hw_thermal"))
    assert status == "fail" and metrics["alerts"][0]["value"] == 3
    assert metrics["clock_events_covered"] is False


def test_gpu_clock_window_change_starts_a_new_baseline():
    now = time.time() * 1000
    snaps = [snapshot({"0": [100, 30, 45, 0, 0]}, timestamp=now),
             snapshot({"0": [100, 30, 45, (3, "hw_slowdown"), 0]}, timestamp=now, elapsed=1, window=60000)]
    metrics, status, _ = telemetry.assess_gpu(snaps, 600)
    assert status == "inconclusive" and not metrics["alerts"]
    assert metrics["clock_events_covered"] is False


def test_gpu_flat_clock_events_spanning_the_window_fail():
    metrics, status, _ = clock_run((3, "hw_power_brake"), (3, "hw_power_brake"), gap=60, window=60000)
    assert status == "fail" and metrics["alerts"][0]["value"] == 3


@pytest.mark.parametrize("events,gap", [
    ([(2, "hw_slowdown"), (4, "hw_slowdown"), (6, "hw_slowdown")], 1),
    ([(5, "hw_slowdown")] * 3, 150), ([(5, "hw_slowdown")] * 3, 1)])
def test_gpu_sustained_slowdown_cannot_pass(events, gap):
    assert clock_run(*events, gap=gap)[1] != "pass"


def test_gpu_clock_event_falls_are_not_subtracted():
    metrics, status, _ = clock_run(0, (3, "hw_slowdown"), (1, "hw_slowdown"), (2, "hw_slowdown"))
    assert status == "fail" and metrics["alerts"][0]["value"] == 4
    assert metrics["alerts"][0]["snapshots"] == [1, 3]


def test_gpu_clock_event_label_changes_keep_one_timeline():
    now = time.time() * 1000
    snaps = [snapshot({"0": [100, 30, 45, (2, "hw_thermal"), 0]}, timestamp=now, elapsed=i) for i in range(2)]
    for snap, pod in zip(snaps, ("a", "b")):
        for sample in snap["samples"]:
            sample["labels"]["pod"] = pod
    metrics, status, _ = telemetry.assess_gpu(snaps, 600)
    assert status == "inconclusive" and not metrics["alerts"]


@pytest.mark.parametrize("window", [None, "abc", "0"])
def test_gpu_missing_or_unparseable_clock_window_is_unknown(window):
    metrics, status, summary = clock_run((3, "hw_slowdown"), (5, "hw_slowdown"), window=window)
    assert status == "pass" and not metrics["alerts"] and not metrics["warnings"]
    assert metrics["clock_events_covered"] is False and "slowdown is unknown" in summary


def test_gpu_duplicate_adverse_clock_series_is_unknown():
    duplicate = [(2, "hw_slowdown"), (2, "hw_slowdown")]
    metrics, status, _ = clock_run(duplicate, duplicate)
    assert status == "pass" and metrics["clock_events_covered"] is False


def test_gpu_single_in_run_adverse_clock_sample_warns():
    metrics, status, _ = clock_run(0, (1, "sw_thermal"))
    assert status == "pass" and not metrics["alerts"]
    assert [w["clock_event"] for w in metrics["warnings"]] == ["sw_thermal"]
    assert metrics["clock_events_covered"] is True


@pytest.mark.parametrize("event", ["gpu_idle", "clocks_setting", "power_cap", "sync_boost", "display_clocks", "new"])
def test_gpu_benign_clock_events_are_informational_and_deduplicated(event):
    metrics, status, _ = clock_run((4, event), [(6, event), (0, "hw_slowdown")], (5, event))
    assert status == "pass" and not metrics["alerts"]
    assert metrics["informational_clock_events"] == [
        {"gpu": "0", "hostname": "", "clock_event": event, "max_value": 6, "snapshots": [0, 1, 2]}]


def test_gpu_clock_events_on_one_of_two_devices_are_not_covered():
    now = time.time() * 1000
    snaps = [snapshot({"0": [100, 30, 45, 0, 0], "1": [100, 30, 45, None, 0]}, timestamp=now, elapsed=i)
             for i in range(2)]
    metrics, status, summary = telemetry.assess_gpu(snaps, 600)
    assert status == "pass" and metrics["clock_events_covered"] is False
    assert metrics["unavailable_families"] == ["throttling"] and "slowdown is unknown" in summary


def test_gpu_clock_scrape_gap_longer_than_window_is_not_covered():
    metrics, status, _ = clock_run(0, 0, gap=61, window=60000)
    assert status == "pass" and metrics["clock_events_covered"] is False


def test_gpu_zero_clock_series_within_window_is_covered():
    metrics, status, summary = clock_run(0, 0, gap=60, window=60000)
    assert status == "pass" and metrics["clock_events_covered"] is True
    assert "the exporter reported no new XID, repeated adverse clock events" in summary


def test_gpu_clock_late_window_starts_at_first_fresh_scrape():
    now = time.time() * 1000
    stale = snapshot({"0": [100, 30, 45, 0, 0]}, timestamp=now - 600000)
    fresh = [snapshot({"0": [100, 30, 45, (3, "hw_slowdown"), 0]}, timestamp=now, elapsed=t, window=60000)
             for t in (30, 60)]
    metrics, status, _ = telemetry.assess_gpu([stale, *fresh], 60)
    assert status == "inconclusive" and not metrics["alerts"]


def test_gpu_truncated_clock_snapshot_is_unknown():
    snaps = [snapshot({"0": [100, 30, 45, value, 0]}, timestamp=time.time() * 1000, elapsed=i)
             for i, value in enumerate([0, (3, "hw_slowdown")])]
    snaps[1]["truncated_families"] = ["memory"]
    metrics, status, _ = telemetry.assess_gpu(snaps, 600)
    assert not metrics["alerts"] and status == "inconclusive"


def test_gpu_clock_coverage_spans_only_the_devices_scrapes():
    now = time.time() * 1000
    snaps = [snapshot({"0": [100, 30, 45, 0, 0]}, timestamp=now),
             snapshot({"0": [100, 30, 45, 0, 0], "1": [100, 30, 45, 0, 0]}, timestamp=now, elapsed=1)]
    metrics, status, _ = telemetry.assess_gpu(snaps, 600)
    assert metrics["clock_events_covered"] is True


def test_gpu_stale_timestamps_cannot_be_revived_by_value_changes():
    timestamp = (time.time() - 300) * 1000
    metrics, status, _ = telemetry.assess_gpu(
        [snapshot(timestamp=timestamp),
         snapshot({"0": [101, 30, 45, 0, 0]}, timestamp=timestamp, elapsed=1)], 60)
    assert status == "inconclusive"
    assert len(metrics["unavailable_families"]) == 5


def test_gpu_explicit_freshness_limit_is_applied_at_assessment():
    snap = snapshot(timestamp=(time.time() - 30) * 1000)
    assert telemetry.assess_gpu([snap], 60)[1] == "pass"
    assert telemetry.assess_gpu([snap], 5)[1] == "inconclusive"


def test_gpu_unidentified_device_does_not_claim_per_device_coverage():
    snap = snapshot(timestamp=time.time() * 1000)
    for sample in snap["samples"]:
        sample["labels"] = {}
    assert telemetry.assess_gpu([snap], 60)[1] == "inconclusive"


def test_gpu_constant_preexisting_xid_is_historical():
    snap = snapshot({"0": [100, 30, 45, 0, 79]}, timestamp=time.time()*1000)
    metrics, status, _ = telemetry.assess_gpu([snap, snap], 60)
    assert status == "pass" and not metrics["alerts"]
    assert metrics["warnings"][0]["historical_xid"] == 79


def test_gpu_xid_after_driver_reset_is_a_new_event():
    snaps = [snapshot({'0': [100, 30, 45, 0, xid]}, timestamp=time.time()*1000)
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
        f'gpu="{device}"', [100, 30, 45, 0, xid if device == devices - 1 else 0], timestamp=time.time() * 1000)]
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
        assert any(a["gpu"] == "7" and a["value"] == 79 for a in result.metrics["alerts"])
        assert len(first["samples"]) <= 128


def test_optional_spec_series_preserve_complete_gpu_at_small_cap():
    for spec in (False, True):
        snap, config = combined_snapshot(engines=0, devices=1, limit=10, spec=spec)
        assert gpu_check([snap], config).status == "pass"
        assert len(snap["samples"]) <= 10


def test_actual_gpu_truncation_cannot_pass_without_declared_gpu_count():
    snap, config = combined_snapshot(engines=0, devices=2, limit=5, spec=False)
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
    first, config = combined_snapshot(engines=0, devices=2, limit=5, spec=False)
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
    body = '\n'.join(gpu_lines(labels, [100, 30, 45, 0, 0], timestamp=time.time() * 1000))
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
