"""Host-wide RAM and swap: local sampling, node_exporter summary and baseline comparison (#292)."""

import re
import subprocess
import sys

import pytest

from giraffe import resources, runner, telemetry
from giraffe.models import RunConfig, Target
from giraffe.reporting import compare_baseline
from tests.test_runner import FakeClient, config

GIB = 1024**3


@pytest.fixture
def fake_client(monkeypatch):
    class Client(FakeClient):
        active, peak, closed, scenarios = 0, 0, [], []
        bad_target = None
        delay = .03
    monkeypatch.setattr(runner, "LLMClient", Client)
    return Client


@pytest.fixture
def fast_sampler(monkeypatch):
    original = runner.PhaseSampler
    monkeypatch.setattr(runner, "PhaseSampler", lambda phase: original(phase, interval=.005))


def test_meminfo_parsing_uses_available_and_swap_free():
    text = ("MemTotal:       16384000 kB\nMemFree:          100000 kB\nMemAvailable:    4096000 kB\n"
            "SwapTotal:       2048000 kB\nSwapFree:        1024000 kB\n")
    assert resources.parse_meminfo(text) == {
        "ram": {"total_bytes": 16384000 * 1024, "used_bytes": 12288000 * 1024,
                "definition": "linux-memtotal-minus-memavailable"},
        "swap": {"total_bytes": 2048000 * 1024, "used_bytes": 1024000 * 1024,
                 "definition": "linux-swaptotal-minus-swapfree"}}
    disabled = resources.parse_meminfo("MemTotal: 10 kB\nMemAvailable: 4 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")
    assert disabled["swap"] == {"total_bytes": 0, "used_bytes": 0, "definition": "linux-swaptotal-minus-swapfree"}
    # RAM and swap fail independently; impossible values are not measurements.
    assert resources.parse_meminfo("MemTotal: 10 kB\nMemAvailable: 4 kB\n")["swap"] is None
    assert resources.parse_meminfo("MemTotal: 10 kB\nMemAvailable: 40 kB\nSwapTotal: 4 kB\nSwapFree: 1 kB\n") == {
        "ram": None, "swap": {"total_bytes": 4096, "used_bytes": 3072, "definition": "linux-swaptotal-minus-swapfree"}}


@pytest.mark.parametrize("total,used", [(10, 11), (10, -1), (10.0, 5), (True, 0), (None, 1), (10, None)])
def test_invalid_host_values_are_not_measured(total, used):
    assert resources._host_reading(total, used, "d") is None


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS reader")
def test_macos_reader_matches_sysctl_and_vm_stat():
    reading = resources.host_memory()
    assert reading["ram"]["total_bytes"] == int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    assert reading["ram"]["definition"] == "macos-app-wired-compressed"
    assert 0 < reading["ram"]["used_bytes"] < reading["ram"]["total_bytes"]
    swap = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    total_mb, used_mb = (float(re.search(rf"{name} = ([\d.]+)M", swap)[1]) for name in ("total", "used"))
    assert reading["swap"]["total_bytes"] == pytest.approx(total_mb * 1024**2, abs=1024**2)
    assert reading["swap"]["used_bytes"] == pytest.approx(used_mb * 1024**2, rel=.2, abs=256 * 1024**2)
    # Field layout check: the struct's wired page count matches vm_stat.
    library, host = resources._macos_library()
    stats = resources._VMStatistics64()
    count = resources.ctypes.c_uint(resources.ctypes.sizeof(stats) // resources.ctypes.sizeof(resources.ctypes.c_int))
    assert library.host_statistics64(host, 4, resources.ctypes.byref(stats), resources.ctypes.byref(count)) == 0
    wired = int(re.search(r"Pages wired down:\s+(\d+)", subprocess.check_output(["vm_stat"], text=True))[1])
    assert stats.wire_count == pytest.approx(wired, rel=.1)


def test_host_reader_never_raises(monkeypatch):
    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(resources, "parse_meminfo", lambda text: 1 / 0)
    assert resources.host_memory() == {"ram": None, "swap": None}
    monkeypatch.setattr(resources.sys, "platform", "plan9")
    assert resources.host_memory() == {"ram": None, "swap": None}


@pytest.mark.parametrize("url,expected", [("http://localhost:11434", True), ("http://api.localhost/v1", True),
                                          ("http://127.0.0.2:8000", True), ("http://[::1]:8000", True),
                                          ("http://10.0.0.5:8000", False), ("https://example.com", False),
                                          ("http://localhost.example.com", False)])
def test_loopback_targets(url, expected):
    assert resources.is_loopback_url(url) is expected


def test_tracker_credits_tagged_readings_and_stops():
    reading = {"ram": {"total_bytes": 10, "used_bytes": 4, "definition": "d"}, "swap": None}
    tracker = resources.HostMemoryTracker(["a", "b"], 1.0)
    tracker.add((reading, ("a",), "t0", 0.0))
    tracker.add(({"ram": {**reading["ram"], "used_bytes": 7}, "swap": None}, ("a", "b"), "t1", 1.0))
    tracker.add(({"ram": {**reading["ram"], "used_bytes": 5}, "swap": None}, ("a",), "t2", 2.0))
    record = tracker.record("a")
    assert record["ram"] | {} == {"definition": "d", "unit": "bytes", "total_bytes": 10, "total_changed": False,
                                  "start_used_bytes": 4, "peak_used_bytes": 7, "end_used_bytes": 5, "samples": 3}
    assert record["swap"]["state"] == "not_measured"
    assert record["window"]["overlapping_targets"] and record["window"]["elapsed_seconds"] == 2.0
    assert tracker.record("b")["ram"]["samples"] == 1
    tracker.stopped = True
    assert tracker.tag(lambda name: True, "t", 0) is None


def _reading(used, swap=1 * GIB):
    return {"ram": {"total_bytes": 64 * GIB, "used_bytes": used, "definition": "macos-app-wired-compressed"},
            "swap": {"total_bytes": 6 * GIB, "used_bytes": swap, "definition": "macos-vm-swapusage"}}


@pytest.mark.realtime(reason="the RAM sampler thread credits host readings in real time")
async def test_sequential_loopback_targets_get_separate_windows_without_scoring(monkeypatch, fake_client, fast_sampler):
    state = {"scoring": False}
    original = resources.PhaseSampler.set_phase

    def set_phase(self, phase):
        state["scoring"] = state["scoring"] or phase == "scoring"
        return original(self, phase)
    monkeypatch.setattr(resources.PhaseSampler, "set_phase", set_phase)
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(99 * GIB if state["scoring"] else 20 * GIB))
    targets = [Target(name="one", model="m", url="http://localhost:1234"),
               Target(name="two", model="m", url="http://127.0.0.1:1234"),
               Target(name="remote", model="m", url="http://10.1.2.3:1234")]
    report = await runner.run_suite(config(targets=targets, samples=4))
    records = {name: report.observations["targets"][name]["host_memory"] for name in ("one", "two", "remote")}
    for name in ("one", "two"):
        record = records[name]
        assert record["source"] == "giraffe-local-sampler" and record["scope"] == "host-wide"
        assert record["host"]["label"] == "Machine running Giraffe"
        assert record["window"]["definition"] == "this target's requests"
        assert record["ram"]["samples"] > 0 and record["ram"]["peak_used_bytes"] == 20 * GIB
        assert record["swap"]["peak_used_bytes"] == GIB
        assert "overlapping_targets" not in record["window"]
    assert records["one"]["window"]["finished_at"] <= records["two"]["window"]["started_at"]
    assert records["remote"]["state"] == "not_measured" and records["remote"]["ram"]["state"] == "not_measured"
    assert state["scoring"]


@pytest.mark.realtime(reason="the RAM sampler thread credits host readings in real time")
async def test_host_reader_failure_never_breaks_rss_sampling_or_run(monkeypatch, fake_client, fast_sampler):
    monkeypatch.setattr(resources, "current_rss_bytes", lambda: 5 * 1024**2)

    def broken(*_args, **_kwargs):
        raise RuntimeError("host read failed")
    monkeypatch.setattr(resources.HostMemoryTracker, "tag", broken)
    report = await runner.run_suite(config())
    assert report.observations["resources"]["measurement_available"]
    assert report.observations["resources"]["sampled_peak_rss_bytes"]["traffic"] == 5 * 1024**2
    record = report.observations["targets"]["service"]["host_memory"]
    assert record["ram"] == {"state": "not_measured", "reason": "No sample fell inside this target's requests."}


def _node_body(cores=2, *, ram=(32 * GIB, 12 * GIB), swap=(4 * GIB, 3 * GIB), nodename="gpu-node-1"):
    lines = [f'node_cpu_seconds_total{{cpu="{cpu}",mode="{mode}"}} 10'
             for cpu in range(cores) for mode in ("idle", "iowait", "irq", "nice", "softirq", "steal", "system", "user")]
    lines += [f"node_memory_MemAvailable_bytes {ram[1]}", f"node_memory_MemTotal_bytes {ram[0]}"]
    if swap:
        lines += [f"node_memory_SwapFree_bytes {swap[1]}", f"node_memory_SwapTotal_bytes {swap[0]}"]
    lines.append(f'node_uname_info{{nodename="{nodename}",sysname="Linux"}} 1')
    return "\n".join(lines)


def _host_snapshot(body, elapsed, *, period=5.0):
    cfg = RunConfig(targets=[Target(name="t", model="m", url="http://10.0.0.1/v1")])
    result = telemetry.parse(body, cfg.targets[0], cfg, host=True)
    hosts = {s["labels"].get("nodename") for s in result["samples"] if s["family"] == "host_identity"}
    return {"host": result | {"collected_at": f"2026-12-07T00:00:{elapsed:02d}Z", "elapsed_seconds": elapsed,
                              "collection_period_seconds": period, "host_identity": "10.0.0.1",
                              "reported_host_identities": sorted(h for h in hosts if h)}}


def test_exporter_swap_families_are_parsed_and_optional():
    snapshot = _host_snapshot(_node_body(), 0)["host"]
    assert {"host_swap_total", "host_swap_free"} <= {s["family"] for s in snapshot["samples"]}
    without = _host_snapshot(_node_body(swap=None), 0)["host"]
    assert without["missing_families"] == []
    summary = telemetry.host_memory_from_snapshots({"snapshots": [{"host": without}]})
    assert summary["ram"]["peak_used_bytes"] == 20 * GIB
    assert summary["swap"]["state"] == "not_measured"


def test_many_core_exporter_keeps_ram_and_swap_and_still_caps_cpu():
    snapshot = _host_snapshot(_node_body(cores=32), 0)["host"]
    assert "host_cpu_seconds" in snapshot["truncated_families"]
    assert not {"host_ram_total", "host_ram_available", "host_swap_total", "host_swap_free",
                "host_identity"} & set(snapshot["truncated_families"])
    assert sum(s["family"] == "host_cpu_seconds" for s in snapshot["samples"]) == 128
    assert snapshot["reported_host_identities"] == ["gpu-node-1"]
    # The allowance is bounded: a federated body cannot bypass the cap with many memory series.
    federated = "\n".join(f'node_memory_MemTotal_bytes{{instance="{i}"}} 1' for i in range(200))
    parsed = telemetry.parse(_node_body(cores=32) + "\n" + federated,
                             Target(name="t", model="m", url="http://x"), RunConfig(targets=[Target(name="t", model="m", url="http://x")]), host=True)
    assert sum(s["family"] == "host_ram_total" for s in parsed["samples"]) == telemetry.HOST_UNCAPPED_SERIES
    assert "host_ram_total" in parsed["truncated_families"]


def test_exporter_summary_start_peak_end_over_fresh_scrapes():
    snapshots = [_host_snapshot(_node_body(ram=(32 * GIB, avail), swap=(4 * GIB, free)), elapsed)
                 for elapsed, avail, free in ((0, 22 * GIB, 4 * GIB), (5, 10 * GIB, 2 * GIB), (10, 14 * GIB, 3 * GIB))]
    snapshots.insert(1, {"host": {"status": "connection_failure", "samples": []}})
    summary = telemetry.host_memory_from_snapshots({"snapshots": snapshots})
    assert summary["source"] == "node_exporter" and summary["host"]["label"] == "gpu-node-1"
    assert summary["window"]["interval_seconds"] == 5.0 and summary["window"]["elapsed_seconds"] == 10
    assert summary["ram"] == {"definition": "linux-memtotal-minus-memavailable", "unit": "bytes",
                              "total_bytes": 32 * GIB, "total_changed": False, "start_used_bytes": 10 * GIB,
                              "peak_used_bytes": 22 * GIB, "end_used_bytes": 18 * GIB, "samples": 3}
    assert (summary["swap"]["start_used_bytes"], summary["swap"]["peak_used_bytes"]) == (0, 2 * GIB)


def _record(ram_peak, swap_peak=None, *, definition="macos-app-wired-compressed", source="giraffe-local-sampler",
            label="Machine running Giraffe", interval=1.0, total=64 * GIB):
    def metric(peak, definition):
        return {"definition": definition, "unit": "bytes", "total_bytes": total, "total_changed": False,
                "start_used_bytes": peak - GIB, "peak_used_bytes": peak, "end_used_bytes": peak, "samples": 9}
    return {"scope": "host-wide", "source": source, "host": {"label": label, "os": "macOS"},
            "window": {"definition": "this target's requests", "interval_seconds": interval},
            "ram": metric(ram_peak, definition) if ram_peak is not None else {"state": "not_measured", "reason": "x"},
            "swap": metric(swap_peak, "macos-vm-swapusage") if swap_peak is not None else {"state": "not_measured", "reason": "x"}}


def test_comparison_rules_per_metric():
    same = resources.host_memory_comparison(_record(18 * GIB, 2 * GIB), _record(21 * GIB, 3 * GIB))
    assert same["metrics"]["ram"]["difference_bytes"] == -3 * GIB
    assert same["metrics"]["swap"]["difference_bytes"] == -GIB
    mismatch = resources.host_memory_comparison(_record(18 * GIB, definition="linux-memtotal-minus-memavailable"),
                                                _record(21 * GIB))
    assert mismatch["metrics"]["ram"]["difference_bytes"] is None
    assert mismatch["metrics"]["ram"]["reason"].startswith("Different measurement definitions")
    window = resources.host_memory_comparison(_record(18 * GIB, interval=5.0), _record(21 * GIB))
    assert window["metrics"]["ram"]["reason"] == "Different sampling sources or windows"
    independent = resources.host_memory_comparison(_record(18 * GIB, None), _record(21 * GIB, 3 * GIB))
    assert independent["metrics"]["ram"]["difference_bytes"] == -3 * GIB
    assert independent["metrics"]["swap"]["reason"] == "Not measured in the current run"
    old = resources.host_memory_comparison(_record(18 * GIB, GIB), None)
    assert {row["reason"] for row in old["metrics"].values()} == {"Not measured in the baseline run"}
    capacity = resources.host_memory_comparison(_record(18 * GIB, total=32 * GIB), _record(21 * GIB))
    assert capacity["metrics"]["ram"]["difference_bytes"] == -3 * GIB
    assert capacity["metrics"]["ram"]["note"].startswith("Different hosts or capacity")


@pytest.mark.realtime(reason="the RAM sampler thread credits host readings in real time")
async def test_compare_baseline_adds_host_memory_without_changing_outcome(monkeypatch, fake_client, fast_sampler):
    used = {"ram": 30 * GIB}
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(used["ram"]))
    baseline = await runner.run_suite(config())
    used["ram"] = 26 * GIB
    current = await runner.run_suite(config())
    compared = compare_baseline(current, baseline)
    entry = compared.baseline["targets"][0]
    assert entry["host_memory"]["metrics"]["ram"]["difference_bytes"] == -4 * GIB
    assert entry["host_memory"]["metrics"]["swap"]["difference_bytes"] == 0
    for report in (current, baseline):
        for observed in report.observations["targets"].values():
            observed.pop("host_memory")
    stripped = compare_baseline(current, baseline)
    plain = stripped.baseline["targets"][0]
    assert plain["host_memory"]["metrics"]["ram"]["reason"] == "Not measured in either run"
    for key in ("status", "summary", "reasons", "comparability", "comparisons"):
        assert entry[key] == plain[key]
    assert [(c.id, c.status) for c in compared.checks] == [(c.id, c.status) for c in stripped.checks]
    assert compared.overall == stripped.overall


@pytest.mark.realtime(reason="the RAM sampler thread credits host readings in real time")
async def test_target_shorter_than_the_interval_is_measured_at_its_start_and_end(monkeypatch, fake_client):
    original = runner.PhaseSampler
    monkeypatch.setattr(runner, "PhaseSampler", lambda phase: original(phase, interval=100))
    used = iter(range(10 * GIB, 100 * GIB, GIB))
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(next(used)))
    report = await runner.run_suite(config())
    record = report.observations["targets"]["service"]["host_memory"]
    assert record["ram"]["samples"] == 2
    assert record["ram"]["start_used_bytes"] < record["ram"]["end_used_bytes"] == record["ram"]["peak_used_bytes"]
