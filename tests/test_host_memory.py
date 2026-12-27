"""Host-wide RAM and swap: local sampling, node_exporter summary and baseline comparison (#292)."""

import re
import subprocess
import sys

import pytest

from giraffe import resources, runner, telemetry
from giraffe.host_memory import _host_workload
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


def _tracker(local=("a", "b"), spans=None, readings=(), **kwargs):
    """A tracker with synthetic request spans and ``(t0, reading)`` readings, as offsets from the run start."""
    tracker = resources.HostMemoryTracker(local, 0.0, **kwargs)
    tracker.spans = {name: [list(span) for span in rows] for name, rows in (spans or {}).items()}
    tracker.readings = [(t0, t0 + .001, reading) for t0, reading in readings]
    return tracker


def _ram(used, total=10, definition="d"):
    return {"ram": {"total_bytes": total, "used_bytes": used, "definition": definition}, "swap": None}


def test_tracker_window_keeps_peak_capacity_and_coverage():
    tracker = _tracker(spans={"a": [(0, 3.5)]}, readings=[
        (0.0, _ram(4)), (1.0, _ram(7, 12)), (2.0, _ram(5, 9)), (4.0, _ram(99))])
    record = tracker.record("a")
    assert record["ram"] == {"definition": "d", "unit": "bytes", "start_used_bytes": 4, "peak_used_bytes": 7,
                             "peak_total_bytes": 12, "end_used_bytes": 5, "samples": 3, "attempted": 3,
                             "coverage_complete": True}
    assert record["swap"]["state"] == "not_measured"
    assert record["window"]["elapsed_seconds"] == 2.0
    assert tracker.record("b")["ram"] == {
        "state": "not_measured", "reason": "No host reading started while this target's requests were in flight."}
    tracker.readings.append((3.0, 3.001, {"ram": None, "swap": None}))
    assert tracker.record("a")["ram"]["coverage_complete"] is False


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
        assert record["ram"]["coverage_complete"] and record["ram"]["peak_total_bytes"] == 64 * GIB
        assert record["swap"]["peak_used_bytes"] == GIB
        assert "overlapping_targets" not in record["window"]
    assert records["one"]["window"]["finished_at"] <= records["two"]["window"]["started_at"]
    assert records["remote"]["state"] == "not_measured" and records["remote"]["ram"]["state"] == "not_measured"
    assert state["scoring"]


@pytest.mark.realtime(reason="the RAM sampler thread credits host readings in real time")
async def test_host_reader_failure_never_breaks_rss_sampling_or_run(monkeypatch, fake_client, fast_sampler):
    monkeypatch.setattr(resources, "current_rss_bytes", lambda: 5 * 1024**2)

    def broken(*_args, **_kwargs):
        raise RuntimeError("host hook failed")
    monkeypatch.setattr(resources.HostMemoryTracker, "request_started", broken)
    monkeypatch.setattr(resources.HostMemoryTracker, "request_finished", broken)
    report = await runner.run_suite(config())
    assert report.overall == "pass"
    assert report.observations["resources"]["measurement_available"]
    assert report.observations["resources"]["sampled_peak_rss_bytes"]["traffic"] == 5 * 1024**2
    assert "host_memory" in report.observations["targets"]["service"]


def _node_body(cores=2, *, ram=(32 * GIB, 12 * GIB), swap=(4 * GIB, 3 * GIB), nodename="gpu-node-1"):
    lines = [f'node_cpu_seconds_total{{cpu="{cpu}",mode="{mode}"}} 10'
             for cpu in range(cores) for mode in ("idle", "iowait", "irq", "nice", "softirq", "steal", "system", "user")]
    lines += [f"node_memory_MemAvailable_bytes {ram[1]}", f"node_memory_MemTotal_bytes {ram[0]}"]
    if swap:
        lines += [f"node_memory_SwapFree_bytes {swap[1]}", f"node_memory_SwapTotal_bytes {swap[0]}"]
    lines.append(f'node_uname_info{{nodename="{nodename}",sysname="Linux"}} 1')
    return "\n".join(lines)


def _host_snapshot(body, elapsed, *, period=5.0, phase="short", cfg=None):
    cfg = cfg or RunConfig(targets=[Target(name="t", model="m", url="http://10.0.0.1/v1")])
    result = telemetry.parse(body, cfg.targets[0], cfg, host=True)
    hosts = {s["labels"].get("nodename") for s in result["samples"] if s["family"] == "host_identity"}
    return {"phase": phase, "elapsed_seconds": elapsed,
            "host": result | {"phase": phase, "collected_at": f"2026-12-07T00:00:{elapsed:02d}Z", "elapsed_seconds": elapsed,
                              "collection_period_seconds": period, "host_identity": "10.0.0.1",
                              "reported_host_identities": sorted(h for h in hosts if h)}}


SPANS = [[0, 100]]


def _telemetry(*snapshots, failed=(), stopped_at=1000, **extra):
    """serving_telemetry with a host scrape ledger: one saved attempt per snapshot, plus attempts at
    the ``failed`` offsets that were cancelled before they were saved."""
    attempts = [{"elapsed_seconds": snap["host"]["elapsed_seconds"], "snapshot": index} for index, snap in enumerate(snapshots)]
    attempts += [{"elapsed_seconds": offset} for offset in failed]
    return {"snapshots": list(snapshots), "host_scrape_attempts": sorted(attempts, key=lambda a: a["elapsed_seconds"]),
            "host_sampling_stopped_at": stopped_at, **extra}


def _summary(data, spans=SPANS):
    record = telemetry.host_memory_from_snapshots(data, spans)
    record["window"].update(requests=len(spans), cut_requests=0, workload={"warm": len(spans)})
    return record


def test_exporter_swap_families_are_parsed_and_optional():
    snapshot = _host_snapshot(_node_body(), 0)["host"]
    assert {"host_swap_total", "host_swap_free"} <= {s["family"] for s in snapshot["samples"]}
    without = _host_snapshot(_node_body(swap=None), 0)
    assert without["host"]["missing_families"] == []
    summary = _summary(_telemetry(without))
    assert summary["ram"]["peak_used_bytes"] == 20 * GIB
    assert summary["swap"]["state"] == "not_measured"


def test_many_core_exporter_keeps_ram_and_swap_and_still_caps_cpu():
    snapshot = _host_snapshot(_node_body(cores=32), 0)["host"]
    assert "host_cpu_seconds" in snapshot["truncated_families"]
    assert not {"host_ram_total", "host_ram_available", "host_swap_total", "host_swap_free",
                "host_identity"} & set(snapshot["truncated_families"])
    assert sum(s["family"] == "host_cpu_seconds" for s in snapshot["samples"]) == 128
    assert snapshot["reported_host_identities"] == ["gpu-node-1"]
    # Even a flood across all five protected families cannot multiply the shared series budget.
    parsed = _host_snapshot(_node_body(cores=32) + "\n" + _node_body(cores=0, nodename="second"), 0)["host"]
    assert len(parsed["samples"]) == 128 + 5
    assert set(parsed["truncated_families"]) == {s["family"] for s in parsed["samples"]}
    assert sum(s["family"] == "host_cpu_seconds" for s in parsed["samples"]) == 128


def test_exporter_summary_start_peak_end_over_fresh_scrapes():
    snapshots = [_host_snapshot(_node_body(ram=(32 * GIB, avail), swap=(4 * GIB, free)), elapsed)
                 for elapsed, avail, free in ((0, 22 * GIB, 4 * GIB), (5, 10 * GIB, 2 * GIB), (10, 14 * GIB, 3 * GIB))]
    summary = _summary(_telemetry(*snapshots))
    assert summary["source"] == "node_exporter" and summary["host"]["label"] == "gpu-node-1"
    assert summary["window"]["interval_seconds"] == 5.0 and summary["window"]["elapsed_seconds"] == 10
    assert summary["ram"] == {"definition": "linux-memtotal-minus-memavailable", "unit": "bytes",
                              "start_used_bytes": 10 * GIB, "peak_used_bytes": 22 * GIB, "peak_total_bytes": 32 * GIB,
                              "end_used_bytes": 18 * GIB, "samples": 3, "attempted": 3, "coverage_complete": True}
    assert (summary["swap"]["start_used_bytes"], summary["swap"]["peak_used_bytes"]) == (0, 2 * GIB)


def _record(ram_peak, swap_peak=None, *, definition="macos-app-wired-compressed", source="giraffe-local-sampler",
            label="Machine running Giraffe", interval=1.0, total=64 * GIB, swap_total=None, samples=9, attempted=9,
            overlapped=False):
    def metric(peak, definition, capacity=total):
        return {"definition": definition, "unit": "bytes", "start_used_bytes": peak - GIB, "peak_used_bytes": peak,
                "peak_total_bytes": capacity, "end_used_bytes": peak, "samples": samples, "attempted": attempted,
                "coverage_complete": samples == attempted}
    return {"scope": "host-wide", "source": source, "host": {"label": label, "os": "macOS"},
            "window": {"definition": "this target's requests", "interval_seconds": interval,
                       "requests": 9, "cut_requests": 0, "workload": {"warm": 9},
                       **({"overlapping_targets": True} if overlapped else {})},
            "ram": metric(ram_peak, definition) if ram_peak is not None else {"state": "not_measured", "reason": "x"},
            "swap": (metric(swap_peak, "macos-vm-swapusage", total if swap_total is None else swap_total)
                     if swap_peak is not None else {"state": "not_measured", "reason": "x"})}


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
    assert independent["metrics"]["swap"]["reason"] == "Not measured in the current run: x"
    old = resources.host_memory_comparison(_record(18 * GIB, GIB), None)
    assert {row["reason"] for row in old["metrics"].values()} == {
        "Baseline run was saved before host memory was recorded; rerun it."}
    assert resources.host_memory_comparison(None, _record(18 * GIB))["metrics"]["ram"]["reason"] == (
        "Current run was saved before host memory was recorded; rerun it.")
    capacity = resources.host_memory_comparison(_record(18 * GIB, total=32 * GIB), _record(21 * GIB))
    assert capacity["metrics"]["ram"]["difference_bytes"] == -3 * GIB
    assert capacity["metrics"]["ram"]["note"].startswith("Different hosts or capacity")


def test_swap_capacity_change_is_reported_separately_from_host_and_ram_capacity():
    # macOS adds swap files on demand, so one Mac can report 3 GiB of swap in one run and 4 GiB in the next.
    grown = resources.host_memory_comparison(_record(18 * GIB, 3 * GIB, swap_total=4 * GIB),
                                             _record(18 * GIB, 2 * GIB, swap_total=3 * GIB))
    assert grown["metrics"]["swap"]["note"] == "Reported swap capacity changed."
    assert grown["metrics"]["swap"]["difference_bytes"] == GIB
    assert grown["metrics"]["ram"]["note"] is None
    steady = resources.host_memory_comparison(_record(18 * GIB, 3 * GIB, swap_total=3 * GIB),
                                              _record(18 * GIB, 2 * GIB, swap_total=3 * GIB))
    assert steady["metrics"]["swap"]["note"] is None
    # A change in total RAM keeps the capacity note on the RAM row only.
    resized = resources.host_memory_comparison(_record(18 * GIB, 3 * GIB, total=32 * GIB, swap_total=3 * GIB),
                                               _record(18 * GIB, 2 * GIB, swap_total=3 * GIB))
    assert resized["metrics"]["ram"]["note"].startswith("Different hosts or capacity")
    assert resized["metrics"]["swap"]["note"] is None
    # A different host keeps the capacity note on both rows.
    other = resources.host_memory_comparison(_record(18 * GIB, 3 * GIB, label="Other machine", swap_total=3 * GIB),
                                             _record(18 * GIB, 2 * GIB, swap_total=3 * GIB))
    for metric in ("ram", "swap"):
        assert other["metrics"][metric]["note"].startswith("Different hosts or capacity")
    assert other["metrics"]["swap"]["difference_bytes"] == GIB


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
    assert plain["host_memory"]["metrics"]["ram"]["reason"].startswith("Baseline run was saved before")
    for key in ("status", "summary", "reasons", "comparability", "comparisons"):
        assert entry[key] == plain[key]
    assert [(c.id, c.status) for c in compared.checks] == [(c.id, c.status) for c in stripped.checks]
    assert compared.overall == stripped.overall


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_target_shorter_than_the_interval_is_measured(monkeypatch, fake_client):
    original = runner.PhaseSampler
    monkeypatch.setattr(runner, "PhaseSampler", lambda phase: original(phase, interval=100))
    used = iter(range(10 * GIB, 100 * GIB, GIB))
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(next(used)))
    report = await runner.run_suite(config())
    record = report.observations["targets"]["service"]["host_memory"]
    # Opening a request span wakes the reader even for a run shorter than the interval.
    assert record["ram"]["samples"] >= 1 and record["ram"]["coverage_complete"]


# Owner review scenarios on PR 312 (F1-F10) and the agreed plan's added cases.


@pytest.mark.realtime(reason="the RSS guardrail and the host memory thread run in real time")
async def test_slow_host_read_never_delays_the_rss_guardrail(monkeypatch, fake_client):
    """F1: a 300 ms host read must not hide RSS growth measured during a request."""
    import time
    monkeypatch.setattr(resources, "current_rss_bytes", lambda: 1)
    original = fake_client.execute

    async def execute(self, spec, **kwargs):
        monkeypatch.setattr(resources, "current_rss_bytes", lambda: 2 * 1024**2)
        return await original(self, spec, **kwargs)
    monkeypatch.setattr(fake_client, "execute", execute)
    monkeypatch.setattr(fake_client, "delay", .05)

    def slow_read():
        time.sleep(.3)
        return _reading(20 * GIB)
    monkeypatch.setattr(resources, "host_memory", slow_read)
    original_sampler = runner.PhaseSampler
    monkeypatch.setattr(runner, "PhaseSampler", lambda phase: original_sampler(phase, interval=.01))
    report = await runner.run_suite(config(max_memory_mb=1))
    assert report.overall == "inconclusive"
    assert report.observations["resources"]["memory_limit_stopped_run"]
    assert report.observations["stop_cause"]["kind"] == "memory"
    assert report.abort_reason.startswith("memory limit reached")


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_readings_before_the_first_request_are_not_credited(monkeypatch, fake_client):
    """F2: a restart's old deployment (50 GiB) before the first request is outside the window."""
    state = {"used": 50 * GIB}
    original = fake_client.__aenter__

    async def enter(self):
        state["used"] = 20 * GIB  # new deployment up; requests follow
        return await original(self)
    monkeypatch.setattr(fake_client, "__aenter__", enter)
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(state["used"]))
    report = await runner.run_suite(config())
    ram = report.observations["targets"]["service"]["host_memory"]["ram"]
    assert (ram["start_used_bytes"], ram["peak_used_bytes"]) == (20 * GIB, 20 * GIB)


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_target_without_requests_is_not_measured(monkeypatch, fake_client):
    """F2: a target that sent zero requests gets no host memory and no peak difference."""
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(20 * GIB))
    targets = [Target(name="busy", model="m", url="http://localhost:1234"),
               Target(name="idle", model="m", url="http://localhost:1235")]
    reports = []
    for _ in range(2):
        report = await runner.run_suite(config(targets=targets, max_requests=1))
        assert report.observations["request_counts"]["targets"]["idle"]["sent"] == 0
        reports.append(report)
    idle = reports[1].observations["targets"]["idle"]["host_memory"]
    assert idle["state"] == "not_measured" and idle["reason"] == "No requests were sent for this target."
    entry = next(row for row in compare_baseline(reports[1], reports[0]).baseline["targets"] if row["target"] == "idle")
    assert entry["host_memory"]["metrics"]["ram"]["difference_bytes"] is None
    assert entry["host_memory"]["metrics"]["ram"]["reason"] == (
        "Not measured in either run: no requests were sent for this target")


def _scrapes(*rows, phase="short", **extra):
    """rows: (elapsed, available GiB, nodename), or None for an attempt cancelled before it was saved."""
    snapshots = [_host_snapshot(_node_body(ram=(32 * GIB, row[1] * GIB), nodename=row[2]), row[0], phase=phase)
                 for row in rows if row is not None]
    return _telemetry(*snapshots, failed=[index for index, row in enumerate(rows) if row is None], **extra)


def test_failed_in_window_scrapes_make_coverage_incomplete():
    """Round 2: baseline 3 of 3 scrapes, current 1 of 3 -> no peak difference."""
    baseline = _summary(_scrapes((0, 10, "n"), (5, 12, "n"), (10, 14, "n")))
    current = _summary(_scrapes((0, 22, "n"), None, None))
    row = resources.host_memory_comparison(current, baseline)["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert row["reason"] == "Incomplete coverage (baseline 3 of 3, current 1 of 3 readings)"
    assert baseline["ram"]["coverage_complete"] and not current["ram"]["coverage_complete"]


def test_cancelled_scrape_still_counts_as_a_due_attempt():
    """F3: both runs began two scrapes in the window; teardown cancelled the current run's second one before it
    was saved. That is 1 of 2, not "1 of 1, complete" with a -12 GiB difference."""
    baseline = _summary(_scrapes((0, 2, "n"), (1, 20, "n")))
    current = _summary(_scrapes((0, 14, "n"), None))
    assert (current["ram"]["samples"], current["ram"]["attempted"], current["ram"]["coverage_complete"]) == (1, 2, False)
    row = resources.host_memory_comparison(current, baseline)["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert row["reason"] == "Incomplete coverage (baseline 2 of 2, current 1 of 2 readings)"


@pytest.mark.parametrize("budget", [2, 128])
def test_changing_or_truncated_node_set_cannot_produce_cpu_usage(budget):
    cfg = config(metrics_max_series=budget)

    def snapshot(second_node, elapsed):
        body = (f'node_cpu_seconds_total{{cpu="0",mode="idle"}} {elapsed + 1}\n'
                f'node_cpu_seconds_total{{cpu="0",mode="user"}} {elapsed + 1}\n'
                'node_uname_info{nodename="a"} 1\n'
                f'node_uname_info{{nodename="{second_node}"}} 1')
        return _host_snapshot(body, elapsed, cfg=cfg)["host"]

    before = snapshot("b", 0)
    after = snapshot("c", 1)
    assert telemetry._derive_host([before, after], True)["host_cpu_percent"]["value"] is None
    if budget == 128:
        assert telemetry._derive_host([before, snapshot("b", 1)], True)["host_cpu_percent"]["value"] == 50


def test_exporter_host_identity_must_stay_the_same():
    """Round 2: node A then node B is not a growth of 10 GiB."""
    summary = _summary(_scrapes((0, 22, "node-a"), (5, 12, "node-b")))
    assert summary["ram"] == {"state": "not_measured", "reason": "Host identity changed between scrapes."}
    mixed = _host_snapshot(_node_body() + '\nnode_uname_info{nodename="node-b",sysname="Linux"} 1', 1)
    assert mixed["host"]["reported_host_identities"] == ["gpu-node-1", "node-b"]
    one_good = _scrapes((0, 22, "gpu-node-1"))
    partial = _summary(_telemetry(one_good["snapshots"][0], mixed))
    assert (partial["ram"]["samples"], partial["ram"]["attempted"], partial["ram"]["coverage_complete"]) == (1, 2, False)


def test_ram_and_swap_from_different_nodes_are_both_not_measured():
    """F8: RAM from node A and swap from node B never appear as "Measured on node-b"."""
    ram_only = _host_snapshot(_node_body(swap=None, nodename="node-a"), 0)
    swap_only = _host_snapshot("\n".join(line for line in _node_body(nodename="node-b").splitlines()
                                        if "MemTotal" not in line and "MemAvailable" not in line), 1)
    summary = _summary(_telemetry(ram_only, swap_only))
    for metric in ("ram", "swap"):
        assert summary[metric] == {"state": "not_measured", "reason": "Host identity changed between scrapes."}
    assert summary["host"]["label"] == "configured host exporter"


@pytest.mark.parametrize("same_scrape", [True, False])
def test_host_metrics_cannot_mix_labels_even_without_uname(same_scrape):
    ram = 'node_memory_MemTotal_bytes{instance="a"} 30\nnode_memory_MemAvailable_bytes{instance="a"} 15'
    swap = 'node_memory_SwapTotal_bytes{instance="b"} 10\nnode_memory_SwapFree_bytes{instance="b"} 5'
    bodies = [ram + "\n" + swap] if same_scrape else [ram, swap]
    summary = _summary(_telemetry(*(_host_snapshot(body, i) for i, body in enumerate(bodies))))
    assert all(summary[metric]["state"] == "not_measured" for metric in ("ram", "swap"))
    assert "reported_node" not in summary["host"]


def test_uname_must_agree_with_memory_series_on_shared_labels():
    body = ('node_uname_info{nodename="gpu",instance="a"} 1\n'
            'node_memory_MemTotal_bytes{instance="b"} 30\nnode_memory_MemAvailable_bytes{instance="b"} 15')
    summary = _summary(_telemetry(_host_snapshot(body, 0)))
    assert summary["ram"]["state"] == "not_measured"
    # Uname still identifies the exporting peer, even though its gauges cannot be attributed.
    assert summary["host"]["reported_node"] == "gpu"


def test_only_in_window_reported_node_counts_for_overlap():
    data = _scrapes((0, 1, "before"), (1, 2, "during"), (2, 3, "after"))
    assert _summary(data, spans=[[1, 2]])["host"]["reported_node"] == "during"
    no_name = _host_snapshot(_node_body().rsplit("\n", 1)[0], 0)
    fallback = _summary(_telemetry(no_name))
    assert "reported_node" not in fallback["host"]
    assert fallback["ram"]["coverage_complete"]


async def test_periodic_host_attempt_starts_when_the_host_coroutine_runs(monkeypatch):
    """A request opens after scheduling the scrape, before the host coroutine actually runs."""
    import asyncio

    target = Target(name="service", model="m", url="http://server", host_metrics_url="http://node/metrics")
    run = runner._Run(config(targets=[target]), None, None)
    stop = asyncio.Event()
    now = run.start

    def advance():
        nonlocal now
        now += 1

    async def runtime(*args, **kwargs):
        return {"elapsed_seconds": 0}

    async def host(*args):
        advance()
        stop.set()
        return _host_snapshot(_node_body(), 1)["host"]

    monkeypatch.setattr(telemetry.clock, "monotonic", lambda: now)
    monkeypatch.setattr(telemetry, "_scrape_runtime", runtime)
    monkeypatch.setattr(telemetry, "_scrape_host", host)
    asyncio.get_running_loop().call_soon(advance)
    await telemetry.sample_during(run, target, stop_event=stop)
    data = run.observations[target.name]["serving_telemetry"]
    assert data["host_scrape_attempts"] == [{"elapsed_seconds": 1, "snapshot": 0}]
    assert _summary(data, spans=[[1, 2]])["ram"]["coverage_complete"]


def test_only_attempts_that_started_inside_a_span_are_due():
    """A2': start, idle and end scrapes are outside the target's request spans."""
    data = _telemetry(*(_host_snapshot(_node_body(ram=(32 * GIB, available * GIB)), elapsed)
                        for elapsed, available in ((0, 2), (1, 20), (2, 1), (3, 18), (5, 0))))
    summary = _summary(data, spans=[[.5, 1.5], [2.5, 4]])
    assert (summary["ram"]["start_used_bytes"], summary["ram"]["peak_used_bytes"]) == (12 * GIB, 14 * GIB)
    assert summary["ram"]["coverage_complete"] and summary["ram"]["samples"] == 2
    none = _summary(data, spans=[[5.5, 6]])
    assert none["ram"]["reason"] == "No host scrape ran while this target's requests were in flight."


def test_requests_after_host_sampling_stopped_are_incomplete():
    """B2': the last span must end by the time host sampling stopped; the cap reason names the remedy."""
    early = _summary(_scrapes((0, 10, "n"), (1, 12, "n"), stopped_at=2), spans=[[0, 5]])
    complete = _summary(_scrapes((0, 10, "n"), (1, 12, "n"), stopped_at=6), spans=[[0, 5]])
    assert complete["ram"]["coverage_complete"] and not early["ram"]["coverage_complete"]
    row = resources.host_memory_comparison(early, complete)["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert row["reason"] == "Incomplete coverage in the current run: requests ran after host sampling stopped."
    capped = _summary(_scrapes((0, 10, "n"), (12, 12, "n"), stopped_at=12.2, sample_limit_reached=True), spans=[[0, 20]])
    assert resources.host_memory_comparison(capped, complete)["metrics"]["ram"]["reason"] == (
        "Incomplete coverage in the current run: sample limit reached after 12 s; "
        "raise metrics_max_samples or metrics_interval_seconds.")
    # A cap hit after the target's last request does not void a fully scraped window.
    after = _summary(_scrapes((0, 10, "n"), (12, 12, "n"), stopped_at=30, sample_limit_reached=True), spans=[[0, 20]])
    assert after["ram"]["coverage_complete"]


def test_two_labeled_ram_pairs_keep_the_single_run_reading_but_are_not_compared():
    """F7: main summed labeled RAM pairs into one reading; the comparison needs one series per family."""
    body = "\n".join(f'node_memory_{name}_bytes{{numa="{node}"}} {value}' for node in (0, 1)
                     for name, value in (("MemTotal", 16 * GIB), ("MemAvailable", 6 * GIB)))
    body += '\nnode_uname_info{nodename="n",sysname="Linux"} 1'
    snapshots = [_host_snapshot(body, elapsed) for elapsed in (0, 1)]
    cfg = RunConfig(targets=[Target(name="t", model="m", url="http://x")], metrics_max_series=1)
    over_limit = _host_snapshot(body, 0, cfg=cfg)["host"]
    assert "host_ram_available" in over_limit["truncated_families"]
    assert telemetry._derive_host([over_limit], True)["host_ram_used_bytes"]["value"] is None
    rows = telemetry._derive_host([snap["host"] for snap in snapshots], True)
    assert (rows["host_ram_total_bytes"]["value"], rows["host_ram_used_bytes"]["value"]) == (32 * GIB, 20 * GIB)
    summary = _summary(_telemetry(*snapshots))
    assert summary["ram"] == {"state": "not_measured",
                              "reason": "The host exporter returned no fresh matching RAM samples."}


@pytest.mark.realtime(reason="the host memory thread and telemetry sampling run in real time")
async def test_loopback_target_with_exporter_uses_the_exporter(monkeypatch, fake_client):
    """F5: an SSH-forwarded localhost endpoint reports its configured serving-host exporter."""
    from giraffe import clock, states
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(49 * GIB))
    monkeypatch.setattr(fake_client, "delay", .3)
    target = Target(name="service", model="m", url="http://localhost:1234",
                    host_metrics_url="http://gpu-host:9100/metrics")
    cfg = config(targets=[target], metrics_interval_seconds=.1)

    async def runtime(run, target, phase, *, force=False):
        return {"phase": phase, "collected_at": telemetry.stamp(), "elapsed_seconds": clock.monotonic() - run.start,
                "samples": [], "status": states.TELEMETRY_ENDPOINT_ABSENT, "reason": "absent", "attempted": True}

    async def host(run, target, phase):
        snapshot = _host_snapshot(_node_body(ram=(32 * GIB, 12 * GIB)), 0, phase=phase, cfg=cfg)["host"]
        return snapshot | {"elapsed_seconds": clock.monotonic() - run.start}
    monkeypatch.setattr(telemetry, "_scrape_runtime", runtime)
    monkeypatch.setattr(telemetry, "_scrape_host", host)
    report = await runner.run_suite(cfg)
    record = report.observations["targets"]["service"]["host_memory"]
    assert record["source"] == "node_exporter" and record["host"]["label"] == "gpu-node-1"
    assert record["ram"]["peak_used_bytes"] == 20 * GIB and record["ram"]["coverage_complete"]


def _saved_with_host_memory(root, name, record, *, latency=100):
    from giraffe.reporting import write_report
    from tests.test_web import config as web_config, report as web_report
    saved = web_report(RunConfig.model_validate(web_config(checks=["serving"], retention="all")))
    saved.run_id = name
    saved.requests = [saved.requests[0].model_copy(update={
        "id": f"{name}-{index}", "elapsed_ms": latency, "first_output_ms": latency / 2,
        "input_chars": 20, "requested_max_tokens": 32, "stream": True}) for index in range(8)]
    saved.observations["targets"] = {"local": {"host_memory": record}}
    write_report(saved, root / name)


def test_giraffe_compare_shows_host_memory_in_text_and_json(tmp_path, capsys):
    """F7: the standalone saved-run comparison includes host RAM and swap."""
    import json
    from giraffe.cli import main
    _saved_with_host_memory(tmp_path, "before", _record(22 * GIB, 2 * GIB))
    _saved_with_host_memory(tmp_path, "after", _record(18 * GIB, 2 * GIB), latency=200)
    args = [str(tmp_path / "after" / "report.json"), "--baseline", str(tmp_path / "before" / "report.json")]
    main(["compare", *args])
    text = capsys.readouterr().out
    assert "Host RAM used (host-wide, start → peak): baseline 21 GiB → 22 GiB of 64 GiB (+1 GiB), " in text
    assert "peak difference -4 GiB" in text and "Host swap used (host-wide, start → peak)" in text
    main(["compare", *args, "--output-format", "json"])
    result = json.loads(capsys.readouterr().out)
    metrics = result["host_memory"]["local"]["metrics"]
    assert metrics["ram"]["difference_bytes"] == -4 * GIB and metrics["swap"]["difference_bytes"] == 0


def test_extra_exempt_series_never_take_cpu_series_budget():
    """F8: nine series in each swap family before eight CPU counters, metrics_max_series=8."""
    cfg = RunConfig(targets=[Target(name="t", model="m", url="http://x")], metrics_max_series=8)
    swap = [f'node_memory_{name}_bytes{{device="{index}"}} {GIB}' for name in ("SwapTotal", "SwapFree") for index in range(9)]
    cpu = [f'node_cpu_seconds_total{{cpu="0",mode="{mode}"}} 10'
           for mode in ("idle", "iowait", "irq", "nice", "softirq", "steal", "system", "user")]
    parsed = telemetry.parse("\n".join(swap + cpu), cfg.targets[0], cfg, host=True)
    assert sum(s["family"] == "host_cpu_seconds" for s in parsed["samples"]) == 8
    assert "host_cpu_seconds" not in parsed["truncated_families"]
    assert {"host_swap_total", "host_swap_free"} <= set(parsed["truncated_families"])


def test_capacity_shown_is_the_one_at_the_peak():
    """F9: swap 8 GiB at the peak, resized to 4 GiB at the end -> "of 8 GiB", not the final capacity."""
    from giraffe.summary_text import host_memory_comparison_lines
    snapshots = [_host_snapshot(_node_body(swap=(total * GIB, free * GIB)), elapsed)
                 for elapsed, total, free in ((0, 8, 3), (5, 8, 1), (10, 4, 1))]
    record = _summary(_telemetry(*snapshots))
    lines = host_memory_comparison_lines(resources.host_memory_comparison(record, record))
    assert "current 5 GiB → 7 GiB of 8 GiB (+2 GiB), 3 readings" in lines[1]


def test_spans_intersect_only_when_requests_were_in_flight_together():
    assert resources.spans_intersect([[0, 1]], [[.5, 2]])
    assert not resources.spans_intersect([[0, 1]], [[1, 2]])  # B dispatched as A finished: sequential
    assert resources.spans_intersect([[0, None]], [[5, 6]])
    assert not resources.spans_intersect([[1, 1]], [[0, 2]])
    assert not resources.spans_intersect([[0, 2]], [[1, 1]])
    assert resources.spans_intersect([[0, 1], [3, 4]], [[1, 2], [3, None]])
    assert not resources.in_spans(2, [[0, 1], [3, None]])
    assert resources.in_spans(0, [[0, 1]]) and not resources.in_spans(1, [[0, 1]])


def test_sequential_target_never_inherits_the_next_targets_peak():
    """F2: A used 10 GiB in both runs; only B rose to 50 GiB. A delayed read during B is never A's."""
    spans = {"a": [(0, 1)], "b": [(1, 2)]}

    def records(b_used):
        tracker = _tracker(spans=spans, readings=[(.5, _reading(10 * GIB)), (1.05, _reading(b_used)),
                                                  (1.5, _reading(b_used))])
        records = [tracker.record(name) for name in ("a", "b")]
        for record in records:
            record["window"].update(requests=1, cut_requests=0, workload={"warm": 1})
        return records
    (base_a, base_b), (cur_a, cur_b) = records(10 * GIB), records(50 * GIB)
    assert resources.host_memory_comparison(cur_a, base_a)["metrics"]["ram"]["difference_bytes"] == 0
    assert resources.host_memory_comparison(cur_b, base_b)["metrics"]["ram"]["difference_bytes"] == 40 * GIB
    assert cur_a["ram"]["samples"] == 1 and cur_a["ram"]["coverage_complete"]


def test_tracker_never_inherits_a_peak_from_a_read_crossing_a_boundary():
    # A's second request and B both start during the read. Only C ran continuously.
    tracker = _tracker(spans={"a": [(0, 1), (1.1, 2)], "b": [(1, 2)], "c": [(0, 2)]},
                       local=("a", "b", "c"))
    tracker.readings = [(.5, .6, _ram(2)), (.9, 1.2, _ram(9)), (1.5, 2, _ram(3))]
    a, b, c = (tracker.record(name)["ram"] for name in ("a", "b", "c"))
    assert (a["samples"], a["attempted"], a["peak_used_bytes"]) == (2, 3, 3)
    assert not a["coverage_complete"]
    assert (b["samples"], b["attempted"], b["peak_used_bytes"]) == (1, 1, 3)
    assert b["coverage_complete"] and c["coverage_complete"] and c["peak_used_bytes"] == 9


def test_overlap_state_must_match_for_a_difference():
    row = resources.host_memory_comparison(_record(18 * GIB, overlapped=True), _record(21 * GIB))["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert row["reason"] == "Other targets ran during this target's requests in the current run"
    both = resources.host_memory_comparison(_record(18 * GIB, overlapped=True), _record(21 * GIB, overlapped=True))
    assert both["metrics"]["ram"]["difference_bytes"] == -3 * GIB
    assert both["metrics"]["ram"]["note"] == "Host-wide peaks include other targets that ran at the same time."


@pytest.mark.realtime(reason="the host memory thread reads in real time")
def test_thread_reads_only_while_local_requests_are_in_flight(monkeypatch):
    """Idle gaps are neither read nor due, so a load test with pauses keeps complete coverage."""
    import time
    reads = []
    monkeypatch.setattr(resources, "host_memory", lambda: reads.append(1) or _reading(20 * GIB))
    tracker = resources.HostMemoryTracker(["a"], resources.clock.monotonic(), interval=.02).start()
    try:
        time.sleep(.1)
        assert not reads  # nothing in flight
        for _ in range(3):
            tracker.request_started("a")
            time.sleep(.05)
            tracker.request_finished("a")
            time.sleep(.1)
        idle = len(reads)
        time.sleep(.1)
        assert len(reads) == idle
    finally:
        tracker.stop()
    record = tracker.record("a")
    assert len(tracker.spans["a"]) == 3
    assert record["ram"]["samples"] == record["ram"]["attempted"] >= 3
    assert record["ram"]["coverage_complete"]


@pytest.mark.realtime(reason="the host memory thread reads in real time")
async def test_thread_stop_counts_pending_attempt_and_drops_only_its_late_value(monkeypatch):
    import asyncio
    import threading
    import time
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return _reading(50 * GIB)

    monkeypatch.setattr(resources, "host_memory", slow)
    tracker = resources.HostMemoryTracker(["a"], resources.clock.monotonic(), interval=60)
    tracker.request_started("a")
    first = tracker.spans["a"][0][0]
    tracker.readings.append((first, first, _reading(10 * GIB)))
    tracker.start()
    try:
        assert await asyncio.to_thread(started.wait, 5)
        tracker.request_finished("a")
        began = time.monotonic()
        tracker.stop()
        assert time.monotonic() - began < .05
        ram = tracker.record("a")["ram"]
        assert (ram["samples"], ram["attempted"], ram["peak_used_bytes"]) == (1, 2, 10 * GIB)
        assert not ram["coverage_complete"]
        await asyncio.wait_for(tracker.close(timeout=.01), .5)
    finally:
        release.set()
        await tracker.close()
    assert tracker.record("a")["ram"] == ram


def test_each_sides_own_not_measured_reason_is_shown():
    """F1: the identity change (or any other cause) is visible in the comparison, not a bare 'not measured'."""
    from giraffe.summary_text import host_memory_comparison_lines
    baseline = _summary(_scrapes((0, 22, "a"), (1, 20, "a")))
    current = _summary(_scrapes((0, 22, "a"), (1, 12, "b")))
    lines = host_memory_comparison_lines(resources.host_memory_comparison(current, baseline))
    assert "comparison unavailable: not measured in the current run: host identity changed between scrapes" in lines[0]
    remote = resources.not_measured_host_memory("Remote target without a host exporter.")
    idle = resources.not_measured_host_memory("No requests were sent for this target.")
    assert resources.host_memory_comparison(remote, idle)["metrics"]["ram"]["reason"] == (
        "Not measured in either run (baseline: no requests were sent for this target; "
        "current: remote target without a host exporter)")


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_target_absent_from_the_baseline_is_named_as_such(monkeypatch, fake_client):
    """F2: a target added in the current run is absent from the baseline, not 'saved before'."""
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(20 * GIB))
    one = [Target(name="a", model="m", url="http://localhost:1234")]
    baseline = await runner.run_suite(config(targets=one))
    current = await runner.run_suite(config(targets=one + [Target(name="b", model="m", url="http://localhost:1235")]))
    entry = next(row for row in compare_baseline(current, baseline).baseline["targets"] if row["target"] == "b")
    assert {row["reason"] for row in entry["host_memory"]["metrics"].values()} == {
        "Target is absent from the baseline run"}


def test_one_reading_is_singular():
    """F3: "1 reading", in the CLI lines (the run view shares the wording; see test_ui_report_additions)."""
    from giraffe.summary_text import host_memory_comparison_lines
    record = _summary(_scrapes((0, 22, "n")))
    lines = host_memory_comparison_lines(resources.host_memory_comparison(record, record))
    assert lines[0].count(", 1 reading") == 2
    assert "1 readings" not in lines[0]


async def _two_runs(monkeypatch, **settings):
    used = {"value": 30 * GIB}
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(used["value"]))
    baseline = await runner.run_suite(config(**settings))
    used["value"] = 20 * GIB
    current = await runner.run_suite(config(**settings))
    return current, baseline


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_skipped_coverage_in_complete_runs_keeps_the_peak_difference(monkeypatch, fake_client):
    """E2' (a): prefix prompts over context_limit=512 are skipped, not stopped; the runs still compare."""
    current, baseline = await _two_runs(monkeypatch, checks=["access", "serving", "prefix"], samples=3,
                                        max_duration_seconds=20)
    assert current.observations["targets"]["service"]["host_memory"]["window"]["cut_requests"] == 0
    row = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert row["difference_bytes"] == -10 * GIB


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_equal_request_budget_below_the_plan_keeps_the_peak_difference(monkeypatch, fake_client):
    """E2' (b): the same --max-requests below the plan sends the same work; it is not a stop."""
    current, baseline = await _two_runs(monkeypatch, samples=8, max_requests=3)
    assert current.observations["stop_cause"]["kind"] == "request_budget"
    row = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert row["difference_bytes"] == -10 * GIB


# Round-3 owner scenarios on PR 312 (F2-F9) and the agreed plan's added cases.


def _ram_row(current, baseline, name="service"):
    entry = next(row for row in compare_baseline(current, baseline).baseline["targets"] if row["target"] == name)
    return entry["host_memory"]["metrics"]["ram"]


def _stop_on(monkeypatch, fake_client, state, when):
    """Set ``state["stop"]`` when ``when(n, spec)`` holds as the n-th request starts; host RAM is 30 GiB, 20 GiB after
    ``state["current"]``."""
    original = fake_client.execute

    async def execute(self, spec, **kwargs):
        state["n"] += 1
        if state.get("stop") is not None and when(state["n"], spec):
            state["stop"].set()
        return await original(self, spec, **kwargs)
    monkeypatch.setattr(fake_client, "execute", execute)
    monkeypatch.setattr(resources, "host_memory", lambda: _reading((20 if state.get("stop") else 30) * GIB))


async def _baseline_then_stopped(monkeypatch, fake_client, when, state=None, **settings):
    """A full baseline, then a run stopped when ``when(n, spec)`` holds; ``state["total"]`` is the baseline count."""
    import asyncio
    state = {} if state is None else state
    state["n"] = 0
    _stop_on(monkeypatch, fake_client, state, when)
    baseline = await runner.run_suite(config(**settings))
    state.update(total=state["n"], n=0, stop=asyncio.Event())
    current = await runner.run_suite(config(**settings), stop_event=state["stop"])
    return current, baseline, state["total"]


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_stop_during_request_2_of_9_withholds_the_difference(monkeypatch, fake_client):
    """Cancel while the second request is still running."""
    monkeypatch.setattr(fake_client, "delay", .15)  # longer than the 50 ms stop monitor interval
    current, baseline, _ = await _baseline_then_stopped(monkeypatch, fake_client, lambda n, spec: n == 2,
                                                        samples=8, concurrency=1)
    row = _ram_row(current, baseline)
    assert row["difference_bytes"] is None and row["current"] is not None
    assert row["reason"] == "The current run stopped while this target's requests were in flight."
    assert baseline.observations["targets"]["service"]["host_memory"]["window"]["requests"] == 9
    assert current.observations["targets"]["service"]["host_memory"]["window"]["cut_requests"] == 1


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_unequal_request_budgets_withhold_the_difference(monkeypatch, fake_client):
    """F5b: --max-requests 3 against --max-requests 5 covers different portions of the workload."""
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(30 * GIB))
    baseline = await runner.run_suite(config(samples=8, max_requests=3))
    current = await runner.run_suite(config(samples=8, max_requests=5))
    row = _ram_row(current, baseline)
    assert row["difference_bytes"] is None
    assert row["reason"] == ("The runs covered different portions of this target's workload "
                             "(baseline 3 requests, current 5).")


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_stop_during_final_telemetry_after_all_requests_keeps_the_difference(monkeypatch, fake_client):
    """F5c: every request completed; a stop during the end-of-target scrape is not an early stop."""
    import asyncio
    state = {"stop": None}
    monkeypatch.setattr(resources, "host_memory", lambda: _reading((20 if state["stop"] else 30) * GIB))
    original = runner._metrics

    async def metrics(run, target, phase):
        if phase == "end" and state["stop"] is not None:
            state["stop"].set()
            await asyncio.sleep(.2)  # the run monitor latches the user stop
        return await original(run, target, phase)
    monkeypatch.setattr(runner, "_metrics", metrics)
    baseline = await runner.run_suite(config(samples=4))
    state["stop"] = asyncio.Event()
    current = await runner.run_suite(config(samples=4), stop_event=state["stop"])
    assert current.observations["stop_cause"]["kind"] == "user"
    assert _ram_row(current, baseline)["difference_bytes"] == -10 * GIB


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_stop_while_the_last_3_correctness_requests_run_withholds_the_difference(monkeypatch, fake_client):
    """Every request was sent (nothing unsent), but the stop cancelled the ones in flight."""
    monkeypatch.setattr(fake_client, "delay", .2)
    state = {}
    current, baseline, total = await _baseline_then_stopped(
        monkeypatch, fake_client, lambda n, spec: n == state["total"], state, checks=["correctness"], concurrency=4)
    row = _ram_row(current, baseline)
    assert row["difference_bytes"] is None
    assert row["reason"] == "The current run stopped while this target's requests were in flight."
    window = current.observations["targets"]["service"]["host_memory"]["window"]
    assert window["requests"] == total and window["cut_requests"] >= 3


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_stop_during_a_load_window_withholds_the_difference(monkeypatch, fake_client):
    import asyncio
    from tests.test_runner import load_config
    state = {"n": 0}
    _stop_on(monkeypatch, fake_client, state, lambda n, spec: n == 5)
    baseline = await runner.run_suite(load_config(rate=40, duration=.5))
    state.update(n=0, stop=asyncio.Event())
    current = await runner.run_suite(load_config(rate=40, duration=.5), stop_event=state["stop"])
    row = _ram_row(current, baseline)
    assert row["difference_bytes"] is None
    assert row["reason"].startswith(("The current run stopped while", "The runs covered different portions"))


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_equal_budget_load_and_time_limited_sustained_runs_keep_the_difference(monkeypatch, fake_client):
    from tests.test_runner import load_config
    used = {"value": 30 * GIB}
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(used["value"]))
    settings = dict(rate=40, duration=.1, checks=["load", "recovery"], max_requests=60)
    baseline = await runner.run_suite(load_config(**settings))
    used["value"] = 20 * GIB
    current = await runner.run_suite(load_config(**settings))
    assert _ram_row(current, baseline)["difference_bytes"] == -10 * GIB


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_intentional_cancellations_keep_the_difference(monkeypatch, fake_client):
    """The cancellation check cancels requests on purpose; that is not a stop."""
    current, baseline = await _two_runs(monkeypatch, checks=["cancellation"])
    assert current.observations["targets"]["service"]["host_memory"]["window"]["cut_requests"] == 0
    assert _ram_row(current, baseline)["difference_bytes"] == -10 * GIB


def _deferred_gateway_probes(monkeypatch, state, count=3):
    """Deferred gateway access probes for every target, after all main phases; host RAM is 24 GiB while they run.
"""
    from giraffe import gateway_access, gateway_schedule
    from giraffe.fixtures import builtin_fixtures
    monkeypatch.setattr(gateway_schedule, "defer_gateway_access", lambda config: True)
    monkeypatch.setattr(gateway_access, "configured_probe_count", lambda config, target: count)

    async def execute(run, target, client):
        state["deferred"] = True
        await run.group(target, client, builtin_fixtures(run.config)["short"], "gateway_access", count=count,
                        checks=["gateway_access"])
    monkeypatch.setattr(gateway_access, "execute", execute)


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_local_sampling_includes_deferred_gateway_requests(monkeypatch, fake_client):
    state = {"deferred": False, "used": 10 * GIB}
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(24 * GIB if state["deferred"] else state["used"]))
    _deferred_gateway_probes(monkeypatch, state)
    baseline = await runner.run_suite(config(samples=3))
    state.update(deferred=False, used=20 * GIB)
    current = await runner.run_suite(config(samples=3))
    row = _ram_row(current, baseline)
    assert row["baseline"]["peak_used_bytes"] == row["current"]["peak_used_bytes"] == 24 * GIB
    assert row["difference_bytes"] == 0


@pytest.mark.realtime(reason="exporter scrapes stop before deferred gateway probes")
async def test_remote_deferred_requests_after_exporter_stop_preclude_peak_difference(monkeypatch, fake_client):
    from giraffe.summary_text import host_memory_comparison_lines
    state = {"deferred": False}
    _deferred_gateway_probes(monkeypatch, state)
    monkeypatch.setattr(fake_client, "delay", .13)
    target = Target(name="service", model="m", url="http://remote:8000", host_metrics_url="http://gpu-node:9100/metrics")
    cfg = config(targets=[target], samples=2, metrics_interval_seconds=.1)
    _exporter(monkeypatch, cfg, used=20)
    baseline = await runner.run_suite(cfg)
    assert state["deferred"]
    state["deferred"] = False
    _exporter(monkeypatch, cfg, used=10)
    current = await runner.run_suite(cfg)
    assert state["deferred"]
    comparison = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]
    ram = comparison["metrics"]["ram"]
    assert ram["baseline"]["peak_used_bytes"] == 20 * GIB
    assert ram["current"]["peak_used_bytes"] == 10 * GIB
    for row in comparison["metrics"].values():
        assert not row["current"]["coverage_complete"]
        assert row["difference_bytes"] is None
        assert "after host sampling stopped" in row["reason"]
    assert "after host sampling stopped" in host_memory_comparison_lines(comparison)[0]


def test_saved_reading_without_capacity_at_peak_keeps_other_metric_available():
    from giraffe.summary_text import host_memory_comparison_lines
    baseline = _record(20 * GIB, 2 * GIB)
    baseline["ram"]["total_bytes"] = baseline["ram"].pop("peak_total_bytes")
    baseline["ram"]["total_changed"] = True
    comparison = resources.host_memory_comparison(_record(17 * GIB, 3 * GIB), baseline)
    assert "comparison unavailable" in host_memory_comparison_lines(comparison)[0]
    assert comparison["metrics"]["swap"]["difference_bytes"] == GIB


@pytest.mark.realtime(reason="the real runner and RSS sampler continue after host reader startup fails")
async def test_local_reader_thread_unavailable_does_not_abort_requests(monkeypatch, fake_client):
    import threading
    start = threading.Thread.start

    def limited(self):
        if self.name == "giraffe-host-memory":
            raise RuntimeError("can't start new thread")
        return start(self)

    monkeypatch.setattr(threading.Thread, "start", limited)
    report = await runner.run_suite(config())
    assert report.overall == "pass"
    ram = report.observations["targets"]["service"]["host_memory"]["ram"]
    assert ram == {"state": "not_measured", "reason": "The local host memory reader could not start."}


def test_saved_early_stop_still_precludes_a_difference():
    old = _record(20 * GIB)
    old["window"]["stopped_early"] = True
    assert resources.host_memory_comparison(old, old)["metrics"]["ram"]["difference_bytes"] is None


@pytest.mark.parametrize("both_missing", [False, True])
def test_saved_readings_without_request_coverage_withhold_difference(both_missing):
    old = _record(20 * GIB)
    del old["window"]["workload"], old["window"]["requests"]
    current = old if both_missing else _record(18 * GIB)
    row = resources.host_memory_comparison(current, old)["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert "lacks request coverage" in row["reason"]


def test_timed_windows_compare_request_counts_only_when_shortened():
    def work(sent, cut):
        return _host_workload({"conditions": [
            {"condition": {"id": "load"}, "sent": sent, "planned_kind": "duration",
             "load_point_result": {"configured_window_seconds": 5, "cut_short": cut}}]}, config(), {"load": sent})
    assert work(3, False) == work(5, False)
    assert work(3, True) != work(5, True)
    assert work(3, True) != work(3, False)


@pytest.mark.parametrize("scenario", ["sustained", "multi_user_2_measurement"])
def test_other_timed_workloads_must_match_configured_duration(scenario):
    def work(seconds):
        window = {"id": "multi_user_2_measurement", "planned_duration_seconds": seconds, "cut_short": False}
        row = {"condition": {"id": scenario}, "sent": 5, "planned_kind": "upper_bound", "planned": None}
        return _host_workload({"conditions": [row], "multi_user": {"windows": [window]}},
                                     config(sustained_seconds=seconds), {scenario: 5})
    assert work(1) != work(2)


@pytest.mark.parametrize(("budget", "expected_requests"), [
    ({"allowance_exhausted": True}, 4),
    ({"allowance_exhausted": False}, None),
    ({}, 4),
], ids=["refill_refused", "window_elapsed", "unfinished"])
def test_sustained_budget_uses_recorded_refill_decision_and_actual_sends(budget, expected_requests):
    row = {"condition": {"id": "sustained"}, "sent": 5, "planned_kind": "upper_bound", "planned": 5}
    workload = _host_workload({"conditions": [row], "sustained_budget": budget},
                              config(sustained_seconds=2), {"sustained": 4})
    assert workload == {"sustained": {"duration_seconds": 2, "requests": expected_requests}}


@pytest.mark.realtime(reason="load arrivals and host sampler run in real time")
async def test_different_configured_load_windows_withhold_difference(monkeypatch, fake_client):
    from tests.test_runner import load_config
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(30 * GIB))
    baseline = await runner.run_suite(load_config(rate=5, duration=1))
    current = await runner.run_suite(load_config(rate=5, duration=2))
    row = _ram_row(current, baseline)
    assert row["current"]["coverage_complete"] and row["baseline"]["coverage_complete"]
    assert row["difference_bytes"] is None
    assert "different portions" in row["reason"]


@pytest.mark.realtime(reason="load arrivals and host sampler run in real time")
async def test_unequal_load_budgets_withhold_difference(monkeypatch, fake_client):
    from tests.test_runner import load_config
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(30 * GIB))
    baseline = await runner.run_suite(load_config(rate=40, duration=1, max_requests=3))
    current = await runner.run_suite(load_config(rate=40, duration=1, max_requests=5))
    row = _ram_row(current, baseline)
    assert row["difference_bytes"] is None
    assert "different portions" in row["reason"]


def _exporter(monkeypatch, cfg, nodename="gpu-node-1", *, used=20):
    """Fake runtime and node_exporter scrapes with configurable host memory."""
    from giraffe import clock, states

    async def runtime(run, target, phase, *, force=False):
        return {"phase": phase, "collected_at": telemetry.stamp(), "elapsed_seconds": clock.monotonic() - run.start,
                "samples": [], "status": states.TELEMETRY_ENDPOINT_ABSENT, "reason": "absent", "attempted": True}

    async def host(run, target, phase):
        started = clock.monotonic() - run.start
        snapshot = _host_snapshot(_node_body(ram=(32 * GIB, (32 - used) * GIB), nodename=nodename), 0, phase=phase, cfg=cfg)["host"]
        return snapshot | {"elapsed_seconds": started}
    monkeypatch.setattr(telemetry, "_scrape_runtime", runtime)
    monkeypatch.setattr(telemetry, "_scrape_host", host)


@pytest.mark.realtime(reason="telemetry sampling runs in real time")
@pytest.mark.parametrize("alias", ["gpu-node", "localhost"])
async def test_exporter_url_aliases_of_one_node_are_one_host_for_overlap(monkeypatch, fake_client, alias):
    """F6: a DNS name and an IP alias report the same node; concurrent requests in the current run only are overlap."""
    monkeypatch.setattr(fake_client, "delay", .3)
    targets = [Target(name="a", model="m", url="http://10.0.0.7:8000", host_metrics_url=f"http://{alias}:9100/metrics"),
               Target(name="b", model="m", url="http://10.0.0.7:8001", host_metrics_url="http://10.0.0.7:9100/metrics")]
    sequential = config(targets=targets, metrics_interval_seconds=.1)
    _exporter(monkeypatch, sequential)
    baseline = await runner.run_suite(sequential)
    current = await runner.run_suite(config(targets=targets, metrics_interval_seconds=.1, overlap_models=True))
    for name in ("a", "b"):
        row = _ram_row(current, baseline, name)
        assert row["difference_bytes"] is None
        assert row["reason"] == "Other targets ran during this target's requests in the current run"
        assert "overlapping_targets" not in baseline.observations["targets"][name]["host_memory"]["window"]
        assert current.observations["targets"][name]["host_memory"]["window"]["overlapping_targets"] is True


@pytest.mark.realtime(reason="telemetry sampling runs in real time")
async def test_peer_with_only_uname_still_contributes_overlap(monkeypatch, fake_client):
    monkeypatch.setattr(fake_client, "delay", .16)
    targets = [Target(name="a", model="m", url="http://10.0.0.7:8000", host_metrics_url="http://gpu-node:9100/metrics"),
               Target(name="b", model="m", url="http://10.0.0.7:8001", host_metrics_url="http://10.0.0.7:9100/metrics")]
    cfg = config(targets=targets, metrics_interval_seconds=.1)
    _exporter(monkeypatch, cfg)
    host = telemetry._scrape_host

    async def scrape(run, target, phase):
        if target.name == "b":
            return _host_snapshot('node_uname_info{nodename="gpu-node-1"} 1', 0, cfg=cfg)["host"]
        return await host(run, target, phase)

    monkeypatch.setattr(telemetry, "_scrape_host", scrape)
    baseline = await runner.run_suite(cfg)
    current = await runner.run_suite(config(targets=targets, metrics_interval_seconds=.1, overlap_models=True))
    row = _ram_row(current, baseline, "a")
    assert row["difference_bytes"] is None
    assert "Other targets ran" in row["reason"]
    assert _ram_row(current, baseline, "b")["current"] is None


@pytest.mark.realtime(reason="telemetry sampling runs in real time")
@pytest.mark.parametrize("blocked", ["host", "runtime"])
async def test_teardown_accounts_for_inflight_exporter_work(monkeypatch, fake_client, blocked):
    """A blocked runtime cannot discard a completed host read. A blocked host counts as missing."""
    import asyncio
    target = Target(name="service", model="m", url="http://10.0.0.7:8000", host_metrics_url="http://gpu-node:9100/metrics")
    cfg = config(targets=[target], metrics_interval_seconds=.1)
    _exporter(monkeypatch, cfg)
    active = asyncio.Event()
    started = asyncio.Event()
    cancelled = asyncio.Event()
    attempts = 0
    original = getattr(telemetry, "_scrape_" + blocked)

    async def delayed(run, target, phase, **kwargs):
        nonlocal attempts
        if active.is_set() and phase != "end":
            attempts += 1
        if attempts == 2 and phase != "end":
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return await original(run, target, phase, **kwargs)

    execute = fake_client.execute

    async def hold_request(self, spec, **kwargs):
        active.set()
        await asyncio.wait_for(started.wait(), 2)
        return await execute(self, spec, **kwargs)

    monkeypatch.setattr(telemetry, "_scrape_" + blocked, delayed)
    monkeypatch.setattr(fake_client, "execute", hold_request)
    report = await asyncio.wait_for(runner.run_suite(cfg), 5)
    assert cancelled.is_set()
    observation = report.observations["targets"]["service"]
    ram = observation["host_memory"]["ram"]
    if blocked == "host":
        assert ram["samples"] >= 1
        assert ram["attempted"] == ram["samples"] + 1
        assert ram["coverage_complete"] is False
    else:
        assert ram["samples"] >= 2
        assert ram["peak_used_bytes"] == 20 * GIB and ram["coverage_complete"]


@pytest.mark.realtime(reason="telemetry sampling runs in real time")
async def test_teardown_does_not_wait_for_a_long_scrape_interval(monkeypatch, fake_client):
    import time
    target = Target(name="service", model="m", url="http://10.0.0.7:8000", host_metrics_url="http://gpu-node:9100/metrics")
    cfg = config(targets=[target], metrics_interval_seconds=60)
    _exporter(monkeypatch, cfg)
    began = time.monotonic()
    report = await runner.run_suite(cfg)
    assert time.monotonic() - began < 10
    assert report.observations["targets"]["service"]["serving_telemetry"]["host_sampling_stopped_at"] < 10


@pytest.mark.realtime(reason="measures event-loop stalls while the host memory thread reads in real time")
async def test_sampler_shutdown_never_blocks_the_event_loop(monkeypatch, fake_client):
    """F9: a 300 ms host read must not stall an unrelated 10 ms heartbeat at run end."""
    import asyncio
    import time

    def slow_read():
        time.sleep(.3)
        return _reading(20 * GIB)
    monkeypatch.setattr(resources, "host_memory", slow_read)
    gaps, done = [], asyncio.Event()

    async def heartbeat():
        last = time.monotonic()
        while not done.is_set():
            await asyncio.sleep(.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now
    beat = asyncio.create_task(heartbeat())
    try:
        await runner.run_suite(config(samples=4))
    finally:
        done.set()
        await beat
    assert max(gaps) < .15, max(gaps)
