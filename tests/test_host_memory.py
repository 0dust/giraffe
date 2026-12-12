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


def _tracker(local=("a", "b"), groups=None, in_flight=None, **kwargs):
    counts = in_flight if in_flight is not None else {}
    return resources.HostMemoryTracker(groups or {name: "local" for name in local}, local,
                                       lambda name: counts.get(name, 0), **kwargs), counts


def test_tracker_window_keeps_peak_capacity_and_coverage():
    tracker, _ = _tracker()
    window = tracker.windows["a"]
    window.add({"ram": {"total_bytes": 10, "used_bytes": 4, "definition": "d"}, "swap": None}, "t0", 0.0)
    window.add({"ram": {"total_bytes": 12, "used_bytes": 7, "definition": "d"}, "swap": None}, "t1", 1.0)
    window.add({"ram": {"total_bytes": 9, "used_bytes": 5, "definition": "d"}, "swap": None}, "t2", 2.0)
    record = tracker.record("a")
    assert record["ram"] == {"definition": "d", "unit": "bytes", "start_used_bytes": 4, "peak_used_bytes": 7,
                             "peak_total_bytes": 12, "end_used_bytes": 5, "samples": 3, "attempted": 3,
                             "coverage_complete": True}
    assert record["swap"]["state"] == "not_measured"
    assert record["window"]["elapsed_seconds"] == 2.0
    assert tracker.record("b")["ram"] == {"state": "not_measured",
                                          "reason": "No reading was taken during this target's requests."}
    window.add({"ram": None, "swap": None}, "t3", 3.0)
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
    assert sum(s["family"] == "host_ram_total" for s in parsed["samples"]) == 1
    assert "host_ram_total" in parsed["truncated_families"]


def test_exporter_summary_start_peak_end_over_fresh_scrapes():
    snapshots = [_host_snapshot(_node_body(ram=(32 * GIB, avail), swap=(4 * GIB, free)), elapsed)
                 for elapsed, avail, free in ((0, 22 * GIB, 4 * GIB), (5, 10 * GIB, 2 * GIB), (10, 14 * GIB, 3 * GIB))]
    summary = telemetry.host_memory_from_snapshots({"snapshots": snapshots})
    assert summary["source"] == "node_exporter" and summary["host"]["label"] == "gpu-node-1"
    assert summary["window"]["interval_seconds"] == 5.0 and summary["window"]["elapsed_seconds"] == 10
    assert summary["ram"] == {"definition": "linux-memtotal-minus-memavailable", "unit": "bytes",
                              "start_used_bytes": 10 * GIB, "peak_used_bytes": 22 * GIB, "peak_total_bytes": 32 * GIB,
                              "end_used_bytes": 18 * GIB, "samples": 3, "attempted": 3, "coverage_complete": True}
    assert (summary["swap"]["start_used_bytes"], summary["swap"]["peak_used_bytes"]) == (0, 2 * GIB)


def _record(ram_peak, swap_peak=None, *, definition="macos-app-wired-compressed", source="giraffe-local-sampler",
            label="Machine running Giraffe", interval=1.0, total=64 * GIB, samples=9, attempted=9, overlapped=False):
    def metric(peak, definition):
        return {"definition": definition, "unit": "bytes", "start_used_bytes": peak - GIB, "peak_used_bytes": peak,
                "peak_total_bytes": total, "end_used_bytes": peak, "samples": samples, "attempted": attempted,
                "coverage_complete": samples == attempted}
    return {"scope": "host-wide", "source": source, "host": {"label": label, "os": "macOS"},
            "window": {"definition": "this target's requests", "interval_seconds": interval,
                       **({"overlapping_targets": True} if overlapped else {})},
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
    assert independent["metrics"]["swap"]["reason"] == "Not measured in the current run: x"
    old = resources.host_memory_comparison(_record(18 * GIB, GIB), None)
    assert {row["reason"] for row in old["metrics"].values()} == {
        "Baseline run was saved before host memory was recorded; rerun it."}
    assert resources.host_memory_comparison(None, _record(18 * GIB))["metrics"]["ram"]["reason"] == (
        "Current run was saved before host memory was recorded; rerun it.")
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
    # Request starts and finishes wake the reader, so a run shorter than the interval still has readings.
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


def _scrapes(*rows, phase="short"):
    """rows: (elapsed, available GiB, nodename) or None for a failed scrape."""
    snapshots = []
    for index, row in enumerate(rows):
        if row is None:
            snapshots.append({"phase": phase, "elapsed_seconds": index,
                              "host": {"phase": phase, "status": "connection_failure", "samples": []}})
            continue
        elapsed, available, node = row
        snapshots.append(_host_snapshot(_node_body(ram=(32 * GIB, available * GIB), nodename=node), elapsed, phase=phase))
    return {"snapshots": snapshots}


def test_failed_in_window_scrapes_make_coverage_incomplete():
    """F3: baseline 3 of 3 scrapes, current 1 of 3 -> no peak difference."""
    baseline = telemetry.host_memory_from_snapshots(_scrapes((0, 10, "n"), (5, 12, "n"), (10, 14, "n")))
    current = telemetry.host_memory_from_snapshots(_scrapes((0, 22, "n"), None, None))
    row = resources.host_memory_comparison(current, baseline)["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert row["reason"] == "Incomplete coverage (baseline 3 of 3, current 1 of 3 readings)"
    assert baseline["ram"]["coverage_complete"] and not current["ram"]["coverage_complete"]


def test_exporter_host_identity_must_stay_the_same():
    """F4: node A then node B is not a growth of 10 GiB."""
    summary = telemetry.host_memory_from_snapshots(_scrapes((0, 22, "node-a"), (5, 12, "node-b")))
    assert summary["ram"] == {"state": "not_measured", "reason": "Host identity changed between scrapes."}
    mixed = _host_snapshot(_node_body() + '\nnode_uname_info{nodename="node-b",sysname="Linux"} 1', 0)
    assert "host_identity" in mixed["host"]["truncated_families"]
    one_good = _scrapes((0, 22, "node-a"))
    one_good["snapshots"].append(mixed)
    partial = telemetry.host_memory_from_snapshots(one_good)
    assert (partial["ram"]["samples"], partial["ram"]["attempted"], partial["ram"]["coverage_complete"]) == (1, 2, False)


def test_only_scrapes_while_requests_ran_count_and_stopped_scrapes_are_ignored():
    """S3: start/end/idle scrapes are outside; gateway deferred phases are inside; run-stopped is ignored."""
    data = _scrapes((0, 2, "n"))
    data["snapshots"][0]["phase"] = "start"
    for elapsed, phase, available in ((1, "short", 20), (2, "between phases", 1), (3, "gateway_access", 18),
                                      (4, "end", 1), (5, "short", 0)):
        data["snapshots"].append(_host_snapshot(_node_body(ram=(32 * GIB, available * GIB), nodename="n"), elapsed, phase=phase))
    data["snapshots"][-1]["host"] = {"phase": "short", "status": "run_stopped", "samples": []}
    summary = telemetry.host_memory_from_snapshots(data)
    assert (summary["ram"]["start_used_bytes"], summary["ram"]["peak_used_bytes"]) == (12 * GIB, 14 * GIB)
    assert summary["ram"]["coverage_complete"] and summary["ram"]["samples"] == 2
    none = telemetry.host_memory_from_snapshots({"snapshots": data["snapshots"][:1]})
    assert none["ram"]["reason"] == "No host scrape ran while this target's requests were in flight."


def _capped(data, *, requests, in_flight=0):
    return data | {"sample_limit_reached": True, "requests_at_sample_limit": requests,
                   "in_flight_at_sample_limit": in_flight}


def test_sample_cap_inside_the_window_is_incomplete_with_the_remedy():
    """E1: a cap hit while requests ran, or before later requests, voids the window; after the last request it does not."""
    capped = _capped(_scrapes((0, 10, "n"), (12, 12, "n")), requests=4, in_flight=1)
    summary = telemetry.host_memory_from_snapshots(capped, 4)
    assert not summary["ram"]["coverage_complete"]
    complete = telemetry.host_memory_from_snapshots(_scrapes((0, 10, "n"), (12, 12, "n")))
    row = resources.host_memory_comparison(summary, complete)["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert row["reason"] == ("Incomplete coverage in the current run: sample limit reached after 12 s; "
                             "raise metrics_max_samples or metrics_interval_seconds.")
    after = _capped(_scrapes((0, 10, "n"), (12, 12, "n")), requests=4)
    after["snapshots"].append(_host_snapshot(_node_body(), 13, phase="between phases"))
    assert telemetry.host_memory_from_snapshots(after, 4)["ram"]["coverage_complete"]


def test_sample_cap_in_an_idle_gap_before_more_requests_is_incomplete():
    """E1 (reviewer repro): the cap lands on a "between phases" scrape, then the target sends more requests."""
    data = _capped(_scrapes((0, 22, "n")), requests=3)
    data["snapshots"].append(_host_snapshot(_node_body(ram=(32 * GIB, 22 * GIB), nodename="n"), 1, phase="between phases"))
    current = telemetry.host_memory_from_snapshots(data, 9)
    baseline = telemetry.host_memory_from_snapshots(_scrapes((0, 22, "n"), (1, 2, "n")), 9)
    row = resources.host_memory_comparison(current, baseline)["metrics"]["ram"]
    assert row["difference_bytes"] is None and "sample limit reached" in row["reason"]
    assert "metrics_max_samples" in row["reason"]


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
    record = telemetry.host_memory_from_snapshots({"snapshots": snapshots})
    lines = host_memory_comparison_lines(resources.host_memory_comparison(record, record))
    assert "current 5 GiB → 7 GiB of 8 GiB (+2 GiB)" in lines[1]


def test_overlap_comes_from_concurrent_dispatch_in_one_host_group():
    """S4: only a start while another target of the same host has requests in flight is overlap."""
    groups = {"a": "local", "b": "local", "x": "http://gpu:9100/metrics", "y": "http://gpu:9100/metrics", "z": "other"}
    tracker, counts = _tracker(local=("a", "b"), groups=groups)
    counts.update(a=1)
    tracker.request_started("a")
    tracker.request_finished("a")
    counts.clear()
    tracker.request_started("b")  # sequential: a finished before b dispatched, even within 0.2 s
    counts.update(x=1, z=1)
    tracker.request_started("y")  # shares x's exporter
    assert tracker.overlapped == {"x", "y"}
    counts.update(a=1)
    tracker.request_started("b")
    assert tracker.overlapped == {"a", "b", "x", "y"}


def test_overlap_state_must_match_for_a_difference():
    row = resources.host_memory_comparison(_record(18 * GIB, overlapped=True), _record(21 * GIB))["metrics"]["ram"]
    assert row["difference_bytes"] is None
    assert row["reason"] == "Other targets ran during this target's requests in the current run"
    both = resources.host_memory_comparison(_record(18 * GIB, overlapped=True), _record(21 * GIB, overlapped=True))
    assert both["metrics"]["ram"]["difference_bytes"] == -3 * GIB


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
def test_thread_credits_only_activity_and_survives_idle_gaps(monkeypatch):
    """S2: idle gaps are not attempted readings, so a load test with pauses keeps complete coverage."""
    import time
    reads = []
    monkeypatch.setattr(resources, "host_memory", lambda: reads.append(1) or _reading(20 * GIB))
    tracker, counts = _tracker(local=("a",), interval=.02, min_spacing=.01)
    tracker.start()
    try:
        time.sleep(.1)
        assert not reads  # nothing in flight, nothing flagged
        for _ in range(3):
            counts["a"] = 1
            tracker.request_started("a")
            time.sleep(.05)
            counts["a"] = 0
            tracker.request_finished("a")
            time.sleep(.1)
        idle = len(reads)
        time.sleep(.1)
        assert len(reads) == idle
    finally:
        tracker.stop()
    record = tracker.record("a")
    assert record["ram"]["samples"] == record["ram"]["attempted"] == len(reads) >= 3
    assert record["ram"]["coverage_complete"]


def test_stop_takes_the_last_reading_woken_by_a_final_finish(monkeypatch):
    monkeypatch.setattr(resources, "host_memory", lambda: _reading(20 * GIB))
    tracker, _ = _tracker(local=("a",), interval=60)
    tracker.start()
    tracker.request_finished("a")
    tracker.stop()
    assert tracker.record("a")["ram"]["samples"] == 1


# Code-review round 1 addendum (E2, F1-F3).


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_run_stopped_before_the_targets_requests_finished_has_no_peak_difference(monkeypatch, fake_client):
    """E2: a user stop after 3 of 9 requests is not compared with a full baseline."""
    import asyncio
    state = {"n": 0, "stop": None}
    original = fake_client.execute

    async def execute(self, spec, **kwargs):
        state["n"] += 1
        if state["stop"] is not None and state["n"] >= 3:
            state["stop"].set()
        return await original(self, spec, **kwargs)
    monkeypatch.setattr(fake_client, "execute", execute)
    monkeypatch.setattr(resources, "host_memory", lambda: _reading((10 + min(state["n"], 20)) * GIB))
    baseline = await runner.run_suite(config(samples=8, concurrency=1))
    state["n"], state["stop"] = 0, asyncio.Event()
    current = await runner.run_suite(config(samples=8, concurrency=1), stop_event=state["stop"])
    assert current.observations["targets"]["service"]["host_memory"]["window"]["stopped_early"]
    assert "stopped_early" not in baseline.observations["targets"]["service"]["host_memory"]["window"]
    row = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert row["difference_bytes"] is None and row["current"] is not None
    assert row["reason"] == "The current run stopped before this target's requests finished."


def test_each_sides_own_not_measured_reason_is_shown():
    """F1: the identity change (or any other cause) is visible in the comparison, not a bare 'not measured'."""
    from giraffe.summary_text import host_memory_comparison_lines
    baseline = telemetry.host_memory_from_snapshots(_scrapes((0, 22, "a"), (1, 20, "a")))
    current = telemetry.host_memory_from_snapshots(_scrapes((0, 22, "a"), (1, 12, "b")))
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
    record = telemetry.host_memory_from_snapshots(_scrapes((0, 22, "n")))
    assert host_memory_comparison_lines(resources.host_memory_comparison(record, record))[-1].endswith(", 1 reading.")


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
    assert "stopped_early" not in current.observations["targets"]["service"]["host_memory"]["window"]
    row = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert row["difference_bytes"] == -10 * GIB


@pytest.mark.realtime(reason="the host memory thread credits readings in real time")
async def test_equal_request_budget_below_the_plan_keeps_the_peak_difference(monkeypatch, fake_client):
    """E2' (b): the same --max-requests below the plan sends the same work; it is not a stop."""
    current, baseline = await _two_runs(monkeypatch, samples=8, max_requests=3)
    assert current.observations["stop_cause"]["kind"] == "request_budget"
    row = compare_baseline(current, baseline).baseline["targets"][0]["host_memory"]["metrics"]["ram"]
    assert row["difference_bytes"] == -10 * GIB
