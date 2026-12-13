"""Exercise idle observation end to end, including evidence published between CLI polls."""
import json
import socket

import httpx
import pytest

from giraffe import clock, idle_unload
from giraffe.cli import main


IDLE = 1_800_000_000_000  # Unix ms of the last completion


def sample(ms, unload=None, **changes):
    resident = unload is None or ms < unload
    return dict(model="chat", load_id="load-1", observed_at_ms=IDLE + ms,
                idle_since_ms=IDLE, idle_activity_count=3, activity_count=3, in_flight=0,
                resident=resident,
                unloaded_at_ms=None if resident else IDLE + unload) | changes


class Publisher:
    """Start one second into idle. Each virtual sleep can publish a new snapshot."""

    def __init__(self, path):
        self.path = path
        self.ms = 1000
        self.wall_offset = 0
        self.publish = None

    def monotonic(self):
        return self.ms / 1000

    def monotonic_ns(self):
        return self.ms * 1_000_000

    def time_ns(self):
        return (IDLE + self.ms + self.wall_offset) * 1_000_000

    def update(self):
        if self.publish:
            data = self.publish(self.ms)
            if data is not None:
                temp = self.path.with_suffix(".tmp")
                temp.write_text(json.dumps(data))
                temp.replace(self.path)

    def thread_sleep(self, seconds):
        assert seconds > 0
        self.ms += max(1, round(seconds * 1000))
        assert self.ms <= 8000, "observation exceeded the idle window plus delivery slack"
        self.update()


@pytest.fixture
def publisher(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("idle observation must not contact the serving stack")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)
    with clock.install(Publisher(tmp_path / "state.json")) as source:
        yield source


def arguments(path, model="chat"):
    return ["idle-unload", "--state-file", str(path), "--model", model,
            "--idle-timeout", "4", "--observe-for", "6"]


@pytest.fixture
def check(publisher, capsys):
    def run(expected, publish=None, *extra):
        publisher.publish = publish
        publisher.update()
        code = main([*arguments(publisher.path), "--output-format", "json", *extra])
        report = json.loads(capsys.readouterr().out)
        assert code == report["exit_code"] == {"pass": 0, "fail": 1, "inconclusive": 2}[expected], report
        assert report["kind"] == "idle-unload"
        result = report["result"]
        assert report["outcome"] == result["outcome"] == expected
        assert result["reason"] and result["source"]
        return result
    return run


@pytest.mark.parametrize("unload", [4000, 4501, 6000])
def test_reports_event_time_and_covers_entire_idle_window(check, publisher, unload):
    result = check("pass", lambda ms: sample(ms, unload))
    assert result["reason_code"] == "unloaded"
    assert publisher.ms >= 6000
    assert result["model"] == "chat"
    assert result["idle_since_ms"] == IDLE
    assert (result["idle_timeout"], result["observe_for"]) == (4, 6)
    assert result["elapsed_seconds"] == publisher.ms / 1000
    assert result["unloaded_at_ms"] == IDLE + unload
    assert result["released_bytes"] is None
    assert "GPU" in result["reason"] and "residency" in result["source"]


def test_still_resident_at_deadline_is_a_failure_even_if_process_memory_falls(check):
    result = check("fail", lambda ms: sample(ms, process_id="worker-1",
                   process_gpu_bytes=1024 if ms < 4000 else 0), "--min-release-bytes", "512")
    assert result["reason_code"] == "still_resident"
    assert result["unloaded_at_ms"] is None
    assert result["elapsed_seconds"] >= 6
    assert "stayed loaded" in result["reason"]


@pytest.mark.parametrize("unload, expected, reason", [
    (6000, "pass", "unloaded"), (6001, "fail", "late_unload"),
])
def test_delayed_closing_snapshot_uses_event_time(check, unload, expected, reason):
    result = check(expected, lambda ms: None if 5500 < ms < 6500 else sample(ms, unload))
    assert result["unloaded_at_ms"] == IDLE + unload
    assert result["elapsed_seconds"] >= 6.5
    assert result["reason_code"] == reason


@pytest.mark.parametrize("at_completion", [None, 3])
def test_idle_start_must_rule_out_a_timer_reset_before_first_poll(check, publisher, at_completion):
    def snapshot(ms):
        state = sample(ms, activity_count=4)
        if at_completion is None:
            state.pop("idle_activity_count")
        else:
            state["idle_activity_count"] = at_completion
        return state
    result = check("inconclusive", snapshot)
    if at_completion is not None:
        assert result["reason_code"] == "activity_changed"
    assert publisher.ms == 1000


@pytest.mark.parametrize("change", [
    {"activity_count": 4}, {"activity_count": 4, "idle_activity_count": 4},
    {"activity_count": 2, "idle_activity_count": 2}, {"in_flight": 1},
    {"idle_since_ms": IDLE + 10}, {"load_id": "reload"}, {"model": "other"},
    {"unloaded_at_ms": IDLE + 4501}, {"resident": True, "unloaded_at_ms": None},
])
def test_interruption_even_after_apparent_unload_invalidates_interval(check, change):
    check("inconclusive", lambda ms: sample(ms, 4500) | (change if ms >= 6000 else {}))


@pytest.mark.parametrize("bad", [
    {"model": "other"}, {"load_id": " "}, {"in_flight": 1}, {"activity_count": True},
    {"resident": 1}, {"resident": False, "unloaded_at_ms": IDLE + 500},
    {"observed_at_ms": IDLE + 1001}, {"idle_since_ms": IDLE + 1001},
    {"idle_since_ms": IDLE - 3000, "observed_at_ms": IDLE + 500},
    {"idle_since_ms": IDLE - 1500, "observed_at_ms": IDLE - 1001},
    {"process_alive": True}, {"whole_gpu_bytes": 1024}, {"process_gpu_bytes": 1024},
])
def test_invalid_initial_evidence_stops_before_waiting(check, publisher, bad):
    check("inconclusive", lambda ms: sample(ms) | bad)
    assert publisher.ms == 1000


@pytest.mark.parametrize("invalid", [
    None, b"{", b"\xff", b" " * 16384 + json.dumps(sample(1000)).encode(),
    b'{"resident":false,' + json.dumps(sample(1000)).encode()[1:],
], ids=["missing", "malformed", "encoding", "oversized", "duplicate-key"])
def test_unreadable_or_invalid_state_file(check, publisher, invalid):
    if invalid is not None:
        publisher.path.write_bytes(invalid)
    check("inconclusive")
    assert publisher.ms == 1000


def test_unload_before_expected_timeout_is_not_proof(check):
    check("inconclusive", lambda ms: sample(ms, 3999))


@pytest.mark.parametrize("unload", [None, 4501])
def test_frozen_snapshot_cannot_prove_coverage_at_cutoff(check, unload):
    check("inconclusive", lambda ms: sample(ms, unload) if ms < 6000 else None)


@pytest.mark.parametrize("initial, replacement", [
    (sample(1000), sample(999)),  # rewind
    (sample(1000, process_id="p", process_gpu_bytes=7),
     sample(1000, process_id="p", process_gpu_bytes=8)),  # conflicting same timestamp
])
def test_conflicting_samples_invalidate_coverage(check, initial, replacement):
    def publish(ms):
        if ms == 1000:
            return initial
        return replacement if ms < 2000 else sample(ms, 4500)
    check("inconclusive", publish)


def test_reported_unload_cannot_predate_a_resident_sample(check):
    check("inconclusive", lambda ms: sample(ms) if ms < 5500 else sample(ms, 4000))


@pytest.mark.parametrize("gap, expected, reason", [
    (2000, "pass", "unloaded"), (2001, "inconclusive", "telemetry_gap"),
])
def test_gap_boundary_between_successive_samples(check, gap, expected, reason):
    def publish(ms):
        if ms == 1000:
            return sample(3000 - gap)
        return sample(ms, 4501) if ms >= 3000 else None

    assert check(expected, publish)["reason_code"] == reason


def test_clock_jump_cannot_shorten_window(check, publisher):
    def jump(ms):
        if ms >= 2000:
            publisher.wall_offset = 1000
        return sample(ms + publisher.wall_offset, 4500)
    check("inconclusive", jump)


@pytest.mark.parametrize("threshold, expected, reason", [
    (768, "pass", "unloaded"), (769, "fail", "release_below_minimum"),
])
def test_memory_threshold_uses_same_process_at_close(check, threshold, expected, reason):
    def state(ms):
        return sample(ms, 4500, process_id="pid-7-start-1", process_gpu_bytes=1024 if ms < 5500 else 256)
    result = check(expected, state, "--min-release-bytes", str(threshold))
    assert result["reason_code"] == reason
    assert result["min_release_bytes"] == threshold
    assert result["released_bytes"] == 768
    assert "GPU" in result["reason"]
    assert result["unloaded_at_ms"] == IDLE + 4500


@pytest.mark.parametrize("closing, reason", [
    ({}, "memory_unavailable"), ({"process_id": "new", "process_gpu_bytes": 0}, "process_changed"),
])
def test_missing_or_reused_process_is_not_a_release(check, closing, reason):
    start = {"process_id": "original", "process_gpu_bytes": 1024}
    result = check("inconclusive", lambda ms: sample(ms, 4500) | (start if ms < 4500 else closing),
                   "--min-release-bytes", "512")
    assert result["unloaded_at_ms"] == IDLE + 4500
    assert result["reason_code"] == reason
    assert result["elapsed_seconds"] >= 4.5
    assert result["released_bytes"] is None


@pytest.mark.parametrize("flag, value", [
    ("--model", " "), ("--idle-timeout", "0"), ("--idle-timeout", "nan"),
    ("--observe-for", "4"), ("--observe-for", "86401"), ("--min-release-bytes", "0"),
    ("--state-file", "https://alice:secret@[bad"),
    ("--state-file", "https://gateway.example/models"), ("--state-file", r"\\host\share\state"),
])
def test_bad_options_and_remote_sources_are_usage_errors(publisher, capsys, flag, value):
    args = arguments(publisher.path)
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])
    assert main([*args, "--output-format", "json"]) == 4
    output = capsys.readouterr()
    assert json.loads(output.out)["outcome"] == "error"
    assert "secret" not in output.out + output.err


def test_text_report_names_the_evidence_and_timing(publisher, capsys):
    publisher.publish = lambda ms: sample(ms, 4500)
    publisher.update()
    assert main(arguments(publisher.path)) == 0
    report = capsys.readouterr().out.lower()
    for field in ("pass", "chat", "idle start", "timeout", "elapsed", "source", "unloaded at", ".500"):
        assert field in report


def test_json_alias_emits_result(publisher, capsys):
    publisher.publish = lambda ms: sample(ms, 4501)
    publisher.update()

    assert main([*arguments(publisher.path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kind"] == "idle-unload"
    assert report["result"]["unloaded_at_ms"] == IDLE + 4501


def test_text_report_escapes_model_control_characters(publisher, capsys):
    model = "chat\nforged line\x1b[2J"
    publisher.publish = lambda ms: sample(ms, 4501, model=model)
    publisher.update()

    assert main(arguments(publisher.path, model)) == 0
    report = capsys.readouterr().out
    assert ascii(model) in report.splitlines()[0]
    assert "\x1b" not in report


def test_network_guard_fails_even_when_missing_evidence_would_be_inconclusive(check, monkeypatch):
    read = idle_unload._read

    def read_after_attempt(path):
        try:
            with httpx.Client() as client:
                client.send(httpx.Request("GET", "https://gateway.example/models"))
        except Exception:
            # A network exception could fall back to the missing local file.
            pass
        return read(path)

    check("inconclusive")
    monkeypatch.setattr(idle_unload, "_read", read_after_attempt)
    with pytest.raises(pytest.fail.Exception, match="idle observation must not contact the serving stack"):
        check("inconclusive")
