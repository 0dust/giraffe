"""Self-tests for the mutant, flake-rate and sweep harnesses (findings F50-F53)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flake_rate  # noqa: E402
import schedule_sweep  # noqa: E402
import timing_mutants as tm  # noqa: E402

TREE = Path("/tree")
TEST = "tests/test_x.py"


def phase(nodeid, when="call", typename=None, message="", frames=()):
    return {"kind": "phase", "nodeid": nodeid, "when": when, "type": typename, "message": message,
            "frames": list(frames)}


def start(nodeid):
    return {"kind": "start", "nodeid": nodeid}


def run(rows, code=1):
    return tm.Run(code, rows, set(), "")


ASYNCIO = "/usr/lib/python3.12/asyncio/timeouts.py"
IN_TEST = [f"{TREE}/{TEST}"]


def verdict(rows, code=1, expect="AssertionError"):
    return tm.verdict(TREE, run(rows, code), expect, executed=True)[0]


def test_genuine_assertion_in_test_module_is_caught():
    rows = [start(f"{TEST}::a"), phase(f"{TEST}::a", "setup"),
            phase(f"{TEST}::a", typename="AssertionError", message="assert 1 == 2", frames=IN_TEST)]
    assert verdict(rows) == "caught"


def test_did_not_raise_counts_as_assertion_from_pytest_frames():
    frames = [*IN_TEST, "/venv/site-packages/_pytest/python_api.py"]
    rows = [start(f"{TEST}::a"), phase(f"{TEST}::a", typename="Failed", message="DID NOT RAISE", frames=frames)]
    assert verdict(rows) == "caught"


@pytest.mark.parametrize("inner", ["tests/virtual_clock.py", "tests/conftest.py", "tests/realtime_guard.py",
                                   "src/giraffe/states.py", "tests/sim_endpoint.py"])
def test_assertion_raised_outside_the_test_module_is_not_a_kill(inner):
    rows = [start(f"{TEST}::a"),
            phase(f"{TEST}::a", typename="AssertionError", message="x", frames=[*IN_TEST, f"{TREE}/{inner}"])]
    assert verdict(rows) == "invalid"


@pytest.mark.parametrize("message", ["Virtual clock frozen >5s real time", "clock.thread_sleep(1) under virtual",
                                     "Undeclared run state transition a -> b"])
def test_infrastructure_messages_are_not_kills_even_from_the_test_module(message):
    rows = [start(f"{TEST}::a"), phase(f"{TEST}::a", typename="AssertionError", message=message, frames=IN_TEST)]
    assert verdict(rows) == "invalid"


def test_expect_matches_type_name_only_never_message_substring():
    rows = [start(f"{TEST}::a"),
            phase(f"{TEST}::a", typename="ValueError", message="TimeoutError mentioned here", frames=IN_TEST)]
    assert verdict(rows, expect="TimeoutError") == "invalid"


def test_timeout_error_counts_only_from_the_tests_own_bound():
    own = [start(f"{TEST}::a"), phase(f"{TEST}::a", typename="TimeoutError", frames=[*IN_TEST, ASYNCIO])]
    product = [start(f"{TEST}::a"),
               phase(f"{TEST}::a", typename="TimeoutError", frames=[*IN_TEST, f"{TREE}/src/giraffe/runner.py", ASYNCIO])]
    assert verdict(own, expect="TimeoutError") == "caught"
    assert verdict(product, expect="TimeoutError") == "invalid"


@pytest.mark.parametrize("code", [2, 3, 4, -9])
def test_exit_code_outside_zero_one_is_invalid_even_with_a_kill(code):
    rows = [start(f"{TEST}::a"), phase(f"{TEST}::a", typename="AssertionError", frames=IN_TEST)]
    assert verdict(rows, code=code) == "invalid"


@pytest.mark.parametrize("when", ["setup", "teardown"])
def test_setup_or_teardown_error_is_invalid(when):
    rows = [start(f"{TEST}::a"), phase(f"{TEST}::a", typename="AssertionError", frames=IN_TEST),
            phase(f"{TEST}::a", when, typename="RuntimeError", frames=IN_TEST)]
    assert verdict(rows) == "invalid"


def test_collection_error_is_invalid():
    rows = [{"kind": "collect", "nodeid": TEST, "type": "CollectError", "message": "AssertionError"}]
    assert verdict(rows, code=2) == "invalid"


def test_hang_alone_is_hang_and_never_satisfies_expect():
    rows = [start(f"{TEST}::a"), phase(f"{TEST}::a", "setup")]
    assert verdict(rows) == "hang"
    assert verdict(rows, expect="Hang") == "hang"


def test_hang_in_one_target_keeps_another_targets_kill():
    rows = [start(f"{TEST}::a"), phase(f"{TEST}::a", typename="AssertionError", frames=IN_TEST),
            phase(f"{TEST}::a", "teardown"), start(f"{TEST}::b"), phase(f"{TEST}::b", "setup")]
    assert verdict(rows) == "caught"


def test_mutated_span_starts_at_the_old_text_not_the_first_copy_of_new(tmp_path):
    text = "x = 2\ny = 1\n"
    start_at = text.index("y = 1")
    mutated = text[:start_at] + "x = 2" + text[start_at + 5:]
    path = tmp_path / "m.py"
    assert tm.span(path, mutated, start_at, "x = 2") == [f"{os.path.realpath(path)}:2"]


@pytest.mark.realtime(reason="runs timing_mutants.py end to end in a copied tree (subprocess pytest)")
@pytest.mark.parametrize("mutant", ["adv_hang", "adv_collection_error", "adv_slow_executor", "genuine_catch",
                                    "wrong_exception"])
def test_adversarial_mutant_fixtures_get_their_verdicts(mutant, tmp_path):
    from tests.harness_fixtures.selftest_mutants import EXPECTED
    env = {**os.environ, "GIRAFFE_TEST_TIMEOUT_SECONDS": "15"}
    env.pop("PYTEST_CURRENT_TEST", None)
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/timing_mutants.py"), "--mutants-file",
                           str(ROOT / "tests/harness_fixtures/selftest_mutants.py"), "--only", mutant],
                          cwd=ROOT, env=env, capture_output=True, text=True)
    row = [line for line in proc.stdout.splitlines() if line.startswith(f"| selftest_mutants | {mutant} |")]
    assert row, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert row[0].split(" | ")[2] == EXPECTED[mutant], row[0]
    assert proc.returncode == (0 if EXPECTED[mutant] == "caught" else 1)


# --- flake_rate -----------------------------------------------------------------------------------

def fake_python(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fakepy"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(0o755)
    return str(script)


def test_node_id_is_file_path_plus_name(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text("")
    case = ET.fromstring('<testcase classname="tests.test_a.TestK" name="test_x[1-2]"/>')
    assert flake_rate.node_id(case, str(tmp_path)) == "tests/test_a.py::TestK::test_x[1-2]"


@pytest.mark.realtime(reason="drives the harness against a fake pytest subprocess it really waits for")
def test_stale_xml_is_a_crash_not_a_pass(tmp_path):
    xml = tmp_path / "w.xml"
    xml.write_text('<testsuites><testsuite><testcase classname="tests.test_a" name="test_x"/></testsuite></testsuites>')
    python = fake_python(tmp_path, "exit 0\n")  # writes no xml
    code, rows = flake_rate.run_once(str(tmp_path), python, ["tests/test_a.py::test_x"], str(xml), os.getppid())
    assert code == 0
    assert rows == [(f"{flake_rate.CRASH} tests/test_a.py::test_x", flake_rate.FAILED)]


@pytest.mark.realtime(reason="drives the harness against a fake pytest subprocess it really waits for")
@pytest.mark.parametrize("code", [2, 3, 137])
def test_crash_exit_is_a_failure_of_every_requested_id(tmp_path, code):
    python = fake_python(tmp_path, f"exit {code}\n")
    got, rows = flake_rate.run_once(str(tmp_path), python, ["a", "b"], str(tmp_path / "w.xml"), os.getppid())
    assert got == code
    assert rows == [(f"{flake_rate.CRASH} a", flake_rate.FAILED), (f"{flake_rate.CRASH} b", flake_rate.FAILED)]


@pytest.mark.realtime(reason="drives the harness against a fake pytest subprocess it really waits for")
def test_shortfall_is_reported_and_fails_the_harness(tmp_path):
    results = {"tests/t.py::a": [6, 0], "tests/t.py::b": [5, 0], f"{flake_rate.CRASH} tests/t.py": [1, 1]}
    short = flake_rate.shortfalls(results, ["tests/t.py", "tests/u.py::c"], 6)
    assert set(short) == {"tests/t.py", "tests/t.py::b", "tests/u.py::c"}
    python = fake_python(tmp_path, "exit 3\n")
    out = tmp_path / "o.json"
    assert flake_rate.main(["--python", python, "--repo", str(tmp_path), "--iterations", "1", "--workers", "1",
                            "--burners", "0", "--out", str(out), "x"]) == 1
    assert json.loads(out.read_text())["shortfalls"]["x"] == {"expected": 1, "actual": 0}


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.realtime(reason="SIGKILLs a real harness process tree and waits for its children to exit")
def test_sigkill_of_harness_leaves_no_loop_spawning(tmp_path):
    spawned = tmp_path / "spawned"
    # Each fake pytest records its pid, then sleeps; a surviving loop would start more.
    python = fake_python(tmp_path, f'echo $$ >> "{spawned}"\nexec sleep 30\n')
    harness = subprocess.Popen([sys.executable, str(ROOT / "scripts/flake_rate.py"), "--python", python,
                                "--repo", str(tmp_path), "--iterations", "50", "--workers", "2", "--burners", "2",
                                "--out", str(tmp_path / "o.json"), "x"], start_new_session=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while (not spawned.exists() or len(spawned.read_text().split()) < 2) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert spawned.exists(), "harness never started a run"
        harness.kill()
        harness.wait()
        time.sleep(4)  # loops poll for parent death once a second
        pids = [int(p) for p in spawned.read_text().split()]
        assert len(pids) == 2, f"loops kept spawning after SIGKILL: {pids}"
        assert not any(alive(p) for p in pids), "a pytest child outlived its loop"
        out = subprocess.run(["pgrep", "-f", str(tmp_path)], capture_output=True, text=True).stdout.split()
        assert out == [], f"processes left behind: {out}"
    finally:
        try:
            os.killpg(harness.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.realtime(reason="interrupts a real harness process tree and waits for its children to exit")
def test_ctrl_c_of_harness_reaps_the_pytest_process_group(tmp_path):
    spawned, beats = tmp_path / "spawned", tmp_path / "beats"
    # The fake pytest records its pid, then writes a heartbeat until it is killed.
    python = fake_python(tmp_path, f'echo $$ >> "{spawned}"\nwhile :; do echo . >> "{beats}"; sleep 0.05; done\n')
    harness = subprocess.Popen([sys.executable, str(ROOT / "scripts/flake_rate.py"), "--python", python,
                                "--repo", str(tmp_path), "--iterations", "5", "--workers", "1", "--burners", "1",
                                "--out", str(tmp_path / "o.json"), "x"], start_new_session=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while not beats.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert beats.exists(), "harness never started a run"
        os.killpg(harness.pid, signal.SIGINT)  # Ctrl+C reaches the terminal's foreground group
        harness.wait(30)
        (pid,) = [int(p) for p in spawned.read_text().split()]
        assert not alive(pid), "the pytest child outlived Ctrl+C"
        size = beats.stat().st_size
        time.sleep(0.3)
        assert beats.stat().st_size == size, "the pytest group kept writing after Ctrl+C"
        out = subprocess.run(["pgrep", "-f", str(tmp_path)], capture_output=True, text=True).stdout.split()
        assert out == [], f"processes left behind: {out}"
    finally:
        for pid in [harness.pid, *([int(p) for p in spawned.read_text().split()] if spawned.exists() else [])]:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


ALWAYS_SKIPPED = "import pytest\n\n\n@pytest.mark.skip(reason='always')\ndef test_s():\n    pass\n"


@pytest.mark.realtime(reason="runs the harness against a real pytest subprocess")
def test_flake_rate_counts_skips_apart_and_reports_the_shortfall(tmp_path, capsys):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_skip.py").write_text(ALWAYS_SKIPPED)
    out = tmp_path / "o.json"
    assert flake_rate.main(["--python", sys.executable, "--repo", str(tmp_path), "--iterations", "2",
                            "--workers", "1", "--burners", "0", "--out", str(out), "tests/test_skip.py"]) == 1
    report = json.loads(out.read_text())
    assert report["rows"] == [{"test": "tests/test_skip.py::test_s", "runs": 2, "fails": 0, "skips": 2,
                               "executions": 0}]
    assert report["shortfalls"] == {"tests/test_skip.py::test_s": {"expected": 2, "actual": 0}}
    assert "SHORTFALL tests/test_skip.py::test_s: expected 2, got 0" in capsys.readouterr().err


@pytest.mark.realtime(reason="runs the harness against a real pytest subprocess")
def test_sweep_counts_skips_apart_and_reports_missing_runs(tmp_path, capsys):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_skip.py").write_text(ALWAYS_SKIPPED)
    out = tmp_path / "o.json"
    assert schedule_sweep.main(["--python", sys.executable, "--repo", str(tmp_path), "--schedule-seeds", "2",
                                "--jitter-seeds", "1", "--lanes", "1", "--out", str(out),
                                "tests/test_skip.py"]) == 1
    node = json.loads(out.read_text())["nodes"]["tests/test_skip.py::test_s"]
    assert (node["runs"], node["skips"], node["kind"], node["failures"]) == (0, 2, "skipped", 0)
    assert "MISSING tests/test_skip.py::test_s: 0/2 executed, 2 skipped" in capsys.readouterr().err


# Reviewer repro: the first execution fails, the second is skipped (state kept in a marker file).
FAIL_THEN_SKIP = (
    "import pathlib, pytest\n\n\n"
    "def test_f():\n"
    "    marker = pathlib.Path(__file__).with_suffix('.ran')\n"
    "    if marker.exists():\n"
    "        pytest.skip('second run')\n"
    "    marker.touch()\n"
    "    assert False, 'first run'\n")


@pytest.mark.realtime(reason="runs the harness against a real pytest subprocess")
def test_flake_rate_failure_summary_uses_executions_not_runs(tmp_path, capsys):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_fs.py").write_text(FAIL_THEN_SKIP)
    out = tmp_path / "o.json"
    assert flake_rate.main(["--python", sys.executable, "--repo", str(tmp_path), "--iterations", "2",
                            "--workers", "1", "--burners", "0", "--out", str(out), "tests/test_fs.py"]) == 1
    printed = capsys.readouterr().out
    assert "1/1\ttests/test_fs.py::test_f" in printed and "1/2\t" not in printed


@pytest.mark.realtime(reason="runs the harness against a real pytest subprocess")
def test_sweep_labels_a_failure_with_missing_pairs_incomplete(tmp_path, capsys):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_fs.py").write_text(FAIL_THEN_SKIP)
    out = tmp_path / "o.json"
    assert schedule_sweep.main(["--python", sys.executable, "--repo", str(tmp_path), "--schedule-seeds", "2",
                                "--jitter-seeds", "1", "--lanes", "1", "--out", str(out),
                                "tests/test_fs.py"]) == 1
    node = json.loads(out.read_text())["nodes"]["tests/test_fs.py::test_f"]
    assert (node["runs"], node["skips"], node["kind"], node["failures"]) == (1, 1, "incomplete", 1)
    assert "MISSING tests/test_fs.py::test_f: 1/2 executed, 1 skipped" in capsys.readouterr().err


def test_sweep_incomplete_never_claims_every_seed_or_pass():
    results = {"f": [(1, 1, "boom")], "p": [(1, 1, None)], "d": [(1, 1, None), (2, 1, "boom")]}
    summary = schedule_sweep.summarise(results, {"f": [(2, 1)], "p": [(2, 1)]}, pairs=3)
    assert {k: v["kind"] for k, v in summary.items()} == {"f": "incomplete", "p": "incomplete",
                                                         "d": "seed-dependent"}


# --- schedule_sweep -------------------------------------------------------------------------------

def test_sweep_classifies_seed_dependence():
    results = {"a": [(1, 1, None), (2, 1, None)], "b": [(1, 1, "boom"), (2, 1, "boom")],
               "c": [(1, 1, "x"), (2, 1, "y")], "d": [(1, 1, None), (2, 1, "boom")]}
    summary = schedule_sweep.summarise(results)
    assert {k: v["kind"] for k, v in summary.items()} == {
        "a": "pass", "b": "every-seed", "c": "every-seed-varied", "d": "seed-dependent"}
    assert summary["d"]["failing_seeds"] == [[2, 1]]


@pytest.mark.realtime(reason="drives the harness against a fake pytest subprocess it really waits for")
def test_sweep_passes_seeds_per_lane_without_word_splitting(tmp_path):
    record = tmp_path / "env"
    python = fake_python(tmp_path, f'echo "$GIRAFFE_SCHEDULE_SEED $GIRAFFE_SIM_JITTER_SEED $#" >> "{record}"\nexit 3\n')
    out = tmp_path / "o.json"
    assert schedule_sweep.main(["--python", python, "--repo", str(tmp_path), "--schedule-seeds", "2",
                                "--jitter-seeds", "2", "--lanes", "2", "--out", str(out),
                                "tests/a b.py", "tests/c.py"]) == 1
    lines = sorted(record.read_text().splitlines())
    # argv: -m pytest -q -p no:cacheprovider --junitxml=... + 2 files = 8 arguments, "a b.py" kept whole
    assert lines == ["1 1 8", "1 2 8", "2 1 8", "2 2 8"]
    nodes = json.loads(out.read_text())["nodes"]
    assert nodes[f"{flake_rate.CRASH} tests/a b.py"]["kind"] == "every-seed"
