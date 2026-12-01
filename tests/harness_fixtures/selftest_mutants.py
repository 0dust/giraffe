"""Harness-breaking mutants (from the Phase 0c adversarial review, zz_adv.py) plus controls.

Loaded only through ``timing_mutants.py --mutants-file``; never part of the real mutant areas.
Expected verdicts are in ``EXPECTED``.
"""
from tests.mutants import Mutant

GAP = "                    gap = max(gap or 0, (at - last_read) * 1000)"
GAP_TEST = "tests/test_check_intent_core.py::test_separate_reads_measure_gap_and_pace"

MUTANTS = [
    # Watchdog exit mid-test: must be HANG, never "never executed" or caught.
    Mutant(id="adv_hang", file="src/giraffe/client.py", old=GAP,
           new=GAP + "; __import__('time').sleep(3600)", targets=(GAP_TEST,), note="hang"),
    # Collection error (pytest exit 2): must be INVALID, never caught.
    Mutant(id="adv_collection_error", file="tests/sim_endpoint.py",
           old="PORTS = range(1, 1024)", new="PORTS = range(1, 1024); assert len(PORTS) == 0",
           targets=("tests/test_sim_conformance.py", "tests/test_virtual_schedule.py"), note="collection error"),
    # Virtual-clock stall detector raises AssertionError outside the test module: INVALID.
    Mutant(id="adv_slow_executor", file="src/giraffe/client.py",
           old="        headers = self._request_headers()\n        verify = self._tls_context",
           new="        headers = self._request_headers(); __import__('time').sleep(6)\n        verify = self._tls_context",
           targets=("tests/test_sim_jitter.py::test_default_is_unjittered_and_deterministic",), note="stall detector"),
    # Control: a genuine timing kill.
    Mutant(id="genuine_catch", file="src/giraffe/client.py", old=GAP,
           new=GAP.replace("* 1000", "* 100"), targets=(GAP_TEST,), note="gap in tenths"),
    # Control: the same kill declared with the wrong exception type must not count.
    Mutant(id="wrong_exception", file="src/giraffe/client.py", old=GAP,
           new=GAP.replace("* 1000", "* 100"), targets=(GAP_TEST,), expect="TimeoutError", note="wrong type"),
]

EXPECTED = {"adv_hang": "hang", "adv_collection_error": "invalid", "adv_slow_executor": "invalid",
            "genuine_catch": "caught", "wrong_exception": "invalid"}
