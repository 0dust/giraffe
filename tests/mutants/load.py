"""Load / arrival / traffic timing mutants (Phase 2 area)."""
from tests.mutants import Mutant

MUTANTS = [
    Mutant(id="catchup_burst", file="src/giraffe/traffic.py",
           old="        return due <= discard_through",
           new="        return False",
           targets=("tests/test_traffic.py::test_missed_ticks_are_dropped_instead_of_sent_in_a_catchup_burst",
                    "tests/test_multi_user_arrivals.py::test_generator_stall_discards_due_user_offers_without_catchup",
                    "tests/test_multi_user_arrivals.py::test_final_admission_stall_discards_backlog_without_catchup"), note="late arrivals are replayed in a catch-up burst instead of dropped"),
    Mutant(id="window_short", file="src/giraffe/traffic.py",
           old="    stage_end = started_at + traffic.duration_seconds\n",
           new="    stage_end = started_at + traffic.duration_seconds / 2\n",
           targets=("tests/test_multi_user_arrivals.py::test_newcomer_steady_offer_at_half_open_end_is_not_scheduled",
                    "tests/test_multi_user_arrivals.py::test_rational_steady_offer_rounding_to_window_end_is_not_scheduled",
                    "tests/test_traffic.py::test_explicit_stage_rechecks_spec_build_delay_before_dispatch[0.01-0-0]"), note="a traffic stage's sending window closes at half its duration"),
]
