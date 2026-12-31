"""Run-level stop explanations follow the recorded stop cause, never stop text for a user stop."""
import pytest

from giraffe import states
from giraffe.run_evidence import run_stop_cause
from tests.test_reporting import dead_endpoint_report

FREE_TEXT = "Giraffe stopped before this run finished; 3 requests were recorded."


def report(kind=None, **fields):
    value = dead_endpoint_report().model_copy(deep=True)
    value.abort_reason, value.limits_reached = fields.pop("abort_reason", None), fields.pop("limits_reached", [])
    value.observations = {**fields, **({"stop_cause": {"kind": kind, "text": "x", "scope": None}} if kind else {})}
    return value


def code(value, target=None):
    result = run_stop_cause(value, target)
    return result and result[0]


def test_recovered_user_cause_with_free_text_is_a_user_stop():
    assert code(report("user", abort_reason=FREE_TEXT)) == "user_stop"


def test_first_recorded_memory_cause_beats_later_user_stop_text():
    value = report("memory", abort_reason=states.STOP_CANCELLED_BY_USER, user_stop_scope="gateway")
    assert code(value) == "memory"
    assert code(report("user", resources={"memory_limit_reached": True})) == "user_stop"


@pytest.mark.parametrize("kind, expected", [
    ("user", "user_stop"), ("shutdown", "user_stop"), ("cancelled", "user_stop"), ("memory", "memory"),
    ("endpoints_unresponsive", "endpoint_unresponsive"), ("duration", "max_duration"),
    ("request_budget", "request_budget"), ("error_threshold", "error_threshold"), ("rate_limit", None)])
def test_each_recorded_kind_maps_to_its_code(kind, expected):
    assert set(states.STOP_KINDS) == {"user", "shutdown", "cancelled", "duration", "request_budget", "error_threshold",
                                      "rate_limit", "endpoints_unresponsive", "memory"}
    result = run_stop_cause(report(kind, abort_reason=FREE_TEXT))
    assert (result and result[0]) == expected


def test_target_abort_stays_target_scoped_under_a_recorded_cause():
    value = report("duration", target_abort_reasons={"a": "unreachable"})
    assert code(value, "a") == "endpoint_unresponsive" and code(value, "b") == "max_duration"
    assert code(report("user", target_abort_reasons={"a": "unreachable"}), "a") == "user_stop"


def test_reports_without_a_recorded_cause_classify_limits_but_never_a_user_stop():
    assert code(report(abort_reason=states.STOP_CANCELLED_BY_USER)) is None
    assert code(report(abort_reason=states.STOP_RUN_CANCELLED, user_stop_scope="gateway")) is None
    assert code(report(abort_reason=states.STOP_MAX_DURATION)) == "max_duration"
    assert code(report(request_limit_scopes=["a"])) == "request_budget"
    assert code(report(abort_reason=FREE_TEXT)) is None


@pytest.mark.parametrize("kind", ["duration", None])
def test_explicit_null_target_abort_reasons_is_no_target_abort(kind):
    value = report(kind, target_abort_reasons=None, limits_reached=["max_duration_seconds"])
    assert code(value, "target") == "max_duration"
