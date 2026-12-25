"""Final acceptance regressions for duration formatting and budget risk provenance."""

import json

import pytest

from giraffe.planning import request_plan
from tests.test_run_limits_phase4_planning import config, observations
from tests.test_ux_catalogue import browser_logic


def test_partial_measured_traffic_omits_eta_but_keeps_connection_risk():
    configured = config(checks=["access", "correctness"], max_duration_seconds=5)
    plan = request_plan(configured, observations=observations(configured, p50=10, p90=10))
    assert 0 < plan["estimated_high_seconds"] < 1
    assert plan["confidence"] == "medium"
    assert plan["unknown_time_components"] == []
    risk, = plan["time_warnings"]
    assert risk["msg"] == (
        "If the server is slow, some checks may not finish within Maximum duration (5 s): the request timeout is "
        "longer than the whole run limit. Raise Maximum duration or lower the request timeout if that matters.")
    assert risk["details"] == ["Endpoint response for service: the first request alone could use the whole 5 s limit "
                               "if the server is slow to respond (its timeout is 30 s)."]
    assert risk["fields"] == ["max_duration_seconds", "test_options.access.request_timeout_seconds"]
    assert [item["id"] for item in risk["components"]] == ["initial"]
    browser_logic("const plan=" + json.dumps(plan) + r""";
const markup=renderPlanTime(plan);
assert.equal(plan.has_complete_time_estimate,false);assert.doesNotMatch(markup,/Estimated duration:|Confidence:/);
assert.match(markup,/Endpoint response for service: the first request alone could use the whole 5 s limit/);
assert.doesNotMatch(markup,/estimated traffic duration may exceed/);
assert.match(markup,/data-setting-path="test_options.access.request_timeout_seconds"/);
""")


def test_no_budget_risk_when_connection_and_traffic_allowances_fit():
    configured = config(checks=["access", "correctness"], max_duration_seconds=5,
                        test_options={"access": {"request_timeout_seconds": 1}})
    plan = request_plan(configured, observations=observations(configured, p50=10, p90=10))
    assert plan["budget_high_seconds"] < configured.max_duration_seconds
    assert plan["time_warnings"] == []


def test_unknown_risk_names_check_and_timeout_instead_of_claiming_estimate_exceeds():
    plan = request_plan(config(max_duration_seconds=5))
    risk, = plan["time_warnings"]
    assert risk["msg"].endswith("Giraffe has no timing measurements for some checks yet. "
                                "Raise Maximum duration or lower the request timeout if that matters.")
    assert risk["details"] == ["service · Answer correctness: no timing measurements yet; it could run past the 5 s limit "
                               "only if its requests reach their 30 s timeout."]
    assert risk["fields"] == ["max_duration_seconds", "test_options.correctness"]


def test_headline_over_budget_is_explicit_without_fictitious_unknown_requests():
    configured = config(max_duration_seconds=.001)
    plan = request_plan(configured, observations=observations(configured, p50=10, p90=10))
    assert plan["estimated_high_seconds"] > configured.max_duration_seconds
    risk = next(item for item in plan["time_warnings"] if item["kind"] == "estimate_risk")
    assert risk["msg"] == ("The estimated traffic duration may exceed Maximum duration (0.001 s), leaving checks unfinished. "
                           "Raise Maximum duration or select fewer checks.")
    assert risk["components"] == []


@pytest.mark.parametrize("low,high,expected", [
    (.1, .1, "about 0.1 s"), (.1001, .1002, "about 0.1 s"),
    (.101, .109, "about 0.1 s–0.11 s"), (3, 5, "about 3 s–5 s"),
    (60, 60, "about 1m 0s"),
])
def test_duration_range_never_repeats_identical_formatted_endpoints(low, high, expected):
    browser_logic(f"""
const plan={{has_complete_time_estimate:true,estimated_seconds:{(low + high) / 2},estimated_low_seconds:{low},estimated_high_seconds:{high}}};
const markup=renderPlanTime(plan);
assert(markup.includes('Estimated duration: {expected} · test traffic only'),markup);
assert.equal((markup.match(/Estimated duration:/g)||[]).length,1);
""")
