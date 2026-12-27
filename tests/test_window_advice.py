"""Advice for a missing measure never sends the user to a window that cannot show it (#259)."""
import copy
import itertools
import json
import re

import pytest

from giraffe import performance
from giraffe.availability import LIMITS
from giraffe.models import CHECK_NAMES, RunReport
from giraffe.performance import build_performance
from tests.test_performance import report, summary
from tests.test_stage_invariants import _load_config, _suite, _summary
from tests.test_unavailable_explanations import (PACE_BASE, _coverage_reports, identity_report, issue_report,
                                                 load_point_id, record)
from tests.window_advice import NAMED, assert_window_advice

PATTERNS = {"concurrent": {"enabled": False}, "constant": {"enabled": False}, "poisson": {"enabled": False},
            "bursts": {"enabled": False}}
ARRIVAL_KEYS = ("client_wait", "dispatch_delay", "arrival_first_output", "arrival_completion")
ENABLE_CONSTANT = "Enable Constant arrivals (load_test.patterns.constant.enabled) in Load test settings."


def run(*records, checks=None, enabled=(), target="t", **extra):
    selected = list(dict.fromkeys(checks or [check for row in records for check in row.check_ids]))
    patterns = {name: {"enabled": name in enabled} for name in PATTERNS}
    value = report(list(records), config={"targets": [{"name": target}], "checks": selected, "stream": True,
                                          "load_test": {"patterns": patterns}}, **extra)
    value.manifest["effective_checks"] = {check: {} for check in selected}
    value.performance = build_performance(value)
    return value


def gateway(identifier="gateway", **updates):
    return record(identifier, **{"check_ids": ["gateway_access"], "scenario": "gateway_access", "stream": False,
                                 "timing_schema": 1, **updates})


def generation(identifier="generation", **updates):
    return record(identifier, **{"start": 2000, "end": 3000, **PACE_BASE, **updates})


def load(identifier, pattern, *, start=5000, scheduled=False, **updates):
    point = load_point_id(pattern)
    return record(identifier, **{"start": start, "end": start + 900, **PACE_BASE, "check_ids": ["load"],
                                 "scenario": point, "scheduled_ms": start if scheduled else None,
                                 "client_wait_ms": 1 if scheduled else None,
                                 "load_point": {"point_id": point, "source": "primary", "pattern": pattern}, **updates})


def rows(value, window):
    return summary(value, window=window)["metrics"]


def label(value, window):
    return next(item["selection_label"] for item in value.performance["targets"][0]["windows"] if item["id"] == window)


def shapes():
    yield from ((f"coverage {index}", value) for index, value in enumerate(_coverage_reports())
                if isinstance(value, RunReport))
    every = tuple(CHECK_NAMES)
    yield "one window", run(gateway())
    yield "streamed neighbour", run(gateway(), generation())
    yield "failed neighbour", run(gateway(), generation(valid=False, status="failed", first_output_ms=None))
    yield "every check selected, one ran", issue_report(selected=every)
    yield "every check has a window", run(*(
        record(check, start=index * 2000, end=index * 2000 + 500, **{**PACE_BASE, "check_ids": [check],
               "scenario": check, "score": True}) for index, check in enumerate(every)))
    yield "stopped", run(gateway(), generation(status="cancelled", valid=False, completed_ms=None),
                         abort_reason="cancelled by user")
    yield "all timed out", run(gateway(), load("late", "constant", scheduled=True, status="timeout", valid=False))
    yield "two targets", run(gateway(), generation(target="other"))
    for pattern in ("concurrent", "constant", "bursts"):
        yield f"load {pattern}", run(gateway(), load("load", pattern, scheduled=pattern != "concurrent"), generation())
        for completion in ("early", "late"):
            yield f"identity {pattern} {completion}", identity_report("load", pattern, completion)


@pytest.mark.parametrize("name,value", [pytest.param(name, value, id=name) for name, value in shapes()])
def test_every_named_window_is_offered_and_has_the_value(name, value):
    named = assert_window_advice(value)
    # Timed-out requests still waited to be sent, so their window has that one measure.
    assert bool(named) is (name in {"streamed neighbour", "every check has a window", "all timed out",
                                    "load concurrent", "load constant", "load bursts"}), (name, named)


def test_streamed_window_is_named_only_for_the_measures_it_has():
    value = run(gateway(), generation())
    found = rows(value, "full:gateway_access")
    choose = f'Choose "{label(value, "full:generation")}" in the Measurement menu.'
    generated = rows(value, "full:generation")
    for key in ("tpot", "answer_streaming", "longest_stream_pause", "client_ttft", "itl"):
        assert found[key]["cause"] == "not_applicable"
        assert found[key]["action"] == (choose if generated[key]["value"] is not None else None), key
    assert {found[key]["action"] for key in ("tpot", "itl")} == {choose, None}
    assert rows(run(gateway()), "full:gateway_access")["tpot"]["action"] is None


def test_shared_line_carries_the_advice_most_of_its_rows_have():
    # Views collapse rows equal to this line; without it every row below would repeat the same reason.
    events = [{"kind": "answer", "at_ms": at, "read_id": at, "token_count": 5} for at in (10, 100)]
    timed = generation(output_events=events, first_token_ms=10, workload={"token_evidence": {"logprobs": "supported"}})
    value = run(gateway(), timed)
    result = summary(value, window="full:gateway_access")
    shared = result["availability"]
    actions = [row["action"] for row in result["metrics"].values() if row["value"] is None
               and (row["cause"], row["reason"]) == (shared["cause"], shared["reason"])]
    assert shared["action"] == f'Choose "{label(value, "full:generation")}" in the Measurement menu.'
    assert actions.count(shared["action"]) > len(actions) / 2 and None in actions


def test_selected_check_is_named_only_when_one_of_its_windows_has_the_value():
    # The JSON window scores its replies too, but Answer correctness is another check.
    json_reply = record("json", start=2000, end=2500, check_ids=["json"], scenario="json_c1", score=True)
    checks = ["generation", "json", "correctness"]
    found = rows(run(generation(start=0, end=1000), json_reply, checks=checks), "full:generation")
    assert found["structured_correctness"]["action"] == (
        'Choose "JSON correctness · full run (0.00–0.50 s, 1 requests)" in the Measurement menu.')
    assert found["correctness"]["action"] == "Open the Answer correctness results."
    unscored = run(generation(start=0, end=1000), json_reply.model_copy(update={"score": None}), checks=checks)
    assert rows(unscored, "full:generation")["structured_correctness"]["action"] == "Open the JSON correctness results."


@pytest.mark.parametrize("scenario,check_ids", [("performance_evidence_probe", ["generation"]), ("warm", ["generation"])])
def test_hidden_and_preparation_windows_are_never_named(scenario, check_ids):
    value = run(gateway(), generation(scenario=scenario, check_ids=check_ids))
    assert not assert_window_advice(value)
    assert rows(value, f"full:{scenario}")["tpot"]["value"] is not None


def tool(identifier, scenario, start, **updates):
    return record(identifier, start=start, end=start + 500, check_ids=["tools"], scenario=scenario, **updates)


def users(phase, start, count=2):
    return [record(f"{phase}{index}", **{**PACE_BASE, "start": start + index * 600, "end": start + index * 600 + 500,
                   "check_ids": ["multi_user"], "scenario": f"multi_user_2_{phase}",
                   "workload": {"window_id": f"multi_user_2_{phase}", "phase": phase, "user_id": f"user-0{index + 1}"}})
            for index in range(count)]


def test_multi_user_warm_up_is_neither_named_nor_the_default_window():
    # More warm-up replies than measured ones, and they come first.
    value = run(gateway(), *users("warmup", 1000, 3), *users("measurement", 4000))
    named = assert_window_advice(value)
    assert named["full:gateway_access", "tpot"] == "full:multi_user_2_measurement"
    assert value.performance["targets"][0]["default_window"] == "full:multi_user_2_measurement"


@pytest.mark.parametrize("scored", ["tool_order_id", "tool_order__id", "tool_order-id_"])
def test_window_is_not_named_when_its_label_does_not_identify_it(scored):
    # Both fixture ids read "Tool order id" in the menu, with the same times and counts.
    replies = (tool("failed", "tool_order-id", 2000, status="failed", valid=False), tool("scored", scored, 3000, score=True))
    value = run(generation(start=0, end=1000), *replies)
    assert len({label(value, f"full:{reply.scenario}") for reply in replies}) == 1
    assert not assert_window_advice(value)
    assert rows(value, "full:generation")["tool_correctness"]["action"] == "Open the Tool-call correctness results."


def test_window_is_not_named_when_its_label_is_too_long_to_quote():
    for length, action in ((20, "Choose"), (128, "Open the Tool-call correctness results.")):
        value = run(generation(start=0, end=1000), tool("scored", "tool_" + "a" * length, 3000, score=True))
        assert_window_advice(value)
        assert rows(value, "full:generation")["tool_correctness"]["action"].startswith(action)


def test_exported_report_embeds_every_window_its_advice_names(monkeypatch):
    from giraffe import report_export

    monkeypatch.setattr(report_export, "EMBEDDED_WINDOWS_PER_TARGET", 1)
    value = run(gateway(), *(record(f"json{index}", start=index * 1000, end=index * 1000 + 500, check_ids=["json"],
                             scenario="json_c1") for index in range(1, 4)), tool("tool", "tools", 7000), generation(start=8000, end=9000))
    exported = report_export.performance_selections(value)
    embedded = {key.split("|", 1)[1] for key in exported["keys"]}
    named = {row["action_window"] for item in exported["values"] for target in item["targets"]
             for result in target["summaries"].values() for row in result["metrics"].values() if row.get("action_window")}
    assert named == {"full:generation"} and named <= embedded
    assert exported["errors"] == {"t|full:tools": report_export.WINDOW_NOT_EMBEDDED}


def test_arrival_advice_names_an_arrival_window_or_a_setting_that_is_off():
    window = "full:gateway_access"
    value = run(gateway(), load("load", "constant", scheduled=True), enabled=["constant"])
    assert NAMED.fullmatch(rows(value, window)["client_wait"]["action"])[1].startswith("Load test")
    held = load("load", "concurrent")
    for enabled, action in ((["concurrent"], ENABLE_CONSTANT), (["concurrent", "constant"], None), (["poisson"], None)):
        found = rows(run(gateway(), held, enabled=enabled), window)
        assert [found[key]["action"] for key in ARRIVAL_KEYS] == [action] * 4, enabled


def test_burst_window_does_not_suggest_enabling_constant_arrivals_twice():
    burst = load("load", "bursts", scheduled=True)
    for enabled, action in ((["bursts"], ENABLE_CONSTANT), (["bursts", "constant"], None)):
        value = run(burst, enabled=enabled)
        assert rows(value, value.performance["targets"][0]["default_window"])["offered_rate"]["action"] == action


WORKLOADS = ("combinations", "mixed", "stress", "interference")
# A setting's name in the advice -> its place in the Load test settings.
SETTINGS = {"Input → output combinations": ("workloads", "combinations"), "Constant arrivals": ("patterns", "constant"),
            "Bursts": ("patterns", "bursts")}
CHANGE = re.compile(rf"(enable|disable) ({'|'.join(SETTINGS)})(?: \(load_test\.([a-z_.]+)\.enabled\))?", re.I)


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("workloads, patterns", [
    (workloads, patterns)
    for workloads in (["interference"], ["combinations"], ["mixed"], ["stress"], ["combinations", "interference"])
    for size in range(5) for patterns in itertools.combinations(PATTERNS, size)
    if patterns or workloads == ["interference"]  # Giraffe requires a pattern for the other workloads.
], ids=lambda names: "+".join(names) or "none")
def test_following_the_arrival_advice_produces_the_measure(monkeypatch, workloads, patterns):
    """In every Load test selection, a missing arrival measure names a window that has it or the settings that give it."""
    chosen = {"workloads": {name: {"enabled": name in workloads} for name in WORKLOADS},
              "patterns": {name: {"enabled": name in patterns} for name in PATTERNS} | {"rates": [5]}}
    chosen["workloads"]["combinations"]["selected"] = ["short_short"]
    chosen["workloads"]["mixed"]["selected"] = ["short_short", "medium_short"]
    chosen["workloads"]["stress"].update(cases=["long_short"], min_output_percent=1)
    chosen["patterns"]["concurrent"]["levels"] = [2]
    chosen["patterns"]["bursts"].update(size=2, first_seconds=0, gap_seconds=.5)

    def measures(settings):
        """Each window's arrival measures; those the Load test owns are read only in its windows."""
        with monkeypatch.context() as patch:
            value = _suite(patch, _load_config(settings["patterns"], settings["workloads"], checks=["generation", "load"]), load=True)
        assert_window_advice(value)
        return [(window["id"], key, _summary(value, window["id"])["metrics"][key])
                for window in build_performance(value)["targets"][0]["windows"]
                for key in (*ARRIVAL_KEYS, *(("offered_rate", "highest_acceptable_rate") if "load" in window["check_ids"] else ()))]

    followed = {}
    for window, key, row in measures(chosen):
        if row["value"] is not None or NAMED.fullmatch(row["action"] or ""):
            continue
        advice = row["action"] or ""
        assert (changes := CHANGE.findall(advice)), (window, key, advice)
        assert len(advice) <= LIMITS["action"]
        assert not (key in ARRIVAL_KEYS and "bursts" in patterns and "Constant" in advice), "bursts have arrival delays too"
        if advice not in followed:
            settings = copy.deepcopy(chosen)
            for verb, name, path in changes:
                group, item = SETTINGS[name]
                assert path in ("", f"{group}.{item}"), advice
                assert settings[group][item]["enabled"] is (verb.lower() == "disable"), advice
                settings[group][item]["enabled"] = verb.lower() == "enable"
            followed[advice] = {key for _, key, row in measures(settings) if row["value"] is not None}
        assert key in followed[advice], (window, key, advice)


def test_interference_without_a_comparison_points_to_the_load_results():
    value = run(load("load", "concurrent", load_point={"point_id": load_point_id(), "pattern": "interference",
                                                       "type": "interference"}))
    found = rows(value, value.performance["targets"][0]["default_window"])
    assert found["decode_interference"]["action"] == "Open the Load test results."


def test_plain_text_generation_window_is_named_only_with_an_itl_value():
    unverified = {"workload": {"token_evidence": {"logprobs": "shape_unverified"}}}
    events = [{"kind": "answer", "at_ms": at, "read_id": at, "token_count": 5} for at in (10, 100)]
    tool = record("tool", **{**PACE_BASE, **unverified, "check_ids": ["tools"], "scenario": "tools"})
    timed = generation(output_events=events, workload={"token_evidence": {"logprobs": "supported"}})
    for other, has_value in ((timed, True), (generation(), False)):
        value = run(tool, other)
        assert (rows(value, "full:generation")["itl"]["value"] is not None) is has_value
        action = rows(value, "full:tools")["itl"]["action"]
        assert action == (f'Choose "{label(value, "full:generation")}" in the Measurement menu.' if has_value else None)


@pytest.mark.parametrize("updates", [
    {"status": "failed", "valid": False, "http_status": 429},
    {"status": "cancelled", "valid": False, "intentional": True, "error_code": "intentional_cancellation"}])
def test_error_rate_without_evaluated_requests_points_to_outcomes(updates):
    limited = record("limited", check_ids=["correctness"], scenario="correctness_c1", **updates)
    found = rows(run(limited, generation()), "full:correctness_c1")["error_rate"]
    assert found["value"] is None and found["action"] == "See Outcomes for how these requests ended."
    assert summary(report([]))["metrics"]["error_rate"]["action"] == "Rerun with more requests."


def test_all_timed_out_stage_is_never_told_to_run_longer():
    value = identity_report("load", "constant")
    value.requests = [value.requests[0].model_copy(update={"status": "timeout", "valid": False, "first_output_ms": None})]
    value.performance = build_performance(value)
    for window in value.performance["targets"][0]["windows"]:
        text = json.dumps([row["action"] for row in rows(value, window["id"]).values() if row["value"] is None])
        assert "engthen" not in text and "load duration" not in text


@pytest.mark.usefixtures("local_tokenizer")
def test_pooled_goodput_names_a_stage_that_has_it(monkeypatch):
    config = _load_config({"concurrent": {"enabled": True, "levels": [1, 2]}, "constant": {"enabled": False}})
    config.load_test.pass_criteria.max_completion_ms = 1000
    value = _suite(monkeypatch, config, load=True)
    named = assert_window_advice(value)
    full, = (window for window in build_performance(value)["targets"][0]["windows"] if window["kind"] == "full")
    row = _summary(value, full["id"])["metrics"]["goodput"]
    assert row["reason"] == "Separate load-point rates are not pooled."
    assert named[full["id"], "goodput"].startswith("stage:")
    # Without recorded stage windows the points are still pooled, and there is nothing to choose.
    value.observations["targets"][full["target"]].pop("schedule_transitions")
    assert _summary(value, full["id"])["metrics"]["goodput"]["action"] == "Open the Load test results."


def test_search_reads_each_other_workload_once_and_no_stages(monkeypatch):
    # Held concurrency never has an arrival delay, so the search runs to its end.
    value = run(gateway(), load("load", "concurrent"), generation(), record("json", start=9000, end=9500, check_ids=["json"],
                                                                         scenario="json_c1"))
    value.observations["targets"] = {"t": identity_report().observations["targets"]["t"]}
    calls, original = [], performance._window_summary
    monkeypatch.setattr(performance, "_window_summary",
                        lambda *args, **options: calls.append(args[2]["id"]) or original(*args, **options))
    build_performance(value, target="t", window="full:gateway_access")
    assert calls[0] == "full:gateway_access" and len(calls) == len(set(calls)) == 4
    assert all(window.startswith("full:") for window in calls)


@pytest.mark.parametrize("schema", [8, 9])  # Main saved this advice under both.
def test_saved_report_with_earlier_advice_is_explained_again(schema):
    value = run(gateway())
    raw = value.model_dump(mode="json")
    raw["performance"]["performance_schema"] = schema
    raw["performance"]["targets"][0]["summaries"]["full:gateway_access"]["metrics"]["tpot"]["action"] = (
        "Choose a streamed workload in the Measurement menu.")
    loaded = RunReport.model_validate(raw)
    assert summary(loaded)["metrics"]["tpot"]["action"] is None
    assert not assert_window_advice(loaded)
