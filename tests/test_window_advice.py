"""Advice for a missing measure never sends the user to a window that cannot show it (#259)."""
import json
from itertools import product

import pytest

from giraffe import performance
from giraffe.models import CHECK_NAMES, RunReport
from giraffe.performance import build_performance
from tests.test_performance import report, summary
from tests.test_stage_invariants import _load_config, _suite, _summary
from tests.test_unavailable_explanations import (PACE_BASE, _coverage_reports, identity_report, issue_report,
                                                 load_point_id, record)
from tests.window_advice import assert_window_advice

PATTERNS = {"concurrent": {"enabled": False}, "constant": {"enabled": False}, "poisson": {"enabled": False},
            "bursts": {"enabled": False}}
ARRIVAL_KEYS = ("client_wait", "dispatch_delay", "arrival_first_output", "arrival_completion")


def run(*records, checks=None, target="t", **extra):
    selected = list(dict.fromkeys(checks or [check for row in records for check in row.check_ids]))
    value = report(list(records), config={"targets": [{"name": target}], "checks": selected, "stream": True,
                                          "load_test": {"patterns": PATTERNS}}, **extra)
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


def test_window_of_the_check_a_measure_is_named_after_comes_first():
    json_reply = record("json", start=2000, end=2500, check_ids=["json"], scenario="json_c1", score=True)
    checks = ["generation", "json", "correctness"]
    found = rows(run(generation(start=0, end=1000), json_reply, checks=checks), "full:generation")
    assert found["structured_correctness"]["action"] == (
        'Choose "JSON correctness · full run (0.00–0.50 s, 1 requests)" in the Measurement menu.')
    # The JSON window scores its replies too, so it answers when no Answer correctness window does.
    assert found["correctness"]["action"] == found["structured_correctness"]["action"]
    answers = record("answers", start=4000, end=4500, check_ids=["correctness"], scenario="correctness_c1", score=True)
    found = rows(run(generation(start=0, end=1000), json_reply, answers, checks=checks), "full:generation")
    assert found["correctness"]["action"].startswith('Choose "Answer correctness')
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


CONSTANT = "Constant arrivals (load_test.patterns.constant.enabled)"
REQUIRES = {**dict.fromkeys(ARRIVAL_KEYS, f"{CONSTANT}, Poisson arrivals or Bursts"),
            "offered_rate": f"{CONSTANT} or Poisson arrivals",
            "highest_acceptable_rate": f"{CONSTANT} or Poisson arrivals without Bursts,"}


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("workload, patterns, measured", [
    # What the advice says each measure requires is what the load executor needs to record it.
    ("combinations", ["constant"], set(REQUIRES)),
    ("combinations", ["concurrent", "poisson"], set(REQUIRES)),
    ("combinations", ["constant", "bursts"], {*ARRIVAL_KEYS, "offered_rate"}),
    ("combinations", ["concurrent", "constant", "bursts"], {*ARRIVAL_KEYS, "offered_rate"}),
    ("combinations", ["concurrent", "bursts"], set(ARRIVAL_KEYS)),
    ("combinations", ["concurrent"], set()),
    ("interference", ["constant", "bursts"], set()),
], ids=lambda value: value if isinstance(value, str) else "+".join(value) if isinstance(value, list) else "")
def test_missing_arrival_measure_names_a_window_or_what_it_requires(monkeypatch, workload, patterns, measured):
    settings = {name: {"enabled": name in patterns} for name in PATTERNS} | {"rates": [5]}
    settings["concurrent"]["levels"] = [2]
    settings["bursts"].update(size=2, first_seconds=0, gap_seconds=.5)
    config = _load_config(settings, {name: {"enabled": name == workload} for name in ("combinations", "interference")},
                          checks=["generation", "load"])
    value = _suite(monkeypatch, config, load=True)
    named = assert_window_advice(value)
    found = set()
    for window in build_performance(value)["targets"][0]["windows"]:
        metrics = _summary(value, window["id"])["metrics"]
        for key in REQUIRES if "load" in window["check_ids"] else ARRIVAL_KEYS:
            if metrics[key]["value"] is not None:
                found.add(key)
            elif (window["id"], key) not in named:
                assert key not in measured, (window["id"], key, metrics[key]["action"])
                assert metrics[key]["action"] == f"Load test records this only with {REQUIRES[key]} and never for interference."
    assert found == measured


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("checks, recorder, keys", [
    (["generation", "load", "multi_user"], "multi_user", {*ARRIVAL_KEYS, "offered_rate"}),
    (["generation", "multi_user"], "multi_user", {*ARRIVAL_KEYS, "offered_rate", "drops", "correctness"}),
    (["generation", "sessions"], "sessions", {"client_wait", "correctness"}),
    (["generation", "sessions", "multi_user"], "multi_user", {*ARRIVAL_KEYS[1:], "offered_rate", "drops"}),
], ids=["load and users", "users", "conversations", "conversations and users"])
def test_measure_that_another_check_recorded_names_its_window(monkeypatch, checks, recorder, keys):
    from tests.test_multi_user_scenarios import PROFILE

    users = {"levels": [2], "scenarios": ["arrivals"], "profile": PROFILE, "duration_seconds": .1, "think_time_seconds": {"values": [.01]}}
    config = _load_config({"concurrent": {"enabled": True, "levels": [1]}, "constant": {"enabled": False}},
                          checks=checks, concurrency=8, **({"multi_user": users} if "multi_user" in checks else {}))
    value = _suite(monkeypatch, config, load="load" in checks)
    named = assert_window_advice(value)
    owners = {window["id"]: window["check_ids"] for window in build_performance(value)["targets"][0]["windows"]}
    for window, own in owners.items():
        if own in (["generation"], ["load"]):
            assert {key for key in keys if own == ["generation"] or key != "correctness"
                    if recorder in owners.get(named.get((window, key)), ())} == keys, (window, named)
        elif own == ["sessions"] and recorder == "multi_user":
            assert all((window, key) in named for key in keys), (window, named)
        # Only Load test judges a rate acceptable, and this one held a fixed concurrency.
        assert (window, "highest_acceptable_rate") not in named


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


def test_named_window_replaces_long_advice_and_commands_but_keeps_every_count():
    codes = ("tool_call", "tool_call", "short_answer", "final_only_usage")
    tools = [record(str(i), check_ids=["tools"], scenario="tools", recorded=False,
                    missing_reasons={"generation_pace": code}) for i, code in enumerate(codes)]
    fallback = rows(run(*tools), "full:tools")["generation_pace"]
    assert fallback["action_commands"] == ["--checks tools,generation"]
    assert "--checks tools,generation" in fallback["full_action"]
    answer = record("answer", **PACE_BASE, check_ids=["correctness"], scenario="correctness_c1")
    value = run(*tools, answer)
    result = summary(value, window="full:tools")
    for group in ("metrics", "distributions"):
        row = result[group]["generation_pace"]
        assert row["full_reason"] == fallback["full_reason"]
        assert row["action_window"] == "full:correctness_c1"
        assert row["action"] == f'Choose "{label(value, "full:correctness_c1")}" in the Measurement menu.'
        assert "full_action" not in row and "action_commands" not in row


def test_token_timing_and_reasoning_that_another_check_recorded_name_its_window():
    events = [{"kind": "answer", "at_ms": at, "read_id": at, "token_count": 5} for at in (10, 100)]
    unverified = record("tool", **{**PACE_BASE, "check_ids": ["tools"], "scenario": "tools", "tool_calls": [{"function": {"name": "test"}}],
                                   "workload": {"token_evidence": {"logprobs": "shape_unverified"}}})
    answer = record("answer", **{**PACE_BASE, "start": 2000, "end": 3000, "check_ids": ["correctness"], "scenario": "correctness_c1",
                                 "output_events": events, "workload": {"token_evidence": {"logprobs": "supported"}}})
    thought = record("thought", **{**PACE_BASE, "start": 4000, "end": 5500, "check_ids": ["json"], "scenario": "json_c1",
                                   "reasoning": "private thought", "first_reasoning_ms": 5, "reasoning_tokens": 3})
    value = run(unverified, answer, thought)
    named = assert_window_advice(value)
    for key in ("itl", "tpot_direct", "tpot", "generation_pace"):
        assert named["full:tools", key] == "full:correctness_c1", key
    assert named["full:tools", "first_reasoning"] == named["full:correctness_c1", "first_reasoning"] == "full:json_c1"
    # Without a window that has it, the advice is still to run the check that would.
    assert rows(run(unverified), "full:tools")["itl"]["action"].startswith("Run a plain-text Generation check: ")


ENDINGS = ("tool_calls", "stop", "length", None)  # None: the stream breaks off, so the reply fails.


def tool_replies(stream):
    """What the client records for a tool call: with or without text and arguments, by request kind and by ending."""
    from tests.test_client import run_virtual, setup_client, spec, tool_call, tool_event

    kinds = {"tool": {"scorer": "tool"},
             "question": {"scorer": "contains", "expected": "x", "workload": {"request_source": "request_pack"}},
             "other": {"scorer": "contains", "expected": "x"}}
    usage = {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17}
    for kind, text, arguments, ending in product(kinds, ("", "Let me check."), ("", '{"city":"Delhi"}'), ENDINGS):
        call = tool_call(arguments=arguments)
        if stream:
            answer = {"chunks": [*([tool_event({"content": text})] if text else []), tool_event({"tool_calls": [call]}),
                                 *([tool_event({}, ending), f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode(),
                                    b"data: [DONE]\n\n"] if ending else [])]}
        else:
            message = {"content": text, "tool_calls": [{key: call[key] for key in ("id", "type", "function")}]}
            answer = {"body": {"choices": [{"index": 0, "message": message, "finish_reason": ending}], "usage": usage}}
        with pytest.MonkeyPatch.context() as patch:
            async def scenario():
                client, _, _ = setup_client(patch, **answer, stream=stream)
                async with client:
                    return await client.execute(spec(**kinds[kind]))
            reply = run_virtual(patch, scenario())
        name = "-".join((kind, text and "text", arguments and "arguments", ending or "cut"))
        assert reply.valid is bool(ending and (kind == "tool" or text or kind == "question" and ending != "length")), name
        yield reply.model_copy(update={"id": name, "target": "t", "check_ids": ["tools"], "scenario": name})


@pytest.mark.parametrize("stream", [True, False])
def test_tool_call_replies_keep_their_advice_however_they_end_and_are_saved(tmp_path, stream):
    from giraffe.cli_parser import load_report
    from giraffe.report_stream import expanded_report_chunks
    from giraffe.reporting import write_report

    answer = record("answer", **{**PACE_BASE, "start": 2000, "end": 3000, "check_ids": ["correctness"], "scenario": "correctness_c1"})
    replies = list(tool_replies(stream))
    live = run(*replies, answer)
    advice = {reply.id: {key: (row["value"], row["reason"], row["action"]) for key, row in rows(live, f"full:{reply.id}").items()}
              for reply in replies}
    named = assert_window_advice(live)
    for reply in replies:
        window = f"full:{reply.id}"
        if not reply.valid:  # A reply that failed keeps the failure as its reason.
            assert "Tool-call replies" not in str(advice[reply.id]), reply.id
            continue
        keys = [*(("tpot", "generation_pace") if stream else ()), *(() if reply.output else ("completion_tail",)),
                *(("answer_streaming",) if stream and not reply.output else ())]
        for key in keys:
            assert named[window, key] == "full:correctness_c1", (window, key)
        assert "buffer" not in str(advice[reply.id]), reply.id
    for retention in ("all", "failures", "none"):
        live.manifest["config"]["retention"] = retention
        write_report(live, tmp_path / retention)
        path = tmp_path / retention / "report.json"
        saved = load_report(path)
        assert retention == "all" or not any(reply.tool_calls for reply in saved.requests if reply.valid)
        for reply in replies:
            found = {key: (row["value"], row["reason"], row["action"]) for key, row in rows(saved, f"full:{reply.id}").items()}
            assert found == advice[reply.id], (retention, reply.id)
        assert json.loads("".join(expanded_report_chunks(path)))["performance"] == saved.performance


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


def test_export_reads_each_window_once_for_advice(monkeypatch):
    from giraffe import report_export

    value = run(gateway(), generation(), *[record(f"json{index}", start=9000 + index * 1000, end=9000 + index * 1100,
                                                  check_ids=["json"], scenario=f"json_c{index}") for index in range(1, 6)])
    # The other target has the same window ids, without a value in its Generation window.
    value.requests += [record(row.id + "_u", **{**row.model_dump(exclude={"id"}), "target": "u", "output_tokens": None,
                                                "completion_tokens": None}) for row in value.requests]
    value.manifest["config"]["targets"].append({"name": "u"})
    value.performance = build_performance(value)
    alone = {(target, window["id"]): build_performance(value, target=target, window=window["id"])["targets"][0]["summaries"]
             for target in ("t", "u") for window in build_performance(value, target=target)["targets"][0]["windows"]}
    searched, original = [], performance._window_summary

    def counted(*args, **options):
        if options.get("values_only"):
            searched.append((args[1], args[2]["id"]))
        return original(*args, **options)
    monkeypatch.setattr(performance, "_window_summary", counted)
    exported = report_export.performance_selections(value)
    assert sorted(searched) == sorted(alone)
    for (target, window), summaries in alone.items():
        assert exported["values"][exported["keys"][f"{target}|{window}"]]["targets"][0]["summaries"] == summaries


@pytest.mark.parametrize("schema", [8, 9, 10, 11, 12])
@pytest.mark.parametrize("versioned", [True, False])
def test_saved_report_with_earlier_advice_is_explained_again(schema, versioned):
    value = run(gateway())
    raw = value.model_dump(mode="json")
    if not versioned:
        raw.pop("schema_version")
    raw["performance"]["performance_schema"] = schema
    raw["performance"]["targets"][0]["summaries"]["full:gateway_access"]["metrics"]["tpot"]["action"] = (
        "Choose a streamed workload in the Measurement menu.")
    loaded = RunReport.model_validate(raw)
    assert summary(loaded)["metrics"]["tpot"]["action"] is None
    assert not assert_window_advice(loaded)
