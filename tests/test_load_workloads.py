"""Each selected Load test workload has its own verdict, finding and key results, worded once in Python (#235)."""

import json
import re
from copy import deepcopy

import pytest

from giraffe import clock, load_test
from giraffe.ci_output import _md_lines
from giraffe.display_format import display_width, number
from giraffe.models import RunConfig
from giraffe.runner import _Run
from giraffe.summary_model import build_run_summary
from giraffe.summary_text import key_result_text
from giraffe.terminal_summary import Terminal, summary_lines
from tests.summary_fixtures import Stream, check, report
from tests.test_concurrent_load import run_load_virtual
from tests.test_load_test_phase_a import Client, values
from tests.test_ux_results import run_render_checks


def evidence(*, baseline=(5, 900, 120), probe=(5, 1800, 450), slowdown=2.0, first_slowdown=3.75):
    return {"baseline": {"matched_count": baseline[0], "completion_median_ms": baseline[1],
                         "first_answer_median_ms": baseline[2]},
            "probe": {"matched_count": probe[0], "completion_median_ms": probe[1], "first_answer_median_ms": probe[2]},
            "slowdown": slowdown, "first_answer_slowdown": first_slowdown}


def group_fields(**overrides):
    """The saved group fields a level row reads; times and rates all differ, so a swapped field changes the row."""
    return {"first_answer_p95_ms": 61.4, "completion_p95_ms": 1287.6, "completed_requests_per_second": 12.345,
            "aggregate_output_tokens_per_second": 98.7, "dispatched": 9, "completed": 9, "valid": 9, **overrides}


FIGURES = "61 / 1,288 ms · 12.35 req/s · 98.7 tok/s · 9 valid"
LEGEND = "    Rows: p95 first answer / completion · completed req/s · output tok/s · valid"


def load_check(monkeypatch, *, combinations=True, mixed=True, interference="short_during_long", levels=(1, 4),
               rates=(2,), statuses=None, evidence_by_level=None, min_valid=5, patterns=None, points=None, groups=None):
    """A Load test result over real test points; ``statuses`` maps point ids to (status, reason_code).

    ``points`` maps point ids to field overrides and ``groups`` to one dict of overrides per result group."""
    overrides, group_overrides = points or {}, groups or {}
    data = values()
    data["load_test"]["workloads"] = {
        "combinations": {"enabled": combinations, "selected": ["short_short", "long_short"]},
        "mixed": {"enabled": mixed, "selected": ["short_short", "long_short"]},
        "interference": {"enabled": bool(interference), "mode": interference or "long_input_during_short",
                         "max_slowdown": 1.5},
    }
    data["load_test"]["patterns"] = {"concurrent": {"enabled": True, "levels": list(levels)},
                                     "constant": {"enabled": bool(rates)}, "rates": list(rates or [1]), **(patterns or {})}
    data["load_test"]["pass_criteria"]["min_valid_responses"] = min_valid
    config = RunConfig.model_validate(data)
    run = _Run(config, None, None)
    points = deepcopy(load_test.test_points(config.load_test))
    for point in points:
        status, code = (statuses or {}).get(point["id"], ("pass", None))
        point.update(status=status, reason_code=code, reason=f"{point['id']} {status}")
        if point["type"] == "interference":
            comparison = {"mode": point["interference_mode"], **(evidence_by_level or {}).get(point["level"], {})}
            comparison["slowdown_text"], comparison["slowdown_limit_text"] = load_test._completion_slowdown_values(
                comparison.get("slowdown"), config.load_test.workloads.interference.max_slowdown,
            )
            point["interference"] = comparison
        shapes = load_test.point_shapes(config.load_test, point)
        point["groups"] = [
            group_fields(shape=shape, status=status, reason_code=code, reason=point["reason"]) | extra
            for shape, extra in zip(shapes, group_overrides.get(point["id"], [{}] * len(shapes)), strict=True)]
        point.update(cut_short=False, **{key: sum(group[key] for group in point["groups"]) for key in ("dispatched", "valid")})
        point.update(overrides.get(point["id"], {}))
    target = config.targets[0]
    run.observations[target.name]["load_test"] = {"points": points, "context_windows": {target.name: 4096}}

    def assessed_reason_params(_run, _target, settings, point, _rows):
        if point["reason_code"] == "comparison":
            return {"causes": ["interference_not_exercised"]}
        if point["reason_code"] == "interference_slowdown":
            return {"slowdown": point["interference"]["slowdown"],
                    "max_slowdown": settings.workloads.interference.max_slowdown}
        return {}

    monkeypatch.setattr(load_test, "_assess_point", assessed_reason_params)
    monkeypatch.setattr(load_test, "publish_point", lambda *args: None)
    return load_test.result(run, config.targets[0])


def texts(workload):
    return [key_result_text(line) for line in workload["key_results"]]


def test_each_workload_has_its_own_verdict_finding_and_accepted_values(monkeypatch):
    result = load_check(monkeypatch, statuses={
        "load_primary_mixed_mixed_concurrent_c4": ("fail", "error_rate"),
        "load_primary_mixed_mixed_constant_r2": ("inconclusive", "insufficient_responses")},
        evidence_by_level={4: evidence()})
    workloads = result.metrics["workloads"]
    assert [w["id"] for w in workloads] == ["combinations", "mixed", "interference"]
    assert [w["title"] for w in workloads] == ["Input → output combinations", "Mixed traffic",
                                               "Short request during an active long answer"]
    assert set(workloads[0]) == {"id", "title", "status", "reason", "key_results"}
    combinations, mixed, interference = workloads
    # Each verdict and finding covers only its own workload's conditions; next steps stay in the check summary.
    assert (combinations["status"], combinations["reason"]) == ("pass", "6 of 6 load conditions passed.")
    assert mixed["status"] == "fail" and result.status == "fail"
    assert mixed["reason"].startswith("2 of 3 load conditions did not pass (1 fail, 1 unfinished)")
    assert result.finding_summary.startswith("2 of 10 load conditions did not pass")
    assert (interference["status"], interference["reason"]) == ("pass", "1 of 1 load conditions passed.")
    assert texts(combinations) == [
        "Highest accepted concurrency (tested): Short input → Short output 4 · Long input → Short output 4",
        "Highest accepted request rate (tested) · Constant: Short input → Short output 2 req/s · "
        "Long input → Short output 2 req/s"]
    # Mixed traffic has no request type; a scope without an accepted result is unconfirmed.
    assert texts(mixed) == ["Highest accepted concurrency (tested): 1",
                            "Highest accepted request rate (tested) · Constant: unconfirmed"]
    assert mixed["key_results"][0]["items"] == [{"name": "", "value_text": "1"}]
    # The same values highest_accepted keeps for baseline comparisons.
    assert {(row["type"], row["workload"], row["pattern"], row["value"]) for row in result.metrics["highest_accepted"]} >= {
        ("combinations", "short_short", "concurrent", 4), ("mixed", "mixed", "concurrent", 1)}


def test_blocked_workload_leads_with_the_blocker_even_when_more_conditions_are_unfinished(monkeypatch):
    result = load_check(monkeypatch, mixed=False, interference=None, rates=(), statuses={
        "load_primary_combinations_short_short_concurrent_c1": ("inconclusive", "measure_only"),
        "load_primary_combinations_short_short_concurrent_c4": ("inconclusive", "measure_only"),
        "load_primary_combinations_long_short_concurrent_c1": ("blocked", "context_exceeded"),
    })
    workload, = result.metrics["workloads"]
    assert workload["status"] == result.status == "blocked"
    assert "exceeds the endpoint context window" in workload["reason"] == result.finding_summary
    assert "No latency acceptance limit configured" in result.detail


def test_short_during_long_key_results_name_matched_counts_and_the_compared_medians(monkeypatch):
    result = load_check(monkeypatch, combinations=False, mixed=False, rates=(),
                        evidence_by_level={4: evidence(baseline=(0, None, 120), probe=(3, 2700, 450), slowdown=None)})
    (workload,) = result.metrics["workloads"]
    assert workload["title"] == "Short request during an active long answer"
    # A measured 0 stays 0, a missing median or slowdown is unknown, never 0; the limit is always shown.
    assert texts(workload) == [
        "Matched short answers: alone 0 · during a long answer 3 · need 5",
        "Completion median: alone unknown · during a long answer 2,700 ms · slowdown unknown · limit 1.5×",
        "First answer median: alone 120 ms · during a long answer 450 ms · slowdown 3.75×"]
    assert {"name": "alone", "value_text": "0"} in workload["key_results"][0]["items"]


def test_several_interference_levels_are_prefixed_and_unmeasured_levels_stay_unknown(monkeypatch):
    result = load_check(monkeypatch, combinations=False, mixed=False, rates=(), interference="long_input_during_short",
                        levels=(2, 4), evidence_by_level={2: evidence(slowdown=1.2)},
                        statuses={"load_primary_interference_c4": ("inconclusive", "comparison")})
    (workload,) = result.metrics["workloads"]
    assert workload["title"] == "Long input during an active short stream"
    assert texts(workload) == [
        "At 2 concurrent requests · Passed · Matched short answers: alone 5 · with a long request 5 · need 5",
        "Completion median: alone 900 ms · with a long request 1,800 ms · slowdown 1.20× · limit 1.5×",
        "At 4 concurrent requests · Inconclusive · Matched short answers: alone unknown · with a long request unknown · need 5",
        "Completion median: alone unknown · with a long request unknown · slowdown unknown · limit 1.5×"]


def test_interference_summary_distinguishes_failed_and_inconclusive_levels_above_limit(monkeypatch):
    result = load_check(monkeypatch, combinations=False, mixed=False, rates=(), levels=(2, 4), statuses={
        "load_primary_interference_c2": ("fail", "interference_slowdown"),
        "load_primary_interference_c4": ("inconclusive", "incomparable_short_work"),
    }, evidence_by_level={
        2: evidence(),
        4: {**evidence(probe=(6, 2700, 600), slowdown=3.0, first_slowdown=5.0),
            "work_comparison": {"qualified": False, "reason": "Short answers differed in output length."}},
    })

    (workload,) = result.metrics["workloads"]
    assert result.status == workload["status"] == "fail"
    assert texts(workload) == [
        "At 2 concurrent requests · Failed · Matched short answers: alone 5 · during a long answer 5 · need 5",
        "Completion median: alone 900 ms · during a long answer 1,800 ms · slowdown 2.00× · limit 1.5×",
        "First answer median: alone 120 ms · during a long answer 450 ms · slowdown 3.75×",
        "At 4 concurrent requests · Inconclusive · Matched short answers: alone 5 · during a long answer 6 · need 5",
        "Completion median: alone 900 ms · during a long answer 2,700 ms · slowdown 3.00× · limit 1.5×",
        "First answer median: alone 120 ms · during a long answer 600 ms · slowdown 5.00×",
    ]


def test_short_during_long_conditions_are_named_by_their_own_setup(monkeypatch):
    point = load_test.test_points(RunConfig.model_validate({**values(), "load_test": {
        "workloads": {"combinations": {"enabled": False}, "interference": {"enabled": True, "mode": "short_during_long"}},
        "patterns": {"concurrent": {"levels": [2]}}}}).load_test)[0]
    assert load_test.point_short_label(point).startswith("Short request during an active long answer · ")
    assert load_test.point_label(point).startswith("Short request during an active long answer · ")
    assert load_test.workload_title("interference") == "Long input during an active short stream"


def summary_text(result, *, encoding="utf-8"):
    summary = build_run_summary(report([check("access", "pass"), result], overall=result.status))
    term = Terminal(Stream(encoding=encoding))
    term.width = 200  # no wrapping: compare whole lines
    return term.render(summary_lines(summary, term)), "\n".join(_md_lines(summary))


def test_terminal_and_ci_show_each_workload_right_after_the_checks(monkeypatch):
    result = load_check(monkeypatch, statuses={"load_primary_mixed_mixed_concurrent_c4": ("fail", "error_rate")},
                        evidence_by_level={4: evidence()})
    terminal, markdown = summary_text(result)
    lines = terminal.splitlines()
    checks, start = lines.index("Checks · 1 need attention"), lines.index("Load test workloads")
    # Directly after the Checks block: one blank line, no other section between.
    assert lines[checks + 1:start].count("") == 1 and lines[start - 1] == ""
    body = lines[start + 1:lines.index("", start)]
    assert body == [
        "  Input → output combinations: Passed · 6 of 6 load conditions passed.",
        "    Highest accepted concurrency (tested): Short input → Short output 4 · Long input → Short output 4",
        "    Highest accepted request rate (tested) · Constant: Short input → Short output 2 req/s · Long input → Short output 2 req/s",
        LEGEND,
        "    Short input → Short output",
        f"      1 concurrent: Passed · {FIGURES}",
        f"      4 concurrent: Passed · {FIGURES}",
        f"      2 req/s · Constant: Passed · {FIGURES}",
        "    Long input → Short output",
        f"      1 concurrent: Passed · {FIGURES}",
        f"      4 concurrent: Passed · {FIGURES}",
        f"      2 req/s · Constant: Passed · {FIGURES}",
        "  Mixed traffic: Failed · 1 of 3 load conditions fail: endpoint error allowance exceeded.",
        "    Highest accepted concurrency (tested): 1",
        "    Highest accepted request rate (tested) · Constant: 2 req/s",
        LEGEND,
        "    1 concurrent: Passed · 18 valid",
        f"      Short input → Short output: {FIGURES}",
        f"      Long input → Short output: {FIGURES}",
        "    4 concurrent: Failed · 18 valid · load_primary_mixed_mixed_concurrent_c4 fail",
        f"      Short input → Short output: {FIGURES}",
        f"      Long input → Short output: {FIGURES}",
        "    2 req/s · Constant: Passed · 18 valid",
        f"      Short input → Short output: {FIGURES}",
        f"      Long input → Short output: {FIGURES}",
        "  Short request during an active long answer: Passed · 1 of 1 load conditions passed.",
        "    Matched short answers: alone 5 · during a long answer 5 · need 5",
        "    Completion median: alone 900 ms · during a long answer 1,800 ms · slowdown 2.00× · limit 1.5×",
        "    First answer median: alone 120 ms · during a long answer 450 ms · slowdown 3.75×",
        "    4 concurrent: Passed · 18 valid · no single response time or throughput: this level compares two windows"]
    # CI Markdown: the same words, in the same place (after the check table and its evidence).
    md = markdown.splitlines()
    checks, heading = md.index("### Checks · 1 need attention"), md.index("### Load test workloads")
    assert checks < heading and not any(line.startswith("### ") for line in md[checks + 1:heading])
    end = heading + 2 + len(body)
    assert md[heading + 2:end] == [re.sub(r"^  ( *)", r"\1- ", line) for line in body]
    assert md[end] == "" and md[end + 1].startswith("### Performance")


def test_ascii_terminal_shows_interference_slowdown_multipliers(monkeypatch):
    result = load_check(monkeypatch, combinations=False, mixed=False, rates=(), evidence_by_level={4: evidence()})
    terminal, _ = summary_text(result, encoding="ascii")
    workload = terminal.split("Load test workloads\n", 1)[1].split("\n\n", 1)[0]

    assert "slowdown 2.00x . limit 1.5x" in workload
    assert "slowdown 3.75x" in workload


def test_narrow_terminal_wraps_key_results_between_parts_never_inside_one(monkeypatch):
    result = load_check(monkeypatch, evidence_by_level={4: evidence()})
    summary = build_run_summary(report([check("access", "pass"), result], overall=result.status))
    for width in (60, 72, 80, 100):
        term = Terminal(Stream())
        term.width = width
        lines = term.render(summary_lines(summary, term)).splitlines()
        start = lines.index("Load test workloads")
        body = lines[start + 1:lines.index("", start)]
        words = [word for line in body for word in line.split()]
        assert len(body) > 9 and "req/s" in words and "ms" in words
        for line in body:
            assert line.split()[0] not in ("req/s", "ms", "1.5×", "2.00×", "3.75×"), (width, line)
        for part in ("Long input → Short output 2 req/s", "during a long answer 1,800 ms", "slowdown 2.00×"):
            assert any(part in line for line in body), (width, part)


def test_a_single_workload_leaves_its_finding_to_the_check_row(monkeypatch):
    result = load_check(monkeypatch, mixed=False, interference=None,
                        statuses={"load_primary_combinations_short_short_concurrent_c4": ("fail", "error_rate")})
    (workload,) = result.metrics["workloads"]
    assert workload["reason"] == result.finding_summary
    terminal, markdown = summary_text(result)
    lines = terminal.splitlines()
    start = lines.index("Load test workloads")
    assert lines[start + 1:lines.index("", start)] == [
        "  Input → output combinations: Failed",
        "    Highest accepted concurrency (tested): Short input → Short output 1 · Long input → Short output 4",
        "    Highest accepted request rate (tested) · Constant: Short input → Short output 2 req/s · Long input → Short output 2 req/s",
        LEGEND,
        "    Short input → Short output",
        f"      1 concurrent: Passed · {FIGURES}",
        f"      4 concurrent: Failed · {FIGURES} · load_primary_combinations_short_short_concurrent_c4 fail",
        f"      2 req/s · Constant: Passed · {FIGURES}",
        "    Long input → Short output",
        f"      1 concurrent: Passed · {FIGURES}",
        f"      4 concurrent: Passed · {FIGURES}",
        f"      2 req/s · Constant: Passed · {FIGURES}"]
    md = markdown.splitlines()
    assert md[md.index("### Load test workloads") + 2] == "- Input → output combinations: Failed"


def level_rows(result, *, encoding="utf-8"):
    """The section's level lines at full width, after each workload's key results."""
    terminal, _ = summary_text(result, encoding=encoding)
    body = terminal.split("Load test workloads\n", 1)[1].split("\n\n", 1)[0].splitlines()
    return body[1 + len(result.metrics["workloads"][0]["key_results"]):]


def test_level_rows_show_each_verdict_with_its_figures_and_reason(monkeypatch):
    prefix = "load_primary_combinations_long_short_concurrent_c"
    result = load_check(monkeypatch, mixed=False, interference=None, rates=(), levels=(1, 2, 4), statuses={
        prefix + "2": ("fail", "error_rate"), prefix + "4": ("inconclusive", "insufficient_responses")}, groups={
        prefix + "4": [group_fields(first_answer_p95_ms=211, completion_p95_ms=433, completed_requests_per_second=5,
                                    aggregate_output_tokens_per_second=1234.5, dispatched=30, completed=25, valid=22)]})
    assert level_rows(result)[5:] == [
        "    Long input → Short output",
        f"      1 concurrent: Passed · {FIGURES}",
        f"      2 concurrent: Failed · {FIGURES} · {prefix}2 fail",
        f"      4 concurrent: Inconclusive · 211 / 433 ms · 5 req/s · 1,234.5 tok/s · 22 of 30 valid · {prefix}4 inconclusive"]


@pytest.mark.parametrize("fields,expected", [
    ({"aggregate_output_tokens_per_second": None},
     "61 / 1,288 ms · 12.35 req/s · tok/s unknown (answer token counts incomplete) · 9 valid"),
    ({"completed_requests_per_second": None}, "61 / 1,288 ms · req/s unknown · 98.7 tok/s · 9 valid"),
    # One answer in five minutes is slow, not zero.
    ({"completed_requests_per_second": 1 / 300, "aggregate_output_tokens_per_second": 2 / 300},
     "61 / 1,288 ms · 0.00333 req/s · 0.00667 tok/s · 9 valid"),
    ({"first_answer_p95_ms": None}, "unknown / 1,288 ms · 12.35 req/s · 98.7 tok/s · 9 valid"),
    ({"first_answer_p95_ms": None, "completion_p95_ms": None, "valid": 0},
     "response time unknown (no valid responses) · 12.35 req/s · 98.7 tok/s · 0 of 9 valid"),
    ({"completed": 0, "valid": 0, "completed_requests_per_second": 0.0}, "no completed responses · 0 of 9 valid"),
    ({"dispatched": 0, "completed": 0, "valid": 0}, "no requests sent"),
])
def test_missing_measurements_are_named_instead_of_shown_as_numbers(monkeypatch, fields, expected):
    point = "load_primary_combinations_short_short_concurrent_c1"
    result = load_check(monkeypatch, mixed=False, interference=None, rates=(), groups={point: [fields]})
    assert level_rows(result)[2] == f"      1 concurrent: Passed · {expected}"


def test_mixed_groups_carry_their_own_verdicts_only_when_they_differ(monkeypatch):
    prefix = "load_primary_mixed_mixed_concurrent_c"
    failed = {"status": "fail", "reason": "Too slow."}
    short = {"status": "inconclusive", "reason": "Too few valid responses."}
    unsent = {"dispatched": 0, "completed": 0, "valid": 0}
    result = load_check(monkeypatch, combinations=False, interference=None, rates=(), levels=(1, 2, 3, 4), statuses={
        prefix + "1": ("inconclusive", "insufficient_responses"), prefix + "2": ("fail", "timing"),
        prefix + "3": ("inconclusive", "insufficient_responses"), prefix + "4": ("fail", "timing"),
    }, groups={prefix + "2": [failed, {**short, "valid": 7}], prefix + "3": [{"status": "pass"}, {**short, **unsent}],
               prefix + "4": [{**failed, **unsent}, {**short, **unsent}]})
    assert level_rows(result) == [
        LEGEND,
        f"    1 concurrent: Inconclusive · 18 valid · {prefix}1 inconclusive",
        f"      Short input → Short output: {FIGURES}",
        f"      Long input → Short output: {FIGURES}",
        "    2 concurrent: Failed · 16 of 18 valid",
        f"      Short input → Short output: Failed · {FIGURES} · Too slow.",
        "      Long input → Short output: Inconclusive · 61 / 1,288 ms · 12.35 req/s · 98.7 tok/s · 7 of 9 valid · "
        "Too few valid responses.",
        "    3 concurrent: Inconclusive · 9 valid",
        f"      Short input → Short output: Passed · {FIGURES}",
        "      Long input → Short output: Inconclusive · no requests sent · Too few valid responses.",
        # Its group lines are skipped, so the reason stays on the level row.
        f"    4 concurrent: Failed · no requests sent · {prefix}4 fail"]


def test_interference_levels_show_no_single_figure_and_the_reason_they_stopped(monkeypatch):
    prefix = "load_primary_interference_c"
    truncated = {"status": "inconclusive", "reason": "Test truncated: time limit reached"}
    unsent = {**truncated, "dispatched": 0, "completed": 0, "valid": 0}
    cut = {"cut_short": True}
    result = load_check(monkeypatch, combinations=False, mixed=False, rates=(), levels=(2, 3, 4, 5, 6), statuses={
        prefix + "3": ("inconclusive", "time_limited"), prefix + "4": ("inconclusive", "time_limited"),
        prefix + "5": ("fail", "interference_slowdown"), prefix + "6": ("inconclusive", "comparison"),
    }, evidence_by_level={5: evidence()}, points={prefix + "3": cut, prefix + "4": cut, prefix + "5": cut, prefix + "6": cut},
        groups={prefix + "3": [{**truncated, "valid": 8}, truncated], prefix + "4": [unsent, unsent],
                prefix + "5": [truncated, truncated], prefix + "6": [{"status": "pass"}, {"status": "pass"}]})
    pooled = "valid · no single response time or throughput: this level compares two windows"
    assert level_rows(result) == [
        f"    2 concurrent: Passed · 18 {pooled}",
        f"    3 concurrent: Inconclusive · 17 of 18 {pooled} · stopped early · Test truncated: time limit reached",
        "    4 concurrent: Inconclusive · no requests sent · Test truncated: time limit reached",
        f"    5 concurrent: Failed · 18 {pooled} · stopped early · {prefix}5 fail",
        # No group is inconclusive: the level's own reason is the only one.
        f"    6 concurrent: Inconclusive · 18 {pooled} · stopped early · {prefix}6 inconclusive"]


def test_a_failed_level_that_was_cut_short_keeps_its_own_reason(monkeypatch):
    point = "load_primary_combinations_short_short_concurrent_c4"
    result = load_check(monkeypatch, mixed=False, interference=None, rates=(),
                        statuses={point: ("fail", "error_rate")}, points={point: {"cut_short": True}})
    assert level_rows(result)[3] == f"      4 concurrent: Failed · {FIGURES} · stopped early · {point} fail"


@pytest.mark.parametrize("patterns,labels", [
    ({"constant": {"enabled": True}, "rates": [1, 2.5]}, ["1 req/s · Constant", "2.5 req/s · Constant"]),
    ({"poisson": {"enabled": True}, "bursts": {"enabled": True, "size": 2, "first_seconds": 0, "gap_seconds": 0.5}, "rates": [2]},
     ["2 req/s · Poisson + bursts"]),
    ({"bursts": {"enabled": True, "size": 2, "first_seconds": 0, "gap_seconds": 0.5}}, ["Bursts only"]),
])
def test_arrival_levels_are_named_by_rate_and_pattern(monkeypatch, patterns, labels):
    result = load_check(monkeypatch, mixed=False, interference=None, rates=(),
                        patterns={"concurrent": {"enabled": False}, **patterns})
    assert level_rows(result)[2:2 + len(labels)] == [f"      {label}: Passed · {FIGURES}" for label in labels]


@pytest.mark.usefixtures("local_tokenizer")
def test_a_stopped_run_shows_measured_and_untested_levels(monkeypatch):
    config = RunConfig.model_validate(values())
    config.load_test.patterns.concurrent.levels = [1, 2, 4]
    target = config.targets[0]

    async def body():
        run = _Run(config, None, None)
        run.deadline = clock.monotonic() + 1.5
        await load_test.execute(run, target, Client((.01,)))
        return load_test.result(run, target)

    result = run_load_virtual(monkeypatch, body())
    group = result.metrics["points"][0]["groups"][0]
    legend, _, measured, cut, untested = level_rows(result)
    assert legend == LEGEND
    assert measured == (f"      1 concurrent: Passed · {number(group['first_answer_p95_ms'])} / "
                        f"{number(group['completion_p95_ms'])} ms · {number(group['completed_requests_per_second'], 2)} req/s · "
                        f"{number(group['aggregate_output_tokens_per_second'], 2)} tok/s · {group['valid']} valid")
    assert re.fullmatch(r"      2 concurrent: Inconclusive · .* ms · .* of \d+ valid · stopped early · Test truncated: .+", cut)
    assert re.fullmatch(r"      4 concurrent: Inconclusive · no requests sent · Test truncated: .+", untested)


@pytest.mark.usefixtures("local_tokenizer")
def test_a_shortened_level_says_so_when_its_reason_names_another_cause(monkeypatch):
    data = values()
    data["load_test"]["pass_criteria"]["max_completion_ms"] = 5
    config = RunConfig.model_validate(data)
    target = config.targets[0]

    async def body():
        run = _Run(config, None, None)
        run.deadline = clock.monotonic() + .35
        run.timing_health.windows.append({"start_ms": 0, "end_ms": 1000, "lag_ms": 950})
        await load_test.execute(run, target, Client((.01,)))
        return load_test.result(run, target)

    result = run_load_virtual(monkeypatch, body())
    (point,) = result.metrics["points"]
    assert point["cut_short"] and point["delivered_window_seconds"] < point["configured_window_seconds"]
    assert point["groups"][0]["reason_code"] == "client_delay"
    assert level_rows(result)[-1].endswith(
        " valid · stopped early · Client scheduling delay overlapped a response limit violation.")


def test_each_target_shows_its_own_levels_and_the_report_is_not_changed(monkeypatch):
    first = load_check(monkeypatch, mixed=False, interference=None, rates=(), levels=(1,))
    second = load_check(monkeypatch, mixed=False, interference=None, rates=(), levels=(1,), groups={
        "load_primary_combinations_short_short_concurrent_c1": [{"valid": 3}]})
    value = report([first.model_copy(update={"target": "a"}), second.model_copy(update={"target": "b"})], targets=("a", "b"))
    before = value.model_dump_json()
    term = Terminal(Stream())
    term.width = 200
    text = term.render(summary_lines(build_run_summary(value), term))
    a, b = text.split("Load test workloads · a\n")[1].split("Load test workloads · b\n")
    assert f"1 concurrent: Passed · {FIGURES}" in a and "3 of 9 valid" not in a
    assert "3 of 9 valid" in b.split("\n\n", 1)[0]
    assert value.model_dump_json() == before


def test_level_rows_render_in_ascii(monkeypatch):
    result = load_check(monkeypatch, mixed=False, interference=None, rates=())
    assert level_rows(result, encoding="ascii")[:3] == [
        LEGEND.replace("·", "."), "    Short input -> Short output",
        f"      1 concurrent: Passed . {FIGURES.replace('·', '.')}"]


@pytest.mark.parametrize("width", [60, 80])
def test_level_rows_wrap_between_figures_and_never_overflow(monkeypatch, width):
    point = "load_primary_combinations_short_short_constant_r1"
    result = load_check(monkeypatch, rates=(1,), evidence_by_level={4: evidence()}, statuses={point: ("fail", "error_rate")},
                        groups={point: [{"completed_requests_per_second": 1, "aggregate_output_tokens_per_second": None}]},
                        points={point: {"reason": "A response exceeded a per-response timing or generation-speed limit."}})
    term = Terminal(Stream())
    term.width = width
    summary = build_run_summary(report([check("access", "pass"), result], overall=result.status))
    text = term.render(summary_lines(summary, term))
    body = text.split("Load test workloads\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert max(map(display_width, body)) <= width
    for unit in ("61 / 1,288 ms", "12.35 req/s", "98.7 tok/s", "9 valid", "18 valid", "completed req/s",
                 "tok/s unknown (answer token counts incomplete)"):
        whole = " ".join(line.strip() for line in body).count(unit)
        assert whole and sum(line.count(unit) for line in body) == whole, unit
    # The level's rate and the rate it achieved are the same text; each keeps its own place.
    assert any(line.startswith("      1 req/s · Constant: Failed · 61 / 1,288 ms · 1 req/s") for line in body)
    if width == 80:
        assert LEGEND in body


def test_a_run_without_load_has_no_level_rows():
    summary = build_run_summary(report([check("access", "pass")]))
    term = Terminal(Stream())
    assert summary.load_workloads == {}
    assert "Rows:" not in term.render(summary_lines(summary, term)) + "\n".join(_md_lines(summary))


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_ui_and_saved_report_show_python_words_under_each_workload_heading(monkeypatch):
    result = load_check(monkeypatch, statuses={"load_primary_mixed_mixed_concurrent_c4": ("fail", "error_rate")},
                        evidence_by_level={4: evidence(baseline=(0, 900, 120))})
    metrics = json.loads(json.dumps(result.metrics))
    expected = {w["id"]: texts(w) for w in metrics["workloads"]}
    run_render_checks("const metrics=" + json.dumps(metrics) + ",expected=" + json.dumps(expected) + r''';
const html=renderLoadTestResults(metrics);
const sections=[...html.matchAll(/<section class="load-workload" data-load-workload="([a-z]+)" data-live-key="workload:\1">([\s\S]*?)(?=<section class="load-workload"|<p class="hint">p95)/g)];
assert.deepEqual(sections.map(m=>m[1]),['combinations','mixed','interference']);
const help=/<button type="button" class="field-info"[\s\S]*?<\/div>/g,plain=text=>text.replace(/<[^>]+>/g,'');
for(const [,type,body] of sections){
  const entry=metrics.workloads.find(w=>w.id===type);
  // One h3 per workload with its verdict; each condition below it as an h4 without the workload's name.
  assert.equal(body.match(/<h3>/g).length,1);assert(body.includes(`<h3>${entry.title}</h3><span class="status ${entry.status}"`));
  assert(body.includes(`<p>${entry.reason}</p>`));
  const keys=[...body.replace(help,'').matchAll(/<div class="highest-accepted">([\s\S]*?)<\/div>/g)].map(m=>plain(m[1]));
  assert.deepEqual(keys,expected[type]);
  const points=metrics.points.filter(p=>p.type===type);
  assert.deepEqual([...body.matchAll(/data-load-point="([^"]+)"/g)].map(m=>m[1]),points.map(p=>p.id));
  for(const point of points)assert(body.includes(`<h4>${loadPointResultLabel(point)}</h4>`));
  assert(!/<h4>[^<]*(Input → output combinations|Mixed traffic|Short request during an active long answer) ·/.test(body));
}
// Values are emphasised; matched short-answer counts are visible in the key result, a measured 0 included.
assert.match(sections[2][2],/Matched short answers: alone <strong>0<\/strong> · during a long answer <strong>5<\/strong> · need <strong>5<\/strong>/);
assert.match(sections[0][2],/Short input → Short output <strong>4<\/strong>/);
// The capacity qualification is one info button per accepted-load section, not visible text.
assert.equal((sections[0][2].match(/class="field-info"/g)||[]).length,1);assert.equal((sections[2][2].match(/class="field-info"/g)||[]).length,0);
assert.match(sections[0][2],/Highest tested, not an absolute capacity limit/);
assert.match(sections[2][2],/<h5>Short-only vs long-request comparison<\/h5>/);
assert.equal(loadPointLabel(metrics.points[0]),'Input → output combinations · '+loadPointResultLabel(metrics.points[0]));
assert.equal((html.match(/Highest accepted concurrency \(tested\)/g)||[]).length,2);
const burst=renderLoadTestResults({points:[],workloads:[{id:'mixed',title:'Mixed traffic',status:'pass',
  reason:'Burst finished.',key_results:[{label:'Burst requests dispatched / scheduled',items:[{name:'',value_text:'8 / 8'}]}]}]});
assert.match(burst,/Burst requests dispatched \/ scheduled: <strong>8 \/ 8<\/strong>/);
assert.doesNotMatch(burst,/class="field-info"/);
''')
