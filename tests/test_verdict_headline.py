"""The run-level verdict reads the same on every surface: headline, the line under it, request counts,
pre-run timing warnings and Performance labels (terminal, CI Markdown, run page, exported HTML)."""
import json
import re

import pytest

from giraffe.ci_output import _md_lines
from giraffe.models import RunConfig
from giraffe.performance import same_value_as
from giraffe.planning import request_plan
from giraffe.report_export import _noscript, _page_title
from giraffe.reporting import request_count_breakdown, request_count_summary
from giraffe.run_wire import api_report
from giraffe.summary_model import build_run_summary, headline_detail, run_headline, under_headline
from giraffe.stop_cause import stop_kind_of
from tests.summary_fixtures import check, render_summary, report
from tests.test_ux_results import run_render_checks

COUNTS = {"sent": 1561, "budget_counted": 1560, "budget_counted_unsent": 0, "budget_exempt": 1,
          "saved_observations": 1559, "budget_exempt_by_reason": {"preflight": 1}, "available": True, "complete": True,
          "targets": {"local": {"sent": 1561, "budget_counted": 1560, "budget_counted_unsent": 0, "budget_exempt": 1,
                                "saved_observations": 1559, "budget_exempt_by_reason": {"preflight": 1}}}}


def wide_report(**extra):
    """The Ollama run that prompted this: three failed checks and an inconclusive load test, in report order."""
    value = report([check("access", "pass"), check("load", "inconclusive", "3 of 12 load conditions unfinished."),
                    check("correctness", "fail", "4/6 correct.", metrics={"scored": 6, "correct": 4}),
                    check("json", "pass"), check("cancellation", "fail", "Answer checks failed."),
                    check("recovery", "fail", "Answer checks failed."),
                    check("gpu", "inconclusive", required=False)], overall="fail", **extra)
    value.observations["request_counts"] = json.loads(json.dumps(COUNTS))
    return value


def cases():
    return {
        "wide": wide_report(),
        "one failed, one inconclusive": report([check("correctness", "fail", metrics={"scored": 5, "correct": 3}),
                                                check("load", "inconclusive")], overall="fail"),
        "only inconclusive": report([check("load", "inconclusive"), check("context", "blocked")], overall="blocked"),
        "one failed": report([check("correctness", "fail", metrics={"scored": 5, "correct": 3}),
                              check("gpu", "inconclusive", required=False)], overall="fail"),
        "two targets": report([check("correctness", "fail"),
                               check("correctness", "fail").model_copy(update={"target": "other"})],
                              overall="fail", targets=("local", "other")),
        "stopped": report([check("load", "inconclusive"), check("context", "inconclusive")], overall="inconclusive",
                          abort_reason="maximum run duration reached"),
        # A limit stopped the run: the load test was cut short, one check ran and failed, another could not conclude.
        "stopped with findings": report([
            check("correctness", "fail", metrics={"scored": 6, "correct": 4}),
            check("load", "inconclusive", "12 of 12 load conditions unfinished.", metrics={"reason_code": "time_limited"}),
            check("context", "inconclusive", metrics={"reason_code": "insufficient_evidence"})],
            overall="fail", abort_reason="maximum run duration reached"),
        "stopped, nothing else": report([check("access", "pass"), check("load", "inconclusive",
                                                                       metrics={"reason_code": "budget_limited"})],
                                        overall="inconclusive", abort_reason="maximum request budget reached"),
        "one target failed": report([check("correctness", "pass"),
                                     check("correctness", "fail", metrics={"scored": 5, "correct": 3}
                                           ).model_copy(update={"target": "other"})],
                                    overall="fail", targets=("local", "other")),
        "connection with summary": report([check("correctness", "fail"), check("json", "fail")], overall="fail",
                                          observations={"summary": "Endpoint other responded slowly. Two requests waited. Raise the timeout."}),
    }


def test_headline_counts_every_check_that_needs_attention_and_the_line_under_names_them():
    value = cases()
    assert run_headline(value["wide"]) == "3 checks failed, 1 inconclusive"
    assert headline_detail(value["wide"]) == ("Failed: Answer correctness (4 of 6 correct), Cancellation & timeouts, "
                                              "Recovery after load · Inconclusive: Load test")
    assert run_headline(value["one failed, one inconclusive"]) == "1 check failed, 1 inconclusive"
    assert run_headline(value["only inconclusive"]) == "1 check blocked, 1 inconclusive"
    assert headline_detail(value["only inconclusive"]) == "Blocked: Context recall · Inconclusive: Load test"
    # One check needing attention is still named; an optional inconclusive check does not count.
    assert run_headline(value["one failed"]) == "Answer correctness: 3 of 5 correct"
    assert headline_detail(value["one failed"]) == ""
    assert headline_detail(value["two targets"]) == "Failed: local · Answer correctness, other · Answer correctness"
    assert run_headline(value["stopped"]) == "Run stopped with partial results"
    assert headline_detail(value["stopped"]) == "Inconclusive: Load test, Context recall"
    assert run_headline(value["one target failed"]) == "other · Answer correctness: 3 of 5 correct"


def test_checks_a_stop_left_unfinished_are_not_counted_as_inconclusive():
    value = cases()
    assert run_headline(value["stopped with findings"]) == "1 check failed, 1 inconclusive, 1 not finished"
    assert headline_detail(value["stopped with findings"]) == (
        "Failed: Answer correctness (4 of 6 correct) · Inconclusive: Context recall · "
        "Not finished (time limit reached): Load test")
    assert run_headline(value["stopped, nothing else"]) == "Run stopped with partial results"
    assert headline_detail(value["stopped, nothing else"]) == (
        "Not finished (request limit reached): Load test")
    # Without a stop, the same reason code is an ordinary inconclusive check.
    unstopped = value["stopped with findings"].model_copy(update={"abort_reason": None})
    assert run_headline(unstopped) == "1 check failed, 2 inconclusive"


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_run_page_headline_and_the_line_under_it_match_the_cli():
    reports = {name: api_report(value) for name, value in cases().items()}
    expected = {name: [run_headline(value), headline_detail(value)] for name, value in cases().items()}
    run_render_checks(f"""
const reports={json.dumps(reports)},expected={json.dumps(expected)};
for(const [name,value] of Object.entries(reports)){{
  assert.deepEqual([mainFinding(value),headlineDetail(value)],expected[name],name);
}}
// The line under the headline is about the counted checks, not the first non-passing check in report order.
const guidance=renderGuidance(reports.wide,{{}});
assert.match(guidance,/result-guidance">Failed: Answer correctness \\(4 of 6 correct\\)/);
assert.doesNotMatch(guidance,/load conditions unfinished/);
// One failed check: the line under is that check's own reason.
assert.match(renderGuidance(reports['one failed'],{{}}),/Recorded fail reason/);
// The named checks lead even when the run saved an overall summary; the summary moves to Details.
const withSummary=renderGuidance(reports['connection with summary'],{{}});
assert.match(withSummary,/result-guidance">Failed: Answer correctness, JSON correctness</);
assert.match(withSummary,/<details[\\s\\S]*Endpoint other responded slowly/);
""")


def test_terminal_and_markdown_lead_with_the_counted_headline_and_one_request_number():
    value = wide_report()
    text, _ = render_summary(value)
    lines = text.splitlines()
    assert lines[0] == "FAIL  3 checks failed, 1 inconclusive"
    assert lines[1].strip().startswith("Failed: Answer correctness (4 of 6 correct)")
    assert "      Requests: 1,561 sent\n" in text
    assert "counted toward" not in text and "saved in report.json" not in text
    verbose, _ = render_summary(value, verbose=True)
    assert "1,560 counted toward Maximum requests: the requests the limit charges." in verbose
    assert "1 exempt from the limit (1 connection preflight)" in verbose
    assert "1,559 saved in report.json" in verbose
    markdown = "\n".join(_md_lines(build_run_summary(value)))
    assert markdown.startswith("## FAIL · 3 checks failed, 1 inconclusive\n\nFailed: Answer correctness")
    assert "Requests: 1,561 sent\n" in markdown and "exempt" not in markdown


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_request_counts_show_one_number_and_explain_the_rest_behind_info():
    value = wide_report()
    assert request_count_summary(value) == "Requests: 1,561 sent"
    assert len(request_count_breakdown(value)) == 3
    counts = value.observations["request_counts"]
    run_render_checks(f"""
const counts={json.dumps(counts)},saved={{observations:{{request_counts:counts}}}};
const markup=renderRequestCounts(saved,null),visible=markup.replace(/<div[^>]*class="field-help"[\\s\\S]*<\\/div>/,'');
assert.match(visible,/Requests: 1,561 sent/);
assert.doesNotMatch(visible,/counted|exempt|saved/);
assert.match(markup,/<dt>1,560<\\/dt><dd><span>counted toward Maximum requests<\\/span>The requests the limit charges\\./);
assert.match(markup,/<dt>1<\\/dt><dd><span>exempt from the limit \\(1 connection preflight\\)<\\/span>/);
assert.match(markup,/<dt>1,559<\\/dt><dd><span>saved in report\\.json<\\/span>/);
assert.doesNotMatch(markup,/By endpoint/);  // one endpoint: no per-endpoint list
counts.budget_counted_unsent=2;counts.complete=false;
const recovered=renderRequestCounts(saved,null);
assert.match(recovered,/Requests: 1,561 sent \\(recovered; may be incomplete\\)/);
assert.match(recovered,/<dt>2<\\/dt><dd><span>counted but not sent<\\/span>/);
counts.targets.other={{...counts.targets.local,sent:9}};
assert.match(renderRequestCounts(saved,null),/By endpoint[\\s\\S]*<dt>9<\\/dt><dd><span>sent to other<\\/span>1,560 counted · 1 exempt · 1,559 saved\\./);
""")


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_exported_page_title_and_fallback_carry_the_whole_run_headline():
    value = wide_report()
    assert _page_title(value) == "3 checks failed, 1 inconclusive · tiny · Giraffe"
    fallback = _noscript(value, "report.json", {"comparison_status": "absent"})
    # The live run page sets the same tab title from the same headline and models.
    run_render_checks_title(value, _page_title(value))
    assert "<h1>3 checks failed, 1 inconclusive</h1><p>Failed: Answer correctness (4 of 6 correct)" in fallback


def run_render_checks_title(value, expected):
    detail = {"id": "run", "state": "completed", "report": api_report(value),
              "config": value.manifest["config"]}
    run_render_checks(f"""
$('#main').innerHTML='';state.detail={json.dumps(detail)};state.runs=[];state.active=null;
renderDetail();
assert.equal(document.title,{json.dumps(expected)});
""", dom=True)


def test_pre_run_timing_warning_is_short_and_keeps_worst_cases_beyond_the_limit_out_of_sight():
    configured = RunConfig.model_validate({
        "targets": [{"name": "local", "url": "http://127.0.0.1:9/v1", "model": "tiny"}],
        "checks": ["access", "serving", "correctness", "json", "cancellation", "recovery"],
        "max_duration_seconds": 240, "request_timeout_seconds": 300})
    plan = request_plan(configured)
    risk = next(item for item in plan["time_warnings"] if item["kind"] == "estimate_risk")
    assert risk["msg"] in plan["warnings"]
    assert risk["msg"].startswith("If the server is slow, some checks may not finish within Maximum duration (240 s)")
    assert "Raise Maximum duration or lower the request timeout" in risk["msg"]
    assert len(risk["msg"]) < 300
    # Per-check allowances are listed in details; none presents a total beyond the limit as an expected duration.
    assert any("Answer correctness" in line for line in risk["details"])
    totals = [int(number.replace(",", "")) for line in [risk["msg"], *risk["details"]]
              for number in re.findall(r"(\d[\d,]*) s\b", line)]
    assert "300" not in risk["msg"]  # an allowance longer than the 240 s run is never quoted as a wait
    assert "the request timeout is longer than the whole run limit" in risk["msg"]
    assert totals and max(totals) == 300  # only the configured timeout itself, in details
    assert all("could run past the 240 s limit only if" in line or "could use the whole 240 s limit" in line
               or "configured schedule" in line for line in risk["details"])


def test_cli_names_the_verbose_hint_once_per_run(capsys):
    from giraffe.cli import _announce_plan_warnings

    plan = {"warnings": ["Context window unknown.", "First timing risk.", "Second timing risk."],
            "time_warnings": [{"kind": "estimate_risk", "msg": "First timing risk.", "details": ["local · A: detail one."]},
                              {"kind": "estimate_risk", "msg": "Second timing risk.", "details": ["other · A: detail two."]}]}
    _announce_plan_warnings(plan, verbose=False)
    quiet = capsys.readouterr().err
    assert quiet.count("Add --verbose to list each check's timing allowance.") == 1
    assert "detail one" not in quiet and "Second timing risk." in quiet
    _announce_plan_warnings(plan, verbose=True)
    loud = capsys.readouterr().err
    assert "Add --verbose" not in loud
    assert "         local · A: detail one." in loud and "         other · A: detail two." in loud


def test_commands_without_verbose_flag_are_not_told_to_add_it(capsys):
    from giraffe.cli import _announce_plan_warnings

    plan = {"warnings": ["First timing risk."],
            "time_warnings": [{"kind": "estimate_risk", "msg": "First timing risk.", "details": ["local · A: detail one."]}]}
    _announce_plan_warnings(plan, verbose=None)  # e.g. try-example, which has no --verbose flag
    err = capsys.readouterr().err
    assert "First timing risk." in err
    assert "--verbose" not in err and "detail one" not in err


def test_verbose_terminal_lists_each_endpoints_request_counts():
    value = report([check("access", "pass"), check("access", "pass").model_copy(update={"target": "other"})],
                   targets=("local", "other"))
    counts = json.loads(json.dumps(COUNTS))
    counts["targets"] = {"local": {**COUNTS["targets"]["local"], "sent": 1000}, "other": {**COUNTS["targets"]["local"], "sent": 561}}
    value.observations["request_counts"] = counts
    verbose, _ = render_summary(value, verbose=True)
    assert "1,000 sent to local: 1,560 counted · 1 exempt · 1,559 saved." in verbose
    assert "561 sent to other:" in verbose
    assert "sent to local" not in render_summary(value)[0]


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_performance_labels_name_what_is_counted_and_repeated_figures_say_so():
    metrics = {"first_useful_output": {"value": 108.3, "label": "First useful output"},
               "client_ttft": {"value": 108.3, "label": "TTFT (client-measured)"},
               "first_reasoning": {"value": None, "state": "not_applicable"},
               "tpot": {"value": 4.14, "label": "Time per output token (TPOT)"},
               "itl": {"value": 4.14, "label": "Inter-token latency (ITL)"}}
    assert same_value_as(metrics, "client_ttft") == "first useful output"
    # Equal numbers alone never make two figures "the same": ITL and TPOT differ by definition,
    # and with reasoning in the window client TTFT times a different token.
    assert same_value_as(metrics, "itl") is None
    with_reasoning = {**metrics, "first_reasoning": {"value": 50.0, "state": "measured"}}
    assert same_value_as(with_reasoning, "client_ttft") is None
    near = {**metrics, "client_ttft": {"value": 108.4}}
    assert same_value_as(near, "client_ttft") is None
    run_render_checks(f"""
const metrics={json.dumps(metrics)};
assert.equal(sameValueAs(metrics,'client_ttft'),'first useful output');
assert.equal(sameValueAs(metrics,'itl'),null);
assert.equal(sameValueAs({{...metrics,first_reasoning:{{state:'measured',value:50}}}},'client_ttft'),null);
""")
    from tests.test_check_intent_round2_core import record
    from giraffe.performance import KPI_IDS, build_performance

    value = report([check("access", "pass")], requests=[record(target="local", scenario="initial")])
    summary = build_performance(value)["targets"][0]
    labels = {key: summary["summaries"][summary["default_window"]]["metrics"][key]["label"] for key in KPI_IDS}
    assert labels["request_throughput"] == "Completed request throughput"
    assert labels["output_throughput"] == "Output token throughput (all requests)"
    assert labels["generation_pace"] == "Generation pace (per request)"
    assert labels["client_ttft"] == "TTFT (client-measured)"
    assert labels["server_ttft"] == "TTFT (server-reported)"


@pytest.mark.parametrize("code", ["unfinished", "cancelled", "run_stopped", "budget_limited", "time_limited"])
def test_every_stop_reason_code_counts_as_not_finished_only_when_the_run_stopped(code):
    def value(abort_reason):
        return report([check("correctness", "fail"), check("load", "inconclusive", metrics={"reason_code": code})],
                      overall="fail", abort_reason=abort_reason)
    assert run_headline(value("error threshold reached")) == "1 check failed, 1 not finished"
    assert headline_detail(value("error threshold reached")).endswith("Not finished (error limit reached): Load test")
    assert run_headline(value(None)) == "1 check failed, 1 inconclusive"


def test_not_finished_names_the_stop_in_a_few_words_never_the_raw_reason():
    long = ("Endpoint local unresponsive: no response for 300s after 12 consecutive failures; "
            "Endpoint other unresponsive: no response for 300s")
    value = report([check("correctness", "fail"), check("load", "inconclusive", metrics={"reason_code": "unfinished"})],
                   overall="fail", abort_reason=long, observations={"stop_cause": {"kind": "endpoints_unresponsive",
                                                                                   "text": long, "scope": None}})
    assert headline_detail(value) == "Failed: Answer correctness · Not finished (endpoint stopped responding): Load test"
    line, details = under_headline(value)
    assert long not in line and f"Run stopped: {long}" in details  # the full reason stays behind Details / --verbose
    verbose, _ = render_summary(value, verbose=True)
    assert f"Run stopped: {long[:40]}" in verbose and long[:40] not in render_summary(value)[0]


def flat(text):
    return " ".join(text.split())


def parity_cases():
    stopped = cases()["stopped with findings"]
    stopped.observations["target_abort_reasons"] = {"other": "Endpoint other unresponsive"}
    return {**cases(), "stopped and summary": stopped,
            "clean pass": report([check("access", "pass"), check("json", "pass")]),
            "summary only": report([check("access", "pass")], overall="inconclusive",
                                   observations={"summary": "Saved note. To conclude, rerun the same checks."}),
            "user stop": report([check("access", "pass")], overall="inconclusive", abort_reason="cancelled by user"),
            "run cancelled": cancelled_report(),
            "run cancelled without summary": report([check("access", "pass")], overall="inconclusive",
                                                    abort_reason="run cancelled")}


def cancelled_report():
    return report([check("access", "pass")], overall="inconclusive", abort_reason="run cancelled",
                  observations={"summary": "Partial evidence saved."})


def test_a_cancelled_run_says_why_it_stopped_under_the_bare_headline():
    value = cancelled_report()
    assert run_headline(value) == "Stopped"
    line, details = under_headline(value)
    assert line == "Stopped: run cancelled. Partial evidence saved."
    assert not any("run cancelled" in part for part in details)  # said once, where it is visible
    plain = render_summary(value)[0]
    assert "Stopped: run cancelled" in plain


def test_a_cancelled_run_without_a_summary_names_the_reason_once():
    value = parity_cases()["run cancelled without summary"]
    assert under_headline(value) == ("Stopped: run cancelled.", [])


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_line_under_the_headline_and_its_details_are_the_same_in_terminal_and_run_page():
    values = parity_cases()
    reports = {name: api_report(value) for name, value in values.items()}
    kinds = {name: stop_kind_of(value) for name, value in values.items()}
    expected = {name: list(under_headline(value)) for name, value in values.items()}
    # The terminal prints exactly that line under the headline, and the details only with --verbose.
    for name, value in values.items():
        line, details = expected[name]
        plain, verbose = render_summary(value)[0], render_summary(value, verbose=True)[0]
        assert flat(line) in flat(plain), name
        assert all(flat(part) in flat(verbose) and flat(part) not in flat(plain) for part in details), name
    run_render_checks(f"""
const reports={json.dumps(reports)},expected={json.dumps(expected)},kinds={json.dumps(kinds)};
for(const [name,value] of Object.entries(reports)){{
  const html=renderGuidance(value,{{stop_kind:kinds[name]}});
  const line=(html.match(/<p class="result-guidance">([\\s\\S]*?)<\\/p>/)||[])[1]||'';
  const details=[...(html.match(/<details class="finding-reason">([\\s\\S]*)<\\/details>/)||['',''])[1].matchAll(/<p>([\\s\\S]*?)<\\/p>/g)].map(m=>m[1]);
  const plain=text=>text.replaceAll('&amp;','&').replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&quot;','"').replaceAll('&#39;',"'");
  assert.deepEqual([plain(line),details.map(plain)],expected[name],name);
}}
""")


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_page_titles_join_distinct_models_in_order_on_the_live_page_and_the_export():
    value = wide_report()
    value.manifest["config"]["targets"] = [{"name": name, "model": model, "url": f"http://{name}/v1"}
                                           for name, model in (("a", "llama"), ("b", "qwen"), ("c", "llama"))]
    expected = f"{run_headline(value)} · llama, qwen · Giraffe"
    assert _page_title(value) == expected
    run_render_checks_title(value, expected)


def test_request_count_breakdown_uses_theme_tokens_defined_for_light_and_dark():
    from pathlib import Path

    css = (Path(__file__).parents[1] / "src/giraffe/static/styles.css").read_text()
    rules = re.findall(r"[^{}]*\.request-count-(?:breakdown|target)[^{}]*\{([^}]*)\}", css)
    assert len(rules) >= 4
    declarations = " ".join(rules)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsl", declarations)  # colours only through tokens
    tokens = set(re.findall(r"var\((--[\w-]+)\)", declarations))
    assert {"--line", "--text", "--text-3", "--mono"} <= tokens
    dark = css[css.index(":root {"):css.index("}", css.index(":root {"))]
    light = css[css.index(":root[data-theme=light] {"):css.index("}", css.index(":root[data-theme=light] {"))]
    for token in tokens - {"--mono"}:
        assert f"{token}:" in dark and f"{token}:" in light, token
