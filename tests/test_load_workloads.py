"""Each selected Load test workload has its own verdict, finding and key results, worded once in Python (#235)."""

import json
from copy import deepcopy

import pytest

from giraffe import load_test
from giraffe.ci_output import _md_lines
from giraffe.models import RunConfig
from giraffe.runner import _Run
from giraffe.summary_model import build_run_summary
from giraffe.summary_text import key_result_text
from giraffe.terminal_summary import Terminal, summary_lines
from tests.summary_fixtures import Stream, check, report
from tests.test_load_test_phase_a import values
from tests.test_ux_results import run_render_checks


def evidence(*, baseline=(5, 900, 120), probe=(5, 1800, 450), slowdown=2.0, first_slowdown=3.75):
    return {"baseline": {"matched_count": baseline[0], "completion_median_ms": baseline[1],
                         "first_answer_median_ms": baseline[2]},
            "probe": {"matched_count": probe[0], "completion_median_ms": probe[1], "first_answer_median_ms": probe[2]},
            "slowdown": slowdown, "first_answer_slowdown": first_slowdown}


def load_check(monkeypatch, *, combinations=True, mixed=True, interference="short_during_long", levels=(1, 4),
               rates=(2,), statuses=None, evidence_by_level=None, min_valid=5):
    """A Load test result over real test points; ``statuses`` maps point ids to (status, reason_code)."""
    data = values()
    data["load_test"]["workloads"] = {
        "combinations": {"enabled": combinations, "selected": ["short_short", "long_short"]},
        "mixed": {"enabled": mixed, "selected": ["short_short", "long_short"]},
        "interference": {"enabled": bool(interference), "mode": interference or "long_input_during_short",
                         "max_slowdown": 1.5},
    }
    data["load_test"]["patterns"] = {"concurrent": {"enabled": True, "levels": list(levels)},
                                     "constant": {"enabled": bool(rates)}, "rates": list(rates or [1])}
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
        "  Mixed traffic: Failed · 1 of 3 load conditions fail: endpoint error allowance exceeded.",
        "    Highest accepted concurrency (tested): 1",
        "    Highest accepted request rate (tested) · Constant: 2 req/s",
        "  Short request during an active long answer: Passed · 1 of 1 load conditions passed.",
        "    Matched short answers: alone 5 · during a long answer 5 · need 5",
        "    Completion median: alone 900 ms · during a long answer 1,800 ms · slowdown 2.00× · limit 1.5×",
        "    First answer median: alone 120 ms · during a long answer 450 ms · slowdown 3.75×"]
    # CI Markdown: the same words, in the same place (after the check table and its evidence).
    md = markdown.splitlines()
    checks, heading = md.index("### Checks · 1 need attention"), md.index("### Load test workloads")
    assert checks < heading and not any(line.startswith("### ") for line in md[checks + 1:heading])
    assert md[heading + 2:heading + 13] == [
        "- Input → output combinations: Passed · 6 of 6 load conditions passed.",
        "  - Highest accepted concurrency (tested): Short input → Short output 4 · Long input → Short output 4",
        "  - Highest accepted request rate (tested) · Constant: Short input → Short output 2 req/s · "
        "Long input → Short output 2 req/s",
        "- Mixed traffic: Failed · 1 of 3 load conditions fail: endpoint error allowance exceeded.",
        "  - Highest accepted concurrency (tested): 1",
        "  - Highest accepted request rate (tested) · Constant: 2 req/s",
        "- Short request during an active long answer: Passed · 1 of 1 load conditions passed.",
        "  - Matched short answers: alone 5 · during a long answer 5 · need 5",
        "  - Completion median: alone 900 ms · during a long answer 1,800 ms · slowdown 2.00× · limit 1.5×",
        "  - First answer median: alone 120 ms · during a long answer 450 ms · slowdown 3.75×",
        ""]
    assert md[heading + 13].startswith("### Performance")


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
        "    Highest accepted request rate (tested) · Constant: Short input → Short output 2 req/s · Long input → Short output 2 req/s"]
    md = markdown.splitlines()
    assert md[md.index("### Load test workloads") + 2] == "- Input → output combinations: Failed"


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
