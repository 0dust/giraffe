"""The overlap line: how many scored answers overlapped against the request limit, without changing a verdict."""
import json
import xml.etree.ElementTree as ET

import pytest

from giraffe import runner
from giraffe.answer_evaluation import reply_overlap
from giraffe.ci_output import _md_lines, write_junit
from giraffe.runner import _checks, _Run
from giraffe.summary_model import build_run_summary
from tests.summary_fixtures import check, render_summary, report
from tests.test_check_intent_overlap import configuration, record
from tests.test_ux_results import run_render_checks


def replies(peak, total=6, **extra):
    """``peak`` replies together, then the rest one after another."""
    return [record(str(i), 0 if i < peak else i * 100, **extra) for i in range(total)]


def delay(start, end):
    return [{"start_ms": start, "end_ms": end, "lag_ms": 150}]


@pytest.mark.parametrize("rows,limit,peak,complete,seen", [
    (replies(2), 4, 2, True, "At most 2 scored answers overlapped for 1 ms or more. 4 together were not observed."),
    (replies(3), 4, 3, True, "At most 3 scored answers overlapped for 1 ms or more. 4 together were not observed."),
    (replies(4), 4, 4, True, "4 scored answers overlapped at once, reaching the limit."),
    (replies(3), 3, 3, True, "3 scored answers overlapped at once, reaching the limit."),
    (replies(2), 3, 2, True, "At most 2 scored answers overlapped for 1 ms or more. 3 together were not observed."),
    (replies(1), 4, 1, True, "No scored answers overlapped for 1 ms or more."),
    ([record("a", 0), record("b", 10)], 4, 1, True, "No scored answers overlapped for 1 ms or more."),
    ([record("wide", 0, 0, 100), record("left", 0, 10, 20), record("right", 0, 30, 40)], 3, 2, True,
     "At most 2 scored answers overlapped for 1 ms or more. 3 together were not observed."),
    # Three answers end at 20 ms; the fourth overlaps them by less than 1 ms, then by exactly 1 ms.
    ([*replies(3, 3, first=1), record("brief", first=19.5, last=32)], 4, 3, True,
     "At most 3 scored answers overlapped for 1 ms or more. 4 together were not observed."),
    ([*replies(3, 3, first=1), record("just", first=19, last=32)], 4, 4, True,
     "4 scored answers overlapped at once, reaching the limit."),
    (replies(2, 2), 4, 2, True, "At most 2 scored answers overlapped for 1 ms or more. Only 2 were scored, so 4 together could not be observed."),
    ([*replies(2, 2), record("c", first=None)], 4, 2, False,
     "At least 2 scored answers overlapped. Only 3 were scored, so 4 together could not be observed."),
    ([*replies(2, 5), record("late", first=None)], 4, 2, False,
     "At least 2 scored answers overlapped. Whether 4 overlapped is unknown."),
    ([*replies(4, 4), record("late", first=None)], 4, 4, False, "4 scored answers overlapped at once, reaching the limit."),
    ([*replies(1), record("late", first=None)], 4, 1, False, "Whether any scored answers overlapped is unknown."),
    (replies(4, first=19.5), 4, 1, False, "Whether any scored answers overlapped is unknown."),
    (replies(4, stream=False), 4, 1, False, "Streaming was off, so whether answers overlapped is unknown."),
    (replies(1, 1), 4, 1, True, "Only 1 answer was scored, so overlap could not be observed."),
    (replies(1, 1, first=None), 4, 1, False, "Only 1 answer was scored, so overlap could not be observed."),
    ([*replies(1, 1, stream=False), record("cut", stream=False, score=None)], 4, 1, False,
     "Only 1 answer was scored, so overlap could not be observed."),
    ([*replies(2), *(record(f"unscored{i}", score=None) for i in range(3))], 4, 2, True,
     "At most 2 scored answers overlapped for 1 ms or more. 4 together were not observed."),
])
def test_line_states_the_limit_and_only_what_timing_shows(rows, limit, peak, complete, seen):
    assert reply_overlap(rows, limit, ()) == {
        "limit": limit, "peak": peak, "complete": complete, "reached": peak >= limit,
        "text": f"Up to {limit} requests were allowed. {seen}"}


@pytest.mark.parametrize("stream", [True, False])
def test_limit_one_is_serial_with_or_without_streaming(stream):
    assert reply_overlap(replies(1, stream=stream), 1, ())["text"] == "Requests were sent one at a time (limit 1)."


def test_no_scored_reply_has_no_line():
    assert reply_overlap([record("a", score=None)], 4, ()) is None


@pytest.mark.parametrize("window,complete", [
    ((12, 15), False),  # inside a reply
    ((2, 9.5), False),  # ends just before the first read, which then records a late window
    ((20, 100), True),  # between requests: touches the end of one and the start of the next
])
def test_a_delay_anywhere_in_a_request_makes_its_timing_incomplete(window, complete):
    result = reply_overlap(replies(1), 4, delay(*window))
    assert (result["peak"], result["complete"]) == (1, complete)
    assert ("unknown" in result["text"]) is not complete


def checked(rows, check_id="correctness", *, explicit=True, delays=(), **options):
    run = _Run(configuration(**{"checks": [check_id], "concurrency": 4, "default_concurrency": 4, **options}), None, None)
    if not explicit:
        run.config.model_fields_set.discard("default_concurrency")
    run.records, run.timing_health.windows = rows, list(delays)
    return next(c for c in _checks(run, run.config.targets[0]) if c.id == check_id)


@pytest.mark.parametrize("peak", [2, 3, 4])
def test_true_peak_is_reported_beside_the_unchanged_gate(peak):
    result = checked(replies(peak))
    assert (result.status, result.metrics["evidenced_overlap"], result.metrics["evidenced_overlap_capped_at"]) == ("pass", 2, 2)
    assert result.summary.endswith("Answers were checked while requests overlapped.")
    assert result.metrics["reply_overlap"] == reply_overlap(replies(peak), 4, ())
    assert result.metrics["reply_overlap"]["peak"] == peak and result.caveat is None


@pytest.mark.parametrize("stream,seen", [(True, "At most 2 scored answers overlapped for 1 ms or more."), (False, "Streaming was off")])
def test_wrong_answer_keeps_the_line(stream, seen):
    rows = replies(2, stream=stream)
    rows[0].score = False
    result = checked(rows, stream=stream)
    assert result.status == "fail" and seen in result.metrics["reply_overlap"]["text"]


def test_recorded_scheduling_delay_reaches_the_line():
    result = checked(replies(2), delays=delay(200, 205))
    assert (result.status, result.metrics["reply_overlap"]["complete"]) == ("pass", False)
    assert result.metrics["reply_overlap"]["text"].endswith("At least 2 scored answers overlapped. Whether 4 overlapped is unknown.")


def test_json_does_not_store_the_line():
    assert "reply_overlap" not in checked(replies(4, check_ids=["json"], scenario="json_c4"), "json").metrics


PACK = {"request_source": "request_pack", "request_pack": {"version": 1, "cases": [
    {"fixture_id": "case", "messages": [{"role": "user", "content": "Copy exactly: two words"}],
     "scorer": "exact", "expected": "two words"}]}}


@pytest.mark.parametrize("stream,seen", [
    (True, "At most 2 scored answers overlapped for 1 ms or more. Only 3 were scored, so 4 together could not be observed."),
    (False, "Streaming was off, so whether answers overlapped is unknown.")])
def test_pack_counts_only_the_loaded_pass(stream, seen):
    pack = {"fixture_id": "pack:case", "stream": stream}
    # Four overlapping serial-pass rows would reach the limit if they were counted.
    rows = [record(f"control{i}", scenario="pack_control", **pack) for i in range(4)]
    rows += [record(f"loaded{i}", 100 if i < 2 else 200, scenario="pack_loaded", **pack) for i in range(3)]
    result = checked(rows, stream=stream, **PACK)
    assert result.metrics["reply_overlap"]["text"] == f"Up to 4 requests were allowed. {seen}"


def test_pack_with_load_test_has_no_line():
    rows = [record("control", scenario="pack_control", fixture_id="pack:case"),
            *(record(str(i), 100, scenario="load", load_point={"level": 4}, fixture_id="pack:case") for i in range(4))]
    assert "reply_overlap" not in checked(rows, checks=["correctness", "load"], **PACK).metrics


@pytest.mark.parametrize("check_id", ["correctness", "json"])
@pytest.mark.parametrize("total,first,stream,text,step", [
    (6, 10, True, "but no two streamed answers overlapped", "runs requests one at a time"),
    (6, None, True, "Whether any scored answers overlapped is unknown.",
     "If a proxy buffers responses, disable that. If the endpoint runs requests one at a time, raise the parallel request limit"),
    (6, None, False, "but streaming was off", "Enable streaming"),
    *((1, first, stream, "Only 1 answer was scored, so overlap could not be observed.", step)
      for first, stream, step in ((10, True, "Rerun with at least 2 scored answers."),
                                  (None, True, "Rerun with at least 2 scored answers."),
                                  (None, False, "Rerun with at least 2 scored answers and streaming on"))),
])
def test_caveat_distinguishes_serial_answers_from_missing_timing_and_replaces_the_line(check_id, total, first, stream, text, step):
    rows = replies(1, total, first=first, stream=stream, check_ids=[check_id], scenario=f"{check_id}_c4")
    result = checked(rows, check_id, explicit=False, stream=stream)
    assert result.status == "pass" and result.caveat["label"] == "Concurrency not tested"
    assert "up to 4 requests" in result.caveat["text"].lower() and text in result.caveat["text"] and step in result.caveat["next_step"]
    if total == 1:
        assert "parallel request limit" not in result.caveat["next_step"] and "proxy" not in result.caveat["next_step"]
    assert "text" not in result.metrics.get("reply_overlap", {})
    assert ("reply_overlap" in result.metrics) is (check_id == "correctness")
    row = next(row for row in build_run_summary(report([result])).checks if row.id == check_id)
    assert row.overlap == "" and row.caveat


@pytest.mark.parametrize("first,seen", [(10, "No scored answers overlapped for 1 ms or more."),
                                        (None, "Whether any scored answers overlapped is unknown.")])
def test_explicit_limit_without_overlap_has_a_summary_that_agrees_with_the_line(first, seen):
    result = checked(replies(1, first=first))
    assert result.status == "inconclusive" and result.caveat is None
    assert result.summary.startswith("Known-answer checks were not shown to run concurrently: recorded timing did not show "
                                     "a scored answer's streamed response overlapping another")
    assert result.metrics["reply_overlap"]["text"] == f"Up to 4 requests were allowed. {seen}"


def test_text_surfaces_print_the_line_after_the_finding(monkeypatch, tmp_path):
    line = reply_overlap(replies(2), 4, ())["text"]
    value = report([check("correctness", "pass", "6 of 6 answers correct.", metrics={"reply_overlap": {"text": line}},
                          caveat={"label": "Other limit", "text": "Kept last."})])
    rendered = " ".join(render_summary(value, monkeypatch=monkeypatch)[0].split())
    assert f"6 of 6 answers correct. {line} Caveat · Other limit" in rendered
    assert f"6 of 6 answers correct. {line} Caveat · Other limit" in "\n".join(_md_lines(build_run_summary(value)))
    write_junit(value, tmp_path / "junit.xml")
    output = ET.parse(tmp_path / "junit.xml").getroot().find(".//testcase/system-out").text.split("\n")
    assert output[1:] == [line, "Caveat · Other limit: Kept last."]
    value.checks[0].metrics["reply_overlap"] = None
    assert build_run_summary(value).checks[0].overlap == ""


@pytest.mark.realtime(reason="renders the finding card in a Node subprocess")
def test_card_prints_the_line_before_details_with_an_info_button_per_target():
    line = reply_overlap(replies(2), 4, ())["text"]
    run_render_checks(r"""
const line=%s,row=target=>({...check('correctness','fail',{summary:'Short. Two. Rest.',detail:'Evidence.',metrics:{reply_overlap:{text:line,peak:2}},caveat:{label:'Limit',text:'Text.',next_step:'Step.'}}),target});
const value=report([row('us-east'),row('us.east')],{overall:'fail'});
value.manifest.config.targets=[{name:'us-east',model:'m',url:'http://a/v1'},{name:'us.east',model:'m',url:'http://c/v1'}];
const html=detail(value);
assert.equal(html.split(`<p class="hint finding-check-overlap">${line} `).length,3);
assert.match(html,/<p class="finding-check-reason">[^<]*<\/p><p class="hint finding-check-overlap">[\s\S]*?<\/p><\/div><\/p><details>/);
for(const kind of ['overlap','caveat'])assert.equal(new Set([...html.matchAll(new RegExp(`popovertarget="(field-${kind}-[^"]*)"`,'g'))].map(match=>match[1])).size,2);
assert(html.includes('Reaching the limit is not required to pass.'));
runViewState.selectedCheck='us.east:correctness';renderDetail();
const open=nodes['#main'].innerHTML;
assert(open.includes('finding-expanded')&&!open.includes('reply_overlap'));
assert(!detail(report([check('correctness','pass')])).includes('finding-check-overlap'));
""" % json.dumps(line))


@pytest.mark.parametrize("check_id", ["correctness", "json"])
@pytest.mark.parametrize("total,server_advice", [(1, False), (2, True)])
def test_explicit_limit_blames_the_server_only_when_answers_could_overlap(check_id, total, server_advice):
    result = checked(replies(1, total, check_ids=[check_id], scenario=f"{check_id}_c4"), check_id)
    _, advice = runner._verdict_summary(result, configuration(checks=[check_id], concurrency=4), [], "", None)
    assert result.status == "inconclusive"
    assert ("Raise the parallel request limit" in advice) is server_advice
    assert ("Rerun with at least 2 scored answers" in advice) is not server_advice
