"""Count every cause even when several rows have the same short explanation."""

import json

import pytest

from giraffe.availability import LIMITS, REASONS
from giraffe.ci_output import write_summary_md
from giraffe.performance import default_window_summaries
from tests.summary_fixtures import render_summary
from tests.test_performance import record, report, summary
from tests.test_ux_results import run_render_checks


OUTCOMES = ("timed_out", "cancelled", "client_failed", "prepared_failed", "invalid_reply", "no_answer_text")


def mixed_report():
    records = []
    for index, code in enumerate(OUTCOMES):
        reasons = {"outcome": code}
        if code == "no_answer_text":
            # Same leading cause and action, two different field-specific tails.
            reasons.update(first_output_ms="read_timestamps_capped", first_token_ms="no_content_event")
        row = record(str(index), missing_reasons=reasons)
        row.status, row.valid = "failed", False
        records.append(row)
    return report(records)


def test_shared_and_distinct_kpis_retain_every_count_in_terminal_and_ci(tmp_path):
    value = mixed_report()
    window = summary(value)
    common = window["availability"]
    assert len(common["reason"]) <= LIMITS["reason"] < len(common["full_reason"])
    entry, = default_window_summaries(value)
    terminal = " ".join(render_summary(value)[0].split())
    markdown = tmp_path / "summary.md"
    write_summary_md(value, markdown, None)
    ci = markdown.read_text()
    for key, last in (("response_latency", "no_answer_text"), ("first_useful_output", "read_timestamps_capped"),
                      ("client_ttft", "no_content_event")):
        row = window["metrics"][key]
        group, = [group for group in entry.unavailable if row["label"] in group.metrics]
        assert group.shared == (key == "response_latency")
        assert (row["reason"], row["action"]) == (common["reason"], common["action"])
        expected = " ".join("1/6 — " + REASONS[code].reason for code in (*OUTCOMES[:-1], last))
        assert group.reason == row["full_reason"] == window["distributions"][key]["full_reason"] == expected
        assert terminal.count(expected) == ci.count(expected) == 1
        steps = " ".join(dict.fromkeys(REASONS[code].action for code in (*OUTCOMES[:-1], last)))
        assert group.action == row["full_action"] == window["distributions"][key]["full_action"] == steps
        assert steps in terminal and steps in ci


@pytest.mark.realtime(reason="Run the Performance view in a Node subprocess.")
def test_shared_and_distinct_browser_counts_are_visible_once_and_escaped():
    window = summary(mixed_report())
    rows = [window["metrics"][key] for key in ("response_latency", "first_useful_output")]
    run_render_checks("const availability=" + json.dumps(window["availability"]) +
                      ";const [shared,other]=" + json.dumps(rows) + r""";
availability.full_reason = shared.full_reason += " <shared>";
other.full_reason += " <other>";
availability.full_action = shared.full_action = shared.action + " <advice>";
other.full_action = other.action + " <step>";
const main=$('#main');
main.innerHTML=performanceAvailabilityNote([shared,other],availability) + performanceCard(shared,'a',{availability}) + performanceCard(other,'b',{availability});
const common=main.querySelector('.hint'),cards=main.querySelectorAll('article');
for(const field of ['full_reason','full_action']){
  assert.equal(common.textContent.split(shared[field]).length-1,1);
  assert(!cards[0].textContent.includes(shared[field]));
  assert(cards[1].querySelector('details').textContent.includes(other[field]));
  assert(cards[1].querySelector('.performance-info-popover').textContent.includes(other[field]));
}
assert(!cards[0].querySelector('details'));
assert.equal(main.querySelector('other'),null);
assert.equal(main.querySelector('step'),null);
for(const html of [
  performanceMetricTable([shared,other],'Timing',availability),
  performanceDistributions({availability,distributions:{shared,other}},['shared','other'],'Timing')
]){
  main.innerHTML=html;
  for(const tag of ['shared','other','advice','step'])assert.equal(main.querySelector(tag),null);
  for(const row of [shared,other]){
    assert.equal(main.textContent.split(row.full_reason).length-1,1);
    assert.equal(main.textContent.split(row.full_action).length-1,1);
  }
  assert.equal(main.textContent.split(shared.reason).length-1,2);
  assert.doesNotMatch(main.textContent,/See details for all counts/);
}
""", dom=True)
