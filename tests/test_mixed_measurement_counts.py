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


@pytest.mark.realtime(reason="Run the Performance view in a Node subprocess.")
def test_shared_and_distinct_browser_counts_are_visible_once_and_escaped():
    window = summary(mixed_report())
    rows = [window["metrics"][key] for key in ("response_latency", "first_useful_output")]
    run_render_checks("const availability=" + json.dumps(window["availability"]) +
                      ";const [shared,other]=" + json.dumps(rows) + r""";
availability.full_reason = shared.full_reason += " <shared>";
other.full_reason += " <other>";
for(const html of [
  performanceAvailabilityNote([shared,other],availability) + performanceCard(shared,'a',{availability}) + performanceCard(other,'b',{availability}),
  performanceMetricTable([shared,other],'Timing',availability),
  performanceDistributions({availability,distributions:{shared,other}},['shared','other'],'Timing')
]){
  const main=$('#main');
  main.innerHTML=html;
  assert.equal(main.querySelector('shared'),null);
  assert.equal(main.querySelector('other'),null);
  for(const row of [shared,other])assert.equal(main.textContent.split(row.full_reason).length-1,1);
  assert.equal(main.textContent.split(shared.reason).length-1,2);
  assert.doesNotMatch(main.textContent,/See details for all counts/);
}
""", dom=True)
