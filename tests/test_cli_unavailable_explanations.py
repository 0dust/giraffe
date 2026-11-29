"""CLI availability guidance through the actual default run and HTTP client."""
from giraffe.cli import main
from giraffe.models import RunReport
from giraffe.performance import KPI_IDS, default_window_summaries, refresh_performance
from tests.fake_endpoint import FakeEndpoint
from tests.summary_fixtures import render_summary


def flat(text):
    return " ".join(text.split())


def unavailable_section(text):
    """Performance lines from the first state-first unavailable row to the end of the section."""
    lines = text.split("\n")
    start = next(index for index, line in enumerate(lines) if line.startswith("Performance"))
    end = next((index for index in range(start + 1, len(lines)) if not lines[index].startswith(" ")), len(lines))
    return lines[start:end]


def group_for(entry, label):
    return next(group for group in entry.unavailable if label in group.metrics)


def test_default_run_without_usage_explains_cli_kpis(tmp_path, capsys):
    with FakeEndpoint(omit_usage=True) as endpoint:
        result = main([
            "run", "--url", endpoint.url, "--model", "fake-model",
            "--max-requests", "50", "--max-duration", "30",
            "--output", str(tmp_path / "run"),
        ])
    output = capsys.readouterr().out
    assert result in {0, 1, 2}
    saved = RunReport.model_validate_json((tmp_path / "run" / "report.json").read_text())
    target = saved.performance["targets"][0]
    metrics = target["summaries"][target["default_window"]]["metrics"]
    row = metrics["output_throughput"]
    assert row["cause"] == "data_missing"
    assert "no token counts" in row["reason"]
    assert metrics["request_throughput"]["value"] is not None
    section = flat("\n".join(unavailable_section(output)))
    state = row["state"].replace("_", " ")
    assert f"{state[:1].upper() + state[1:]} " in section and row["label"] in section
    assert flat(row["reason"]) in section
    assert "Next:" in section
    assert "--checks access,serving,correctness,first_output,load" in section
    assert "Availability:" not in output


def test_all_failed_kpis_collapse_shared_precondition_first():
    from tests.test_reporting import dead_endpoint_report

    report = refresh_performance(dead_endpoint_report())
    before = report.model_dump_json()
    target = report.performance['targets'][0]
    summary = target['summaries'][target['default_window']]
    common = summary['availability']
    rows = [summary['metrics'][key] for key in KPI_IDS]
    matching = [row for row in rows if row['value'] is None
                and all(row.get(field) == common[field] for field in common)]
    entry, = default_window_summaries(report)
    first = entry.unavailable[0]
    assert first.shared and first.metrics == [row['label'] for row in matching]
    assert first.state == matching[0]['state'].replace('_', ' ')
    assert (first.reason, first.action) == (common['reason'], common['action'])
    for row in rows:
        if row['value'] is None and row not in matching:
            group = group_for(entry, row['label'])
            assert (group.state, group.reason) == (row['state'].replace('_', ' '), row['reason'])
    text, _ = render_summary(report)
    section = unavailable_section(text)
    assert flat(" ".join(section)).count(flat(common['reason'])) == 1
    assert flat(f"Next: {common['action']}") in flat(" ".join(section))
    assert report.model_dump_json() == before


def test_no_usage_kpis_without_shared_precondition_keep_individual_lines():
    from tests.test_unavailable_explanations import issue_report

    report = issue_report()
    target = report.performance['targets'][0]
    summary = target['summaries'][target['default_window']]
    assert summary['availability'] is None
    entry, = default_window_summaries(report)
    text = flat(render_summary(report)[0])
    for key in KPI_IDS:
        row = summary['metrics'][key]
        if row['value'] is None:
            group = group_for(entry, row['label'])
            assert not group.shared
            assert (group.state, group.reason, group.action) == (
                row['state'].replace('_', ' '), row['reason'], row.get('action'))
            assert flat(row['reason']) in text
            if row.get('action'):
                assert flat(f"Next: {row['action']}") in text


def test_collapsed_kpis_with_different_states_say_unavailable():
    from tests.test_reporting import dead_endpoint_report

    report = refresh_performance(dead_endpoint_report())
    target = report.performance['targets'][0]
    summary = target['summaries'][target['default_window']]
    common = summary['availability']
    row = next(summary['metrics'][key] for key in KPI_IDS
               if summary['metrics'][key]['value'] is None
               and all(summary['metrics'][key].get(field) == common[field] for field in common))
    row['state'] = 'not_measured'
    entry, = default_window_summaries(report)
    assert entry.unavailable[0].state == 'unavailable' and entry.unavailable[0].reason == common['reason']
    assert render_summary(report)[0].count("  Unavailable ") == 1


def test_unmatched_window_precondition_keeps_cli_lines_unchanged():
    from tests.test_unavailable_explanations import issue_report

    report = issue_report()
    before = render_summary(report)[0]
    target = report.performance['targets'][0]
    summary = target['summaries'][target['default_window']]
    summary['availability'] = {'cause': 'too_few_samples', 'reason': 'An unrelated precondition.', 'action': 'Different advice.'}
    assert render_summary(report)[0] == before
