"""CI exports preserve verdicts without exposing endpoint credentials."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pytest

from giraffe import reason_codes as rc
from giraffe.ci_output import write_junit, write_summary_md
from giraffe.models import CheckResult, RunReport
from giraffe.summary_text import check_status_label
from tests.summary_fixtures import check as make_check, report as make_report_with


def report() -> RunReport:
    return RunReport(
        run_id="run-123", started_at="2026-10-01T00:00:00Z", finished_at="2026-10-01T00:00:01Z",
        overall="inconclusive", manifest={"config": {"checks": ["access", "json", "tools", "gpu"],
            "targets": [{"name": "local", "model": "test-model", "url":
                "https://user:p'ass@[::1]:8000/v1?api_key=SECRET#TOKEN"}]}},
        checks=[CheckResult(id=check, target="local", title=title, status=status, summary=reason,
                            required=check not in {"gpu", "context"},
                            reasons=[rc.reason("not_selected")] if check == "context" else []) for check, title, status, reason in [
            ("access", "Endpoint access", "pass", "Connected"),
            ("json", "JSON format", "fail", "Invalid <JSON> & syntax"),
            ("tools", "Tool calling", "inconclusive", "No comparable samples"),
            ("gpu", "GPU metrics", "skipped", "Metrics unavailable"),
            ("context", "Context", "skipped", "Not selected."),
        ]],
    )


def test_junit_schema_counts_identity_reasons_and_url_redaction(tmp_path):
    path = tmp_path / "nested" / "junit.xml"
    source = report()
    before = source.model_dump_json()
    write_junit(source, path)
    root = ET.parse(path).getroot()
    assert root.tag == "testsuites"
    suite, = root.findall("testsuite")
    assert suite.attrib.items() >= {("tests", "4"), ("failures", "1"), ("skipped", "2")}
    cases = suite.findall("testcase")
    assert [(case.get("name"), case.get("classname")) for case in cases] == [
        ("access", "local"), ("json", "local"), ("tools", "local"), ("gpu", "local")]
    assert cases[1].find("failure").get("message") == "Invalid <JSON> & syntax"
    assert cases[2].find("skipped").text == "No comparable samples"
    properties = {p.get("name"): p.get("value") for p in suite.findall("properties/property")}
    assert cases[0].find("system-out").text == "Title: Endpoint response"
    assert properties == {"model": "test-model", "url":
                          "https://[::1]:8000/v1[redacted]", "run_id": "run-123", "requests.available": "false"}
    assert all(secret not in path.read_text() for secret in ("user", "p'ass", "SECRET", "TOKEN"))
    assert source.model_dump_json() == before


@pytest.mark.parametrize("status,element", [("blocked", "error"), ("inconclusive", "skipped"),
                                             ("skipped", "skipped"), ("fail", "failure"), ("pass", None)])
def test_junit_status_mapping_and_legacy_selection(tmp_path, status, element):
    source = report()
    source.manifest = {}
    source.checks = [CheckResult(id="access", target="old-target", title="Endpoint access",
                               status=status, summary="Reason\x00with control")]
    path = tmp_path / "junit.xml"
    write_junit(source, path)
    case, = ET.parse(path).getroot().findall("testsuite/testcase")
    assert (case.find(element) is not None) if element else not any(
        case.find(tag) is not None for tag in ("failure", "skipped"))
    assert "\x00" not in path.read_text()


def test_baseline_regression_annotates_its_selected_check_without_changing_its_status(tmp_path):
    source = report()
    source.overall = "fail"
    source.checks[1].status = "pass"
    source.checks.append(CheckResult(id="baseline", target="local", title="Baseline comparison",
                                    status="fail", summary="One material regression"))
    source.baseline = {"run_id": "before", "status": "fail", "targets": [{"target": "local",
        "status": "fail", "comparisons": [{"check": "access", "metric": "error_rate",
        "status": "fail", "current": .1, "baseline": 0, "worsening": 10,
        "change_unit": "percentage_points"}]}]}
    path = tmp_path / "junit.xml"
    write_junit(source, path)
    root = ET.parse(path).getroot()
    cases = root.findall("testsuite/testcase")
    assert len(cases) == 5
    assert cases[0].find("failure") is None
    assert "baseline" in cases[0].find("system-out").text.lower()
    assert cases[1].find("failure") is None
    # The regression is its own failing testcase, so the suite fails even though every check passed.
    assert (cases[-1].get("name"), cases[-1].get("classname")) == ("baseline", "local")
    assert cases[-1].find("failure").get("message") == "One material regression"
    assert root.get("failures") == root.find("testsuite").get("failures") == "1"
    summary = tmp_path / "summary.md"
    write_summary_md(source, summary, Path("runs/run-123/report.json"), html_path=Path("runs/run-123/report.html"))
    text = summary.read_text()
    assert text.startswith("## FAIL · ")
    assert "### Baseline comparison vs " in text and "Baseline delta" not in text
    assert "runs/run-123/report.html" in text
    assert "### Not selected\n\nContext recall (context)" in text


def test_equal_baseline_rates_do_not_print_negative_zero(tmp_path):
    source = report()
    source.baseline = {"status": "pass", "targets": [{"target": "local", "comparisons": [{
        "check": "correctness", "metric": "correctness_rate", "status": "pass",
        "worsening": -0.0, "change_unit": "percentage_points"}]}]}
    path = tmp_path / "summary.md"
    write_summary_md(source, path, None)
    assert "-0 percentage points" not in path.read_text()
    assert "Baseline delta" not in path.read_text()


@pytest.mark.parametrize('status,element', [('blocked', 'error'), ('fail', 'failure')])
def test_inconclusive_baseline_preserves_current_error_or_failure(tmp_path, status, element):
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import make_report

    current, baseline = make_report(count=1), make_report('before', count=1)
    for source in (current, baseline):
        source.manifest['config']['checks'] = ['correctness']
    current.overall = current.checks[0].status = status
    current.checks[0].summary = 'Current check could not complete' if status == 'blocked' else 'Wrong answer'
    compared = compare_baseline(current, baseline)
    comparison = next(check for check in compared.checks if check.id == 'baseline')
    assert compared.overall == status and comparison.status == 'inconclusive'
    junit, summary = tmp_path / 'junit.xml', tmp_path / 'summary.md'
    write_junit(compared, junit)
    root = ET.parse(junit).getroot()
    assert root.attrib == {'tests': '2', 'failures': str(int(status == 'fail')),
                           'errors': str(int(status == 'blocked'))}
    case, baseline_case = root.findall('testsuite/testcase')
    assert case.find('skipped') is None
    assert baseline_case.get('name') == 'baseline' and baseline_case.find('skipped').text == comparison.summary
    assert case.find(element).get('message') == current.checks[0].summary
    assert case.find('system-out').text == 'Title: Answer correctness\nBaseline comparison: ' + comparison.summary
    write_summary_md(compared, summary, tmp_path / 'report.json')
    assert f'| Answer correctness | {check_status_label(status)} | {current.checks[0].summary} |' in summary.read_text()


def test_legacy_baseline_failure_and_markdown_escaping(tmp_path):
    source = report()
    source.checks[0].summary = "Connected | <script>\nnext"
    source.checks.append(CheckResult(id="baseline", target="local", title="Baseline comparison",
                                    status="fail", summary="Legacy baseline regression"))
    source.baseline = {"run_id": "before", "status": "fail"}
    path = tmp_path / "junit.xml"
    write_junit(source, path)
    root = ET.parse(path).getroot()
    case = root.find("testsuite/testcase")
    assert case.find("failure") is None
    assert "Legacy baseline regression" in case.find("system-out").text
    baseline_case = root.find("testsuite/testcase[@name='baseline']")
    assert baseline_case.find("failure").get("message") == "Legacy baseline regression"
    assert root.get("failures") == "2"  # json's own failure and the regression
    summary = tmp_path / "nested" / "summary.md"
    write_summary_md(source, summary, Path("runs/report.json"))
    text = summary.read_text()
    assert "\\|" in text and "<script>" not in text and "&lt;script&gt;" in text
    assert "SECRET" not in text


def test_junit_common_xsd_shape(tmp_path):
    # Jenkins' junit-4.xsd: suite properties precede cases; testcase children
    # are skipped/error/failure/system-out/system-err, in that order.
    source = report()
    path = tmp_path / 'junit.xml'
    write_junit(source, path)
    root = ET.parse(path).getroot()
    assert set(root.attrib) <= {'name', 'time', 'tests', 'failures', 'disabled', 'errors'}
    for suite in root:
        assert suite.tag == 'testsuite' and {'name', 'tests'} <= suite.attrib.keys()
        assert suite[0].tag == 'properties'
        assert len(suite.findall('properties')) == 1
        for case in suite.findall('testcase'):
            assert {'name', 'classname'} <= case.attrib.keys()
            assert set(case.attrib) <= {'name', 'classname', 'assertions', 'time', 'status'}
            order = {'skipped': 0, 'error': 1, 'failure': 2, 'system-out': 3, 'system-err': 4}
            assert [order[c.tag] for c in case] == sorted(order[c.tag] for c in case)
            assert case.find('properties') is None and len(case.findall('system-out')) == 1
            assert case.find('system-out').text.startswith('Title: ')
            for skipped in case.findall('skipped'):
                assert not skipped.attrib and skipped.text


def test_junit_target_properties_are_unambiguous(tmp_path):
    source = report()
    source.manifest['config']['targets'].append({'name': 'other', 'model': 'second', 'url': 'http://other/v1'})
    source.checks.append(CheckResult(id='access', target='other', title='Endpoint access', status='pass', summary='Connected'))
    path = tmp_path / 'junit.xml'
    write_junit(source, path)
    suites = ET.parse(path).findall('testsuite')
    assert len(suites) == 2
    for suite in suites:
        properties = {p.get('name'): p.get('value') for p in suite.findall('properties/property')}
        cases = suite.findall('testcase')
        assert len({case.get('classname').split('.')[0] for case in cases}) == 1
        if cases[0].get('classname').startswith('other.'):
            assert properties['model'] == 'second' and properties['url'] == 'http://other/v1'


def test_blocked_saved_report_without_results_covers_selected_checks(tmp_path):
    source = report()
    source.overall, source.abort_reason, source.checks = 'blocked', 'Endpoint could not be reached', []
    path = tmp_path / 'blocked.xml'
    write_junit(source, path)
    cases = ET.parse(path).findall('.//testcase')
    assert [case.get('name') for case in cases] == ['access', 'json', 'tools', 'gpu']
    assert all(case.find('error').get('message') == source.abort_reason for case in cases)


def test_markdown_summary_preserves_comparisons_and_escapes_by_context(tmp_path):
    source = report()
    source.run_id = 'run|one'
    source.checks[0].summary = '# correctness 0.0% < allowed 100.0% > reference & stable | `limit`'
    source.abort_reason = '- partial < > & | `reason`'
    path = tmp_path / 'summary.md'
    write_summary_md(source, path, Path('runs/a|b/report.json'))
    text = path.read_text()
    assert r'| Endpoint response | Passed | \# correctness 0.0% &lt; allowed 100.0% &gt; reference &amp; stable \| \`limit\` |' in text
    assert 'run|one' not in text  # the terminal summary does not show the run id either
    # The stop reason sits behind Details on the run page and so out of the default summary; never raw.
    assert 'partial < >' not in text and 'Stopped:' not in text
    assert f"JSON: {Path('runs/a|b/report.json').resolve()}" in text


@pytest.mark.parametrize('reason,escaped', [
    ('> quoted', r'&gt; quoted'), ('* item', r'\* item'),
    ('1. item', r'1\. item'), ('``code``', r'\`\`code\`\`'),
])
def test_markdown_summary_escapes_leading_controls(tmp_path, reason, escaped):
    source = report()
    source.checks[0].summary = reason
    path = tmp_path / 'summary.md'
    write_summary_md(source, path, None)
    assert f'| Endpoint response | Passed | {escaped} |' in path.read_text()


@pytest.mark.parametrize("complete", [True, False])
def test_request_accounting_in_ci_artifacts(tmp_path, complete):
    from giraffe.reporting import request_count_summary

    source = report()
    target = {"sent": 2, "budget_counted": 2, "budget_counted_unsent": 1, "budget_exempt": 1,
              "saved_observations": 1, "budget_exempt_by_reason": {"preflight": 1}}
    source.observations["request_counts"] = {**target, "complete": complete, "available": True, "targets": {"local": target}}
    junit = tmp_path / "junit.xml"
    write_junit(source, junit)
    props = {item.get("name"): item.get("value")
             for item in ET.parse(junit).getroot().findall("testsuite/properties/property")}
    assert {key: value for key, value in props.items() if key.startswith("requests.")} == {
        "requests.sent": "2", "requests.budget_counted": "2", "requests.budget_exempt": "1",
        "requests.saved_observations": "1", "requests.complete": str(complete).lower(),
        "requests.available": "true",
    }
    summary = tmp_path / "summary.md"
    write_summary_md(source, summary, None)
    # Like the terminal, the summary carries the headline count line; the exempt breakdown is a verbose detail.
    assert request_count_summary(source) + "\n" in summary.read_text()
    assert "Exempt:" not in summary.read_text()
    assert ("(recovered; may be incomplete)" in summary.read_text()) is not complete


@pytest.mark.parametrize("saved", [1, 2])
def test_unavailable_recovered_request_counts_in_ci(tmp_path, saved):
    source = report()
    source.observations["request_counts"] = {
        "available": False, "complete": False, "saved_observations": saved,
    }
    junit = tmp_path / "junit.xml"
    write_junit(source, junit)
    props = {item.get("name"): item.get("value")
             for item in ET.parse(junit).getroot().findall("testsuite/properties/property")
             if item.get("name").startswith("requests.")}
    assert props == {"requests.available": "false", "requests.complete": "false"}
    summary = tmp_path / "summary.md"
    write_summary_md(source, summary, None)
    noun = "saved observation" if saved == 1 else "saved observations"
    assert f"Requests: counts unavailable for this recovered run · {saved} {noun}" in summary.read_text()


@pytest.mark.parametrize("counts", [None, {}, {"available": True, "sent": 1}])
def test_invalid_or_missing_counts_are_unavailable_in_ci(tmp_path, counts):
    source = report()
    if counts is not None:
        source.observations["request_counts"] = counts
    path = tmp_path / "junit.xml"
    write_junit(source, path)
    props = {item.get("name"): item.get("value")
             for item in ET.parse(path).getroot().findall("testsuite/properties/property")
             if item.get("name").startswith("requests.")}
    assert props == {"requests.available": "false"}
    summary = tmp_path / "summary.md"
    write_summary_md(source, summary, None)
    assert "Requests: not recorded for this report" in summary.read_text()


def test_junit_does_not_invent_missing_target_counts(tmp_path):
    source = report()
    row = {"sent": 1, "budget_counted": 1, "budget_counted_unsent": 0, "budget_exempt": 0,
           "saved_observations": 1, "budget_exempt_by_reason": {}}
    source.observations["request_counts"] = {
        **row, "available": True, "complete": True, "targets": {"other": row},
    }
    path = tmp_path / "junit.xml"
    write_junit(source, path)
    props = {item.get("name"): item.get("value")
             for item in ET.parse(path).getroot().findall("testsuite/properties/property")
             if item.get("name").startswith("requests.")}
    assert props == {"requests.available": "false", "requests.complete": "true"}


def test_markdown_and_junit_name_checks_from_the_same_model(tmp_path):
    source = make_report_with([make_check("correctness", "fail", "Wrong answer"), make_check("access", "pass")], overall="fail")
    markdown, junit = tmp_path / "summary.md", tmp_path / "junit.xml"
    write_summary_md(source, markdown, None)
    write_junit(source, junit)
    titles = [case.find("system-out").text.removeprefix("Title: ") for case in ET.parse(junit).findall(".//testcase")]
    assert titles == ["Answer correctness", "Endpoint response"]
    assert all(f"| {title} |" in markdown.read_text() for title in titles)


def _many_users_report():
    """32 users x 30 fixed conversations x 32 turns: 30,720 turn entries in one measurement window."""
    from tests.summary_fixtures import check, report
    users = [{"user_id": f"user-{u:02d}", "profile": "steady", "status": "pass", "output_tokens_per_second": 12.5,
              "outcomes": {"completed": 30, "attempted": 30, "errors": 0},
              "latency": {"ready_first_answer_ms": {"p95": 120.0}, "ready_completion_ms": {"p95": 900.0}},
              "coverage": {"status": "complete"},
              "conversations": [{"id": f"u{u}-c{c}", "mode": "fixed", "planned_turns": 32,
                                 "turns": [f"req-{u:02d}-{c:02d}-{k:02d}-0123456789abcdef" for k in range(32)]}
                                for c in range(30)]} for u in range(32)]
    window = {"phase": "measurement", "population": 32, "duration_seconds": 120, "planned_duration_seconds": 120,
              "users": users}
    return report([check("multi_user", "pass", metrics={"multi_user": {
        "worst_user": {"user_id": "user-07", "population": 32, "status": "pass"}, "windows": [window]}})])


def test_step_summary_for_a_large_multi_user_run_stays_under_github_limit(tmp_path):
    path = tmp_path / "summary.md"
    write_summary_md(_many_users_report(), path, tmp_path / "many-users.json")
    text = path.read_text()
    assert path.stat().st_size < 1024 * 1024
    assert text.startswith("## PASS · ") and "| Multi-user | Passed |" in text
    assert "- Worst served user: user-07 at 32 users · pass" in text and "- 32 users · 120 / 120 planned seconds" in text
    assert "user-00 · steady · pass · 12.5 tok/s · 30/30 completed" in text
    assert f"- Turn-by-turn evidence: {tmp_path / 'many-users.json'}" in text
    assert f"  - 22 more in {tmp_path / 'many-users.json'}" in text
    assert "Conversation " not in text and "Turn 1:" not in text and "req-00-00-00" not in text


@pytest.mark.parametrize("planned,planned_text", [(1200, "1,200"), (120.5, "120.5")])
def test_multi_user_lines_use_readable_units_without_exponents(tmp_path, planned, planned_text):
    value = _many_users_report()
    window = value.checks[0].metrics["multi_user"]["windows"][0]
    window.update(duration_seconds=1200, planned_duration_seconds=planned, users=window["users"][:2])
    for user, first, completion in zip(window["users"], (850, None), (2780, 2780)):
        user.update(output_tokens_per_second=1234, conversations=[],
                    latency={"ready_first_answer_ms": {"p95": first}, "ready_completion_ms": {"p95": completion}})
    path = tmp_path / "summary.md"
    write_summary_md(value, path, None)
    text = path.read_text()
    assert f"- 32 users · 1,200 / {planned_text} planned seconds\n" in text
    for user, timing in (("user-00", "850 ms / 2.78 s"), ("user-01", "unknown / 2.78 s")):
        assert (f"{user} · steady · pass · 1,234 tok/s · 30/30 completed · 0 errors · "
                f"ready first/completion p95 {timing} · complete\n") in text


def test_step_summary_backstop_drops_whole_sections_from_the_end(tmp_path, monkeypatch):
    from giraffe import ci_output
    value = _many_users_report()
    full = tmp_path / "full.md"
    write_summary_md(value, full, tmp_path / "report.json")
    sections = full.read_text().split("\n### ")
    limit = len(full.read_text().encode()) - len(sections[-2].encode())  # too small for the Multi-user section
    monkeypatch.setattr(ci_output, "STEP_SUMMARY_LIMIT_BYTES", limit)
    path = tmp_path / "bounded.md"
    write_summary_md(value, path, tmp_path / "report.json")
    text = path.read_text()
    assert len(text.encode()) <= limit and text.startswith("## PASS · ") and "### Report" in text
    assert "### Multi-user" not in text and "| Multi-user | Passed |" in text
    assert f"Some sections were left out to fit the GitHub step summary limit; see {tmp_path / 'report.json'}." in text
    for table in re.findall(r"(?:^\|.*\n)+", text, re.M):  # every kept table keeps its header and separator
        assert table.splitlines()[1].startswith("| ---")
