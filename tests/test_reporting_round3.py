"""Round-three report render regressions; execution and retention stay unchanged."""

from giraffe.models import EvaluationEvidence
from tests.test_reporting import make_report


def test_html_tool_answer_dropped_by_retention_does_not_become_empty(tmp_path):
    from giraffe.models import RunReport
    from giraffe.reporting import write_report

    report = make_report(count=1)
    record = report.requests[0]
    report.overall = report.checks[0].status = 'fail'
    report.manifest['config']['retention'] = 'none'
    record.score, record.output, record.output_chars = False, '', 0
    record.evaluation = EvaluationEvidence(messages=[dict(role='user', content='Check the weather.')], scorer='tool')
    record.tool_calls = [dict(type='function', function=dict(name='weather', arguments='{}'))]
    json_path = write_report(report, tmp_path)
    saved = RunReport.model_validate_json(json_path.read_text())
    assert saved.requests[0].tool_calls == []


