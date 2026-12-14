"""A passing GPU gate preserves shared response work and saved evidence."""

import httpx

from giraffe.cli_parser import load_report
from giraffe.first_answer import recheck_first_answer
from giraffe.planning import count_plan, request_plan
from giraffe.reporting import write_report
from tests.test_response_plan import CHECKS, OPTIONS, TARGET, configured, run, sent as sent
from tests.test_starting_gpu_memory import sample


def test_passing_guard_preserves_shared_response_work_and_first_answer_recheck(monkeypatch, sent, tmp_path):
    scrape_calls = []
    client = httpx.AsyncClient

    def respond(request):
        scrape_calls.append((request.method, request.url.path, len(sent)))
        return httpx.Response(200, text=sample(value=1024))

    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(respond)))
    target = TARGET | {"metrics_url": "http://local/metrics"}
    settings = {"test_options": OPTIONS | {"first_output": {"limits": {"first_output_ms": 3}}}}
    control = configured(targets=[target], **settings)
    guarded = configured(
        targets=[target | {"starting_gpu_memory": {"max_mib": 1024, "devices": ["0"]}}], **settings)
    assert count_plan(control) == count_plan(guarded)
    assert request_plan(control) == request_plan(guarded)

    comparisons = []
    early_scrapes = []
    gate_statuses = []
    for config, name in ((control, "control"), (guarded, "guarded")):
        report = run(monkeypatch, config)
        calls = [(target_name, spec.model_dump()) for target_name, spec in sent]
        early_scrapes.append([(method, path) for method, path, sends in scrape_calls if sends == 0])
        sent.clear()
        scrape_calls.clear()
        saved = load_report(write_report(report, tmp_path / name))
        counts = saved.observations["request_counts"]
        assert counts["sent"] == counts["budget_counted"] == count_plan(config)["planned_total"] == 6
        position = {record.id: index for index, record in enumerate(saved.requests)}
        checks = {check.id: check for check in saved.checks}
        membership = [[position[evidence_id] for evidence_id in checks[check].evidence_ids] for check in CHECKS]
        assert membership == [list(range(start, 6)) for start in (0, 0, 1, 3)]

        result = recheck_first_answer(saved, target="one", first_output_ms=1)
        original, revised = result["original"], result["revised"]
        assert original["evidence_ids"] == revised["evidence_ids"] == checks["first_output"].evidence_ids
        assert original["status"] == "pass" and revised["status"] == "fail"
        assert original["p95_ms"] == revised["p95_ms"] == 2
        gate = saved.observations["targets"]["one"].get("starting_gpu_memory", {})
        gate_statuses.append(gate.get("status"))
        comparisons.append((calls, counts))

    assert comparisons[0] == comparisons[1]
    assert gate_statuses == [None, "pass"]
    assert early_scrapes == [[], [("GET", "/metrics")]]
