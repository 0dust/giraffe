"""Streamed answer warnings survive the runner, retention, storage, and compact report."""

import pytest

from giraffe.models import RequestSpec, RunReport
from giraffe.reporting import _report_json_chunks, _retained
from giraffe.run_wire import api_report
from giraffe.runner import _Run
from tests.test_client import event, setup_client
from tests.test_performance import report, summary
from tests.virtual_clock import run_virtual


@pytest.mark.parametrize("check,finish,parts,warnings", [
    ("generation", "stop", ["Ottawa.\n"] * 36, ["repeated_tail"]),
    ("load", "length", ["Ottawa.\n"] * 36 + ["Ott"], ["repeated_tail"]),
    ("load", "stop", ["\n"] * 80, ["excessive_whitespace"]),
    ("generation", "length", ["This reply ends mid"], []),
    ("load", "stop", [f"| City {i} | Canada |\n" for i in range(36)], []),
])
def test_unscored_answer_retains_evidence_without_text(monkeypatch, check, finish, parts, warnings):
    async def scenario():
        chunks = [.25, event("The capital is Ottawa.\n"), *map(event, parts), .75,
                  event(finish=finish, usage={"prompt_tokens": 12, "completion_tokens": 120}),
                  b"data: [DONE]\n\n"]
        client, _, _ = setup_client(monkeypatch, chunks, timeout=2)
        config = client.config.model_copy(update={"checks": [check], "retention": "none"})
        run = _Run(config, None, None)
        spec = RequestSpec(fixture_id="text", check_ids=[check], scorer="none",
                           scenario="generation" if check == "generation" else "load_short_short_constant",
                           messages=[{"role": "user", "content": "Describe Canada."}],
                           max_tokens=120 if finish == "length" else 256)
        async with client:
            await run.request(client.target, client, spec)
        return _retained(report(run.records, config=config.model_dump(mode="json")))

    retained = run_virtual(monkeypatch, scenario())
    payload = "".join(_report_json_chunks(retained))
    assert "Ottawa" not in payload
    saved = RunReport.model_validate_json(payload)
    record, = saved.requests
    assert record.check_ids == [check]
    assert (record.status, record.outcome, record.valid, record.score) == ("completed", "ok", True, None)
    assert (record.output, record.finish_reason, record.output_tokens) == ("", finish, 120)
    assert (record.first_output_ms, record.elapsed_ms) == (250, 1000)
    metrics = summary(saved)["metrics"]
    assert metrics["output_throughput"]["value"] == 120
    assert metrics["length_capped"]["value"] == int(finish == "length")
    assert record.model_dump().get("response_warnings", []) == warnings
    row, = api_report(saved)["requests"]
    assert row["id"] == record.id
    assert row.get("response_warnings", []) == warnings


def test_whitespace_only_stream_keeps_no_answer_outcome(monkeypatch):
    async def scenario():
        client, _, _ = setup_client(monkeypatch, [event("\n" * 80), event(finish="stop"), b"data: [DONE]\n\n"])
        run = _Run(client.config, None, None)
        async with client:
            return await run.request(client.target, client, RequestSpec(
                fixture_id="blank", scenario="warm", check_ids=["serving"], scorer="none",
                messages=[{"role": "user", "content": "Describe Canada."}]))

    record = run_virtual(monkeypatch, scenario())
    assert record.status == "failed" and record.error_code == "no_answer_output"
    assert "response_warnings" not in record.model_dump()
