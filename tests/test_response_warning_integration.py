"""Streamed answer warnings survive the runner, retention, storage, and compact report."""

import json

import httpx
import pytest

from giraffe.cli_parser import load_report
from giraffe.models import RequestSpec, RunReport
from giraffe.planning import count_plan
from giraffe.reporting import _report_json_chunks, _retained, write_report
from giraffe.run_wire import api_report
from giraffe.runner import _Run, run_suite
from tests.test_client import Chunks, event, setup_client
from tests.test_performance import report, summary
from tests.test_response_plan import configured
from tests.virtual_clock import run_virtual


@pytest.mark.parametrize("check,finish,parts,warnings", [
    ("generation", "stop", ["Ottawa.\n"] * 36, ["repeated_tail"]),
    ("load", "length", ["Ottawa.\n"] * 36 + ["Ott"], ["repeated_tail"]),
    ("load", "stop", ["\n"] * 80, ["excessive_whitespace"]),
    ("generation", "stop", ["Ottawa.\n"] * 36 + ["\u2028"] * 40, ["repeated_tail", "excessive_whitespace"]),
    ("load", "length", ["Ottawa.\n"] * 36 + ["\u2028"] * 40, ["repeated_tail", "excessive_whitespace"]),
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


def test_shared_response_warning_counts_once_after_saving(monkeypatch, tmp_path):
    config = configured(retention="none", max_requests=6, limits={"min_samples": 3})
    replies = [
        "K7P4",
        "Ottawa.\n" * 36 + "\n" * 40,
        "The blue box holds seven red cards. The label on each card is K7P4.",
        *["The blue box holds seven red cards."] * 3,
    ]
    sent = []

    def respond(request):
        index = len(sent)
        sent.append(request)
        answer = replies[index]
        return httpx.Response(200, stream=Chunks([
            .01, event(answer[:2]), .01, event(answer[2:]),
            event(finish="stop", usage={"prompt_tokens": 24, "completion_tokens": 72 if index == 1 else 2}),
            b"data: [DONE]\n\n",
        ]), headers={"content-type": "text/event-stream"})

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **options: original(
        transport=httpx.MockTransport(respond), **options,
    ))
    live = run_virtual(monkeypatch, run_suite(config))
    saved = load_report(write_report(live, tmp_path))
    assert count_plan(config)["planned_total"] == len(sent) == len(saved.requests) == 6
    assert all(request.method == "POST" and request.url.path.endswith("/chat/completions") for request in sent)
    short_cap = config.effective_check("serving")["max_output_tokens"]
    assert [json.loads(request.content)["max_tokens"] for request in sent] == [
        *[short_cap] * 3, *[config.max_output_tokens] * 3,
    ]
    records = saved.requests
    assert [r.scenario for r in records] == ["initial", "warm", "warm", *["generation"] * 3]
    assert [r.score for r in records] == [True, False, True, None, None, None]
    assert all(r.valid and r.output == "" for r in records)
    evidence_start = {"access": 0, "serving": 0, "first_output": 1, "generation": 3}
    completed_checks = {check.id: check for check in saved.checks if check.status != "skipped"}
    assert completed_checks.keys() == evidence_start.keys()
    for check_id, start in evidence_start.items():
        check = completed_checks[check_id]
        assert check.evidence_ids == [r.id for r in records[start:]]
        assert (check.status, check.reasons) == ("pass", [])
    assert set(records[1].check_ids) == {"access", "serving", "first_output"}
    assert [r.model_dump().get("response_warnings", []) for r in records] == [
        [], ["repeated_tail", "excessive_whitespace"], [], [], [], [],
    ]
    assert api_report(saved)["response_warning_summary"]["count"] == 1
    assert summary(saved, window="full:warm")["metrics"]["response_warnings"]["value"] == 1
