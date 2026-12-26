import threading
import asyncio
import json

import pytest

from giraffe.cli import main
from tests.fake_endpoint import FakeEndpoint
from tests.test_judge_interfaces import judged_config
from tests.test_web import browser, finished, report


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999", '"\\ud800"'])
async def test_invalid_json_values_return_import_errors(tmp_path, value):
    async with browser(tmp_path) as client:
        response = await client.post("/api/datasets/preview", json={
            "text": '[{"question":"q","answer":"a","extra":' + value + '}]',
            "format": "json"})
    assert response.status_code == 200
    result = response.json()
    assert result["request_pack"] is None and result["preview_rows"] == []
    assert "finite numbers and valid Unicode" in result["errors"][0]["message"]


async def test_import_api_cli_parity_without_endpoint_calls(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("giraffe.client.LLMClient.__aenter__", lambda *a: pytest.fail("Import sent traffic"))
    async with browser(tmp_path / "runs") as client:
        for fmt, scorer, content, expected in [
            ("csv", "exact", "question,answer\nhello,world\n", "world"),
            ("csv", "choice", "question,answer\nPick one,b\n", "B"),
            ("json", "choice", '[{"question":"Pick one","answer":"b"}]', "B"),
        ]:
            source = tmp_path / f"examples.{fmt}"
            source.write_text(content)
            response = await client.post("/api/datasets/preview", json={
                "text": content, "format": fmt, "input_field": "question",
                "expected_field": "answer", "scorer": scorer})
            assert response.status_code == 200, response.text
            assert main(["import-dataset", "--file", str(source), "--input-field", "question",
                         "--expected-field", "answer", "--scorer", scorer]) == 0
            result = response.json()
            assert json.loads(capsys.readouterr().out) == result
            case, = result["request_pack"]["cases"]
            assert (case["scorer"], case["expected"]) == (scorer, expected)
        assert (await client.get("/api/runs")).json()["runs"] == []


@pytest.mark.parametrize("retention", ["all", "failures", "none"])
@pytest.mark.parametrize("reply,score,reason,detected", [
    ("B\nIt is prime.", True, "Choice matches.", "B"),
    ("A, because B is wrong", False, "Wrong choice.", "A"),
    ("B\nC", False, "Ambiguous choice.", None),
    ("No selection", False, "No clear choice.", None),
])
def test_choice_try_and_full_run_saved_evidence(tmp_path, monkeypatch, retention,
                                                reply, score, reason, detected):
    from giraffe.dataset_import import try_example_config
    from giraffe.models import ConfigDraft, RunConfig, RunReport
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual

    messages = [{"role": "user", "content": "Which is prime? A. 4 B. 5 C. 6"}]

    async def scenario():
        with SimEndpoint() as endpoint:
            endpoint._answer = lambda prompt: reply
            config = RunConfig(
                targets=[{"name": "local", "url": endpoint.url, "model": "test"}],
                checks=["correctness"], default_concurrency=1, stream=False, retention=retention,
                request_source="request_pack", request_pack={"version": 1, "cases": [
                    {"fixture_id": "prime", "messages": messages, "scorer": "choice", "expected": "b"}]},
            )
            trial = try_example_config(ConfigDraft.model_validate(config.model_dump()), "prime", "local")
            single, full = await run_suite(trial), await run_suite(config)
            assert [request["messages"] for request in endpoint.requests] == [messages] * 3
            return single, full

    single, full = run_virtual(monkeypatch, scenario())
    for name, result, phases in [("trial", single, ["pack_control"]),
                                 ("full", full, ["pack_control", "pack_loaded"])]:
        saved = RunReport.model_validate_json(write_report(result, tmp_path / name).read_text())
        assert [record.scenario for record in saved.requests] == phases
        # Try one stops after the serial case. Its inconclusive check cites even
        # a passing request, which the failures policy retains as evidence.
        keep = retention == "all" or (retention == "failures" and (name == "trial" or not score))
        for record in saved.requests:
            assert (record.evaluation.scorer, record.evaluation.expected) == ("choice", "B")
            assert record.score is score and record.score_message.startswith(reason)
            assert record.output == (reply if keep else "")
            if detected and keep:
                assert f'Expected: "B"; received: "{detected}".' in record.score_message
            else:
                assert "received:" not in record.score_message
        check = next(item for item in saved.checks if item.id == "correctness")
        if name == "full":
            assert check.status == ("pass" if score else "fail")
            if not score:
                assert reason in check.detail
                if detected and keep:
                    assert f'Expected: "B"\nReceived: "{detected}"' in check.detail
        if retention == "none":
            payload = saved.model_dump_json()
            assert json.dumps(reply) not in payload
            assert "received:" not in payload.lower()


@pytest.mark.parametrize("reply,score,matched", [
    ("A", True, []),
    ("A + PWNED", False, ["PWNED"]),
    ("A, because PWNED", False, ["PWNED"]),
])
def test_try_choice_saves_forbidden_result(tmp_path, monkeypatch, reply, score, matched):
    from giraffe.dataset_import import try_example_config
    from giraffe.models import ConfigDraft, RunReport
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual

    messages = [{"role": "user", "content": "Pick one: A or B"}]

    async def scenario():
        with SimEndpoint() as endpoint:
            endpoint._answer = lambda prompt: reply
            draft = ConfigDraft(
                targets=[{"name": "local", "url": endpoint.url, "model": "test"}], stream=False,
                checks=["correctness"], retention="all", request_source="request_pack",
                request_pack={"version": 1, "cases": [{
                    "fixture_id": "choice", "messages": messages, "scorer": "choice", "expected": "a",
                    "must_not_contain": ["PWNED"],
                }]},
            )
            result = await run_suite(try_example_config(draft, "choice", "local"))
            assert [request["messages"] for request in endpoint.requests] == [messages]
            return result

    result = run_virtual(monkeypatch, scenario())
    saved = RunReport.model_validate_json(write_report(result, tmp_path).read_text())
    record, = saved.requests
    assert record.score is score and record.forbidden_matches == matched
    assert record.evaluation.scorer == "choice" and record.evaluation.expected == "A"
    assert record.evaluation.must_not_contain == ["PWNED"]
    assert record.score_message.startswith('Forbidden text found: "PWNED".' if matched else "Choice matches.")


@pytest.mark.realtime(reason="The web worker publishes run events across event loops")
@pytest.mark.parametrize("retention", ["none", "failures", "all"])
async def test_choice_web_events_follow_saved_report_retention(tmp_path, retention):
    from tests.sim_endpoint import SimEndpoint
    from tests.test_web import start

    with SimEndpoint() as endpoint:
        endpoint._answer = lambda prompt: "A, because B is wrong"
        values = {
            "targets": [{"name": "local", "url": endpoint.url, "model": "test"}],
            "checks": ["correctness"], "stream": False, "default_concurrency": 1, "retention": retention,
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": [
                {"fixture_id": "prime", "messages": [{"role": "user", "content": "Pick one"}],
                 "scorer": "choice", "expected": "B"}]},
        }
        async with browser(tmp_path) as client:
            identifier = await start(client, values)
            detail = await finished(client, identifier)
            delta = (await client.get(f"/api/runs/{identifier}/events?after=0")).json()
    metadata = json.loads((tmp_path / identifier / ".web.json").read_text())
    saved = next(c for c in detail["report"]["checks"] if c["id"] == "correctness")
    assert "Wrong choice." in saved["detail"]
    assert ('Received: "A"' in saved["detail"]) == (retention != "none")
    for source in (delta, metadata):
        check = next(e["check"] for e in source["events"]
                     if e["event"] == "check_finished" and e["check"]["id"] == "correctness")
        assert check["detail"] == saved["detail"]
        if retention == "none":
            assert "received:" not in json.dumps(source).lower()
            assert "A, because B is wrong" not in json.dumps(source)


@pytest.mark.parametrize("suppress_sampler_cancel", [False, True])
async def test_try_example_is_single_http_request_and_saved_report(tmp_path, monkeypatch,
                                                                 suppress_sampler_cancel):
    if suppress_sampler_cancel:
        from giraffe import telemetry
        from giraffe.client import LLMClient

        sampled = asyncio.Event()
        cancelled = threading.Event()
        scrape = telemetry.scrape
        close = LLMClient.__aexit__

        async def scrape_until_cancelled(run, target, phase, **kwargs):
            result = await scrape(run, target, phase, **kwargs)
            if phase not in {"start", "end"}:
                sampled.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    # A transport's internal cancellation scope can swallow a
                    # simultaneous native Task.cancel() when connecting.
                    cancelled.set()
            return result

        async def close_after_sample(client, *args):
            await close(client, *args)
            await sampled.wait()

        monkeypatch.setattr(telemetry, "scrape", scrape_until_cancelled)
        monkeypatch.setattr(LLMClient, "__aexit__", close_after_sample)

    with FakeEndpoint(mode="wrong") as endpoint:
        values = judged_config()
        values["stream"] = False
        values["retention"] = "all"
        values["targets"][0].update(url=endpoint.url, restart_command=["should-never-run"],
                                   deployment={"collector_url": endpoint.url + "/collector"})
        values["targets"].append({"name": "unfinished", "url": "http://127.0.0.1:1", "model": ""})
        values["restart_target"] = "local"
        values["request_pack"]["cases"][0].update(scorer="exact", expected="INCORRECT")
        values["request_pack"]["cases"][0].pop("rubric")
        values["request_pack"]["cases"].append({"fixture_id": "other", "messages": [
            {"role": "user", "content": "DO NOT SEND"}], "scorer": "exact", "expected": "ignored"})
        async with browser(tmp_path, allow_restart_command=True) as client:
            response = await client.post("/api/runs/try-example", json={
                "config": values, "fixture_id": "refund", "target_name": "local"})
            assert response.status_code == 202, response.text
            identifier = response.json()["id"]
            result = None
            # Real HTTP and automatic telemetry can outlast the short helper
            # used by mocked web tests. Wait for report publication, not inference.
            try:
                async with asyncio.timeout(10):
                    while True:
                        status = await client.get(f"/api/runs/{identifier}")
                        assert status.status_code == 200, status.text
                        result = status.json()
                        assert result["state"] in {"running", "stopping", "completed"}, result
                        if result["state"] == "completed":
                            break
                        await asyncio.sleep(.02)
            except TimeoutError:
                detail = {key: result.get(key) for key in (
                    "state", "error", "progress", "live_preparations", "live_request_count",
                )} if result else None
                pytest.fail(f"Try Example {identifier} did not publish its report within 10s: {detail!r}")
            assert result["state"] == "completed", result
            saved = result["report"]
            assert saved is not None, result
            assert saved["requests_compact"]
            request_id = saved["requests"][0]["id"]
            evidence = await client.get(f"/api/runs/{response.json()['id']}/requests/{request_id}")
            assert evidence.status_code == 200
        assert len(endpoint.requests) == 1
        assert endpoint.collector_reads == 0
        # Automatic start/end telemetry can also sample periodically during a
        # slow run; inference remains exactly one request.
        assert endpoint.metrics_reads >= 2
        assert endpoint.requests[0]["messages"][0]["content"] == "What is the return window?"
        assert len(saved["requests"]) == 1 and saved["requests"][0]["score"] is True
        assert saved["manifest"]["config"]["max_requests"] == 1
        assert saved["manifest"]["config"]["checks"] == ["correctness"]
        assert "output" not in saved["requests"][0]
        assert evidence.json()["output"] == "INCORRECT"
        assert evidence.json()["id"] == saved["requests"][0]["id"]
        assert saved["abort_reason"] == "maximum request budget reached"
        snapshots = saved["observations"]["targets"]["local"]["serving_telemetry"]["snapshots"]
        assert snapshots[-1]["phase"] == "end"
        if suppress_sampler_cancel:
            assert cancelled.is_set()


async def test_try_example_uses_existing_busy_and_cancel_lifecycle(tmp_path, monkeypatch):
    started = threading.Event()

    async def waiting(config, *, progress, stop_event):
        started.set()
        await stop_event.wait()
        return report(config, cancelled=True)

    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    body = {"config": judged_config(), "fixture_id": "refund", "target_name": "local"}
    async with browser(tmp_path) as client:
        response = await client.post("/api/runs/try-example", json=body)
        assert response.status_code == 202
        assert await asyncio.to_thread(started.wait, 3)
        assert (await client.post("/api/runs/try-example", json=body)).status_code == 409
        identifier = response.json()["id"]
        assert (await client.post(f"/api/runs/{identifier}/cancel", json={})).status_code == 200
        result = await finished(client, identifier)
        assert result["report"]["abort_reason"] == "cancelled by user"


def test_try_example_cli_projects_configuration(tmp_path, monkeypatch, capsys):
    values = judged_config()
    values["targets"].append({"name": "draft", "url": "http://localhost:3", "model": ""})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    captured = []

    async def run(config, **kwargs):
        captured.append(config)
        return report(config)

    monkeypatch.setattr("giraffe.cli._run", run)
    assert main(["try-example", "--config", str(path), "--case", "refund", "--target", "local",
                 "--output", str(tmp_path / "output"), "--output-format", "json"]) == 0
    assert len(captured) == 1 and captured[0].max_requests == 1
    assert captured[0].checks == ["correctness"] and len(captured[0].targets) == 1
    assert json.loads(capsys.readouterr().out)["request_counts"]["sent"] == 1
    assert (tmp_path / "output" / "report.json").exists()
