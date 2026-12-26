"""Runner invariants: shared budgets, actual overlap, partial evidence and honest coverage."""

import asyncio
import json
import time
import uuid
from collections import Counter
from datetime import datetime, timezone

import pytest

from giraffe import clock, runner, states
from giraffe import reason_codes as rc
from giraffe.fixtures import TRUNCATED_ANSWER
from giraffe.models import Limits, RequestRecord, RunConfig, Target
from tests.reasons import assert_reasons
from tests.virtual_clock import run_virtual


class FakeClient:
    delay = .004
    active = 0
    peak = 0
    closed = []
    scenarios = []
    bad_target = None
    useful_event = True
    input_usage = True
    bad_sustained = False
    bad_mixed_gap = False
    initial_slow = False

    def __init__(self, target, config, *, max_connections=None):
        self.target, self.config = target, config

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        type(self).closed.append(self.target.name)

    async def ready(self, deadline):
        return True

    async def execute(self, spec, *, first_output_event=None):
        cls = type(self)
        cls.active += 1
        cls.peak = max(cls.peak, cls.active)
        cls.scenarios.append((self.target.name, spec.scenario))
        started = clock.monotonic()
        status = "completed"
        termination_reason = None
        try:
            await asyncio.sleep(cls.delay / 2)
            if first_output_event is not None and cls.useful_event:
                first_output_event.set()
            if spec.scenario == "client_deadline":
                await asyncio.sleep(1)
            else:
                await asyncio.sleep(cls.delay / 2)
            if spec.cancel_after_ms is not None or spec.cancel_after_chunks is not None:
                status = "cancelled"
                termination_reason = ("generation_chunk_limit" if spec.cancel_after_chunks is not None
                                      else "intentional_cancellation_deadline")
        except asyncio.CancelledError:
            # Mirrors the real transport, preserving partial evidence on close.
            status = "cancelled"
        finally:
            cls.active -= 1
        output = json.dumps(spec.expected) if spec.scorer == "json" else str(spec.expected or "answer")
        if spec.scorer == "none":
            output = ("blue [END] green" if spec.fixture_id.startswith("limits.stop_control")
                      else "blue" if spec.fixture_id.startswith("limits.stop.") else "1 2")
        if cls.bad_target == self.target.name and spec.scorer != "none":
            output = "wrong"
        elapsed = (clock.monotonic()-started)*1000
        if cls.bad_sustained and spec.scenario == "sustained":
            elapsed = 500
        first_output = 500 if cls.initial_slow and spec.scenario == "initial" else 2
        return RequestRecord(
            id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
            scenario=spec.scenario, check_ids=spec.check_ids,
            started_at=datetime.now(timezone.utc).isoformat(), status=status,
            http_status=200, valid=status == "completed", output=output,
            output_chars=len(output), output_tokens=2,
            first_read_output_tokens=1, last_read_output_tokens=2,
            input_tokens=max(1, spec.input_chars//4) if cls.input_usage else None,
            input_chars=spec.input_chars, elapsed_ms=elapsed, stream_end_ms=elapsed if status == "completed" else None,
            first_output_ms=first_output, last_output_ms=first_output + 2,
            answer_chunks=(spec.cancel_after_chunks or 2) if spec.stream else 0,
            answer_reads=2 if spec.stream else 0, first_read_answer_chars=max(1, len(output)//2),
            chunks=2, stream=spec.stream, stream_terminated=True,
            finish_reason=None if status == "cancelled" else "stop",
            termination_reason=termination_reason,
            client_cancelled_at_ns=time.time_ns() if termination_reason == "generation_chunk_limit" else None,
            requested_max_tokens=spec.max_tokens or 128,
            max_stream_gap_ms=500 if cls.bad_mixed_gap and spec.scenario == "fairness_short" else 2,
        )


@pytest.fixture(autouse=True)
def client(monkeypatch, local_tokenizer):
    for name, value in {"delay": .004, "active": 0, "peak": 0, "closed": [], "scenarios": [],
                        "bad_target": None, "useful_event": True, "input_usage": True,
                        "bad_sustained": False, "bad_mixed_gap": False,
                        "initial_slow": False}.items():
        monkeypatch.setattr(FakeClient, name, value)
    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    # These runner tests exercise request lifecycles with fake endpoints. Runtime
    # discovery and evidence negotiation have dedicated transport integration tests.
    from giraffe import telemetry
    original_scrape = telemetry.scrape
    async def no_discovery(run, target, phase, **kwargs):
        if target.metrics_url or run.config.metrics or "gpu" in run.config.checks:
            return await original_scrape(run, target, phase, **kwargs)
        return {"status": "unavailable", "reason": "Fake endpoint has no exporter", "samples": [],
                "elapsed_seconds": 0, "unavailable": []}
    monkeypatch.setattr("giraffe.telemetry.scrape", no_discovery)
    from giraffe.client import LLMClient
    monkeypatch.setattr(LLMClient, "token_evidence_probe", lambda self: None)
    return FakeClient


def after_parts(summary):
    """The verdict sentence after the five cancellation statuses every cancellation summary starts with."""
    assert summary.startswith("Client cancelled: "), summary
    return summary.split("answer check: ", 1)[1].split(". ", 1)[1]


def stopped_evidence():
    """Server-stop evidence of one probe whose native abort was verified."""
    return {"status": "pass", "attempted": 1, "completed": 1, "planned": 1, "runtime": "vllm",
            "probes": [{"status": "pass", "followup_id": "followup", "followup_valid": True,
                        "server_stop": {"status": "pass", "reason": "stopped", "summary": "Aborted."}}]}


def stop_verified(monkeypatch):
    """Server stop passes, so a test judges the rest of the cancellation check (no trace setup needed)."""
    import giraffe.backend_cancellation

    async def verified(run, target, client, fixtures):
        run.observations[target.name]["backend_cancellation"] = stopped_evidence()

    monkeypatch.setattr(giraffe.backend_cancellation, "exercise", verified)


def config(**kwargs):
    values = dict(targets=[Target(name="service", model="local", url="http://localhost:1234")],
                  checks=["serving"], samples=2, concurrency=2, max_requests=100,
                  max_duration_seconds=5, request_timeout_seconds=2,
                  context_limit=512, sustained_seconds=.015,
                  limits=Limits(min_samples=2))
    return RunConfig(**(values | kwargs))


def load_config(*, rate=40, duration=.1, criteria=None, **updates):
    settings = {
        "profile": {size: {"input_tokens": n, "output_tokens": cap} for size, n, cap in
                    [("short", 64, 8), ("medium", 96, 16), ("long", 128, 32)]},
        "workloads": {"combinations": {"selected": ["short_short"]}},
        "patterns": {"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [rate]},
        "schedule": {"duration_seconds": 1},
        "pass_criteria": {"max_completion_ms": 1000, "min_valid_responses": 2, **(criteria or {})},
    }
    configured = config(**({"checks": ["load"], "load_test": settings} | updates))
    configured.load_test.schedule.duration_seconds = duration
    return configured


def load_point(report, target="service", index=0):
    return check(report, "load", target).metrics["points"][index]


def load_group(report, target="service", index=0):
    return load_point(report, target, index)["groups"][0]


def test_overlap_verdict_explains_plain_reason_and_rerun_settings(monkeypatch, client):
    async def scenario():
        report = await runner.run_suite(config(checks=["correctness"], stream=False, default_concurrency=2))
        check = next(c for c in report.checks if c.id == "correctness")
        assert check.status == "inconclusive"
        assert "streaming was disabled" in check.summary
        assert "could not be checked under concurrent load" in check.summary
        # Engine not identified: the shared neutral remedy, never a guessed engine setting.
        assert "parallel request limit of the server" in check.summary and "--simultaneous-limit 1 --default-concurrency 1" in check.summary
        assert "OLLAMA_NUM_PARALLEL" not in check.summary and "with streaming on" in check.summary
        assert "sequentially" in check.summary
        assert "--concurrency 2" not in check.summary and "--samples" not in check.summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("check_id", ["correctness", "json"])
@pytest.mark.parametrize("concurrency", [1, 2, 4])
def test_serialized_server_overlap_remedy_preserves_sequential_scope(client, monkeypatch, check_id, concurrency):
    async def scenario():
        original, lock = client.execute, asyncio.Lock()

        async def serialized(self, spec, **kwargs):
            queued = clock.monotonic()
            async with lock:
                waited = (clock.monotonic() - queued) * 1000
                record = await original(self, spec, **kwargs)
                return record.model_copy(update={field: getattr(record, field) + waited
                    for field in ("elapsed_ms", "first_output_ms", "last_output_ms", "stream_end_ms")})

        monkeypatch.setattr(client, "execute", serialized)
        report = await runner.run_suite(config(checks=[check_id], structured_json=True, concurrency=concurrency, default_concurrency=concurrency))
        check = next(c for c in report.checks if c.id == check_id)
        assert check.status == ("pass" if concurrency == 1 else "inconclusive")
        assert all(r.score is True for r in report.requests)
        if concurrency > 1:
            assert "could not be checked under concurrent load" in check.summary
            assert "server concurrency is unverified" in check.summary
            assert "parallel request limit of the server" in check.summary and "OLLAMA_NUM_PARALLEL" not in check.summary
            assert f"to at least {concurrency}" in check.summary
            assert "--simultaneous-limit 1 --default-concurrency 1" in check.summary and "sequentially" in check.summary
            assert "--concurrency 2" not in check.summary and "--samples" not in check.summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("check_id", ["first_output", "generation"])
def test_serial_timing_sample_remedy_changes_the_serial_sample_count(monkeypatch, client, check_id):
    async def scenario():
        report = await runner.run_suite(config(checks=[check_id], samples=2,
            limits=Limits(min_samples=5, first_output_ms=1000, latency_ms=1000)))
        check = next(c for c in report.checks if c.id == check_id)
        assert check.status == "inconclusive"
        assert "--samples" in check.summary and "at least 5" in check.summary
        assert "idle load-generator" not in check.summary
        assert "concurrency of at least 2" not in check.summary
        if check_id == "first_output":
            assert "test_options.first_output.samples" not in check.summary
        else:
            assert "test_options.generation.samples" in check.summary
        enough = await runner.run_suite(config(checks=[check_id], samples=5,
            limits=Limits(min_samples=5, first_output_ms=1000, latency_ms=1000)))
        assert next(c for c in enough.checks if c.id == check_id).status == "pass"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("reason,expected", [
    ("maximum run duration reached", "Run deadline reached"),
    ("maximum request budget reached", "Request budget reached"),
])
def test_timing_sampling_stopped_by_budget_names_the_budget(reason, expected):
    from tests.test_timing import request

    settings = config(checks=["first_output"], samples=5,
                      limits=Limits(min_samples=5, first_output_ms=1000))
    state = runner._Run(settings, None, None)
    state.records = [request(str(i), start=i * 1000).model_copy(update={
        "target": "service", "scenario": "warm", "check_ids": ["first_output"],
    }) for i in range(2)]
    state.reason = reason
    state.unfinished["service"].add("first_output")
    result = next(c for c in runner._checks(state, settings.targets[0]) if c.id == "first_output")
    assert expected in result.summary
    assert "set samples" not in result.summary


def test_unscored_measurement_at_token_cap_keeps_timing_sample_remedy():
    from giraffe.models import CheckResult
    from tests.test_timing import request

    settings = config(checks=["generation"], samples=2, limits=Limits(min_samples=5))
    result = CheckResult(id="generation", title="Generation", target="service", status="inconclusive",
                         summary="Too few timing samples.", metrics={"reason_code": "insufficient_timing_samples"})
    record = request().model_copy(update={"score": None, "finish_reason": "length", "requested_max_tokens": 128})
    summary = runner._verdict_summary(result, settings, [record], "")
    assert "--samples" in summary and "at least 5" in summary
    assert "max_output_tokens" not in summary


def test_uncapped_budget_remediation_is_never_blank():
    from giraffe.models import CheckResult

    settings = config(checks=["correctness"], max_requests=None, max_duration_seconds=None)
    result = CheckResult(id="correctness", title="Correctness", target="service", status="inconclusive",
                         summary="No applicable requests completed within the run budget.")
    assert "To conclude, ." not in runner._verdict_summary(result, settings, [], "")


def test_different_observed_model_warns_without_failing_answers(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def aliased(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            record.observed_model = "actual-backend-model"
            return record

        monkeypatch.setattr(client, "execute", aliased)
        report = await runner.run_suite(config(checks=["serving"]))
        assert check(report, "serving").status == "pass"
        warnings = [warning for warning in report.warnings if "requested model" in warning]
        assert len(warnings) == 1
        assert "actual-backend-model" in warnings[0] and "verify the served model" in warnings[0]

    run_virtual(monkeypatch, scenario())


def test_core_runs_compare_measurements_after_grading_limit_change(monkeypatch, client):
    async def scenario():
        from giraffe.reporting import compare_baseline

        reports = []
        for threshold in (1000, .001):
            reports.append(await runner.run_suite(config(checks=["first_output"], samples=6,
                limits=Limits(min_samples=2, first_output_ms=threshold, regression_percent=1000000))))
        previous, current = reports
        assert check(previous, "first_output").status == "pass"
        assert check(current, "first_output").status == "fail"
        compared = compare_baseline(current, previous)
        assert check(compared, "baseline").status == "pass"
        assert compared.overall == "fail"
        assert any(target["comparisons"] for target in compared.baseline["targets"])

    run_virtual(monkeypatch, scenario())


def test_saved_version_three_timing_baseline_requires_rerun(client, monkeypatch, tmp_path):
    from giraffe.models import RunReport
    from giraffe.reporting import compare_baseline, save_baseline_report
    from tests.test_reporting import baseline_check

    original = client.execute
    first_output_ms = 12

    async def timed(self, spec, **kwargs):
        record = await original(self, spec, **kwargs)
        record.first_output_ms = first_output_ms
        record.last_output_ms = record.elapsed_ms = first_output_ms + 10
        return record

    monkeypatch.setattr(client, "execute", timed)
    settings = config(checks=["first_output"], samples=6)
    # Virtual time: the 5 s run cap and 2 s request timeout can't cut a run short under load.
    baseline = run_virtual(monkeypatch, runner.run_suite(settings))
    historical = baseline.model_copy(deep=True)
    historical.manifest["timing_measurement_version"] = 3
    # The previous timer included time spent waiting for a connection.
    for record in historical.requests:
        record.first_output_ms += 66
        record.last_output_ms += 66
        record.elapsed_ms += 66
    source = tmp_path / "historical.json"
    source.write_text(historical.model_dump_json())
    saved = tmp_path / "baseline.json"
    save_baseline_report(source, saved)

    first_output_ms = 45
    current = run_virtual(monkeypatch, runner.run_suite(settings))
    result = compare_baseline(current, RunReport.model_validate_json(saved.read_bytes()))
    assert baseline_check(result).status == "inconclusive"
    assert "rerun the baseline" in baseline_check(result).summary
    assert current.manifest["timing_measurement_version"] == 4

    result = compare_baseline(current, baseline)
    assert baseline_check(result).status == "fail"
    assert any(row["metric"] == "first_output_ms" and row["status"] == "fail"
               for row in result.baseline["targets"][0]["comparisons"])


def test_error_threshold_stop_has_actionable_remediation_without_run_caps(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def failed(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            record.status, record.valid, record.http_status = "failed", False, 500
            return record

        monkeypatch.setattr(client, "execute", failed)
        report = await runner.run_suite(config(checks=["serving", "correctness"],
            max_requests=None, max_duration_seconds=None, stop_after_errors=1))
        assert report.abort_reason == "error threshold reached"
        result = check(report, "correctness")
        assert result.status == "inconclusive"
        assert "request errors" in result.summary and "fix the error cause" in result.summary
        assert "To conclude, ." not in result.summary

    run_virtual(monkeypatch, scenario())


def test_error_threshold_stop_preserves_connection_cause_for_unfinished_checks(client, monkeypatch):
    async def scenario():
        async def disconnected(self, spec, **kwargs):
            return RequestRecord(id=uuid.uuid4().hex, target=self.target.name,
                fixture_id=spec.fixture_id, scenario=spec.scenario, check_ids=spec.check_ids,
                started_at="2026-10-19T00:00:00Z", status="failed", error="request failed (ConnectError)", error_code="request_failed", exception_class="ConnectError")

        monkeypatch.setattr(client, "execute", disconnected)
        report = await runner.run_suite(config(checks=["serving", "correctness"], stop_after_errors=1))
        assert report.abort_reason == "error threshold reached"
        result = check(report, "correctness")
        assert result.status == "inconclusive"
        assert result.summary.startswith("Could not connect to http://localhost:1234 (ConnectError); no checks could run")
        assert "request errors" in result.summary and "fix the error cause" in result.summary
        assert result.remediation["code"] == "endpoint_unavailable"

    run_virtual(monkeypatch, scenario())


def test_capped_answer_summary_does_not_claim_inference_failed(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def capped(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            return record.model_copy(update={"output": "Let me reason through the answer",
                                             "finish_reason": "length"})

        monkeypatch.setattr(client, "execute", capped)
        report = await runner.run_suite(config(checks=["correctness"], concurrency=1, default_concurrency=1))
        result = check(report, "correctness")
        assert result.status == "inconclusive"
        assert all(record.status == "completed" for record in report.requests)
        assert "no complete, locally scored answer" in result.summary
        assert "inference or answer evaluation did not complete" not in result.summary
        assert "max_output_tokens" in result.summary

    run_virtual(monkeypatch, scenario())


def test_serial_generation_measurement_remedy_does_not_raise_concurrency():
    from tests.test_timing import request

    settings = config(checks=["generation"], stream=False,
        limits=Limits(min_samples=2, stream_gap_ms=1000))
    state = runner._Run(settings, None, None)
    # This remedy assumes qualified timing; live client-delay behavior is tested separately.
    state.records = [request(f"generation-{index}", start=index * 2000).model_copy(update={
        "target": "service", "stream": False, "answer_chunks": 0,
    }) for index in range(2)]
    check = next(c for c in runner._checks(state, settings.targets[0]) if c.id == "generation")
    assert check.metrics["timing_quality"]["status"] == "qualified"
    assert check.metrics["completed"] == 2
    assert check.metrics["measured_gap_samples"] == 0
    assert check.metrics["missing_timing_metrics"] == ["stream_gap_ms"]
    assert check.status == "inconclusive"
    assert "stream: true" in check.summary and "buffering" in check.summary
    assert "concurrency of at least 2" not in check.summary


SUITE_CAP = ("max_output_tokens (--max-output-tokens, or in the web UI: Launch step > "
             "Edit advanced configuration > Advanced editor)")


def exhaust_reasoning(client, monkeypatch, exhausted=lambda spec: True):
    original = client.execute

    async def reasoning_only(self, spec, **kwargs):
        record = await original(self, spec, **kwargs)
        if not exhausted(spec):
            return record
        return record.model_copy(update={"output": "", "reasoning": "still thinking",
            "reasoning_tokens": spec.max_tokens, "completion_tokens": spec.max_tokens,
            "valid": False, "finish_reason": "length",
            "error": "reasoning exhausted the output budget before an answer", "error_code": "reasoning_budget_exhausted"})

    monkeypatch.setattr(client, "execute", reasoning_only)


@pytest.mark.parametrize("checks,options,field,allowance", [
    (["access", "serving", "correctness", "first_output"], {}, SUITE_CAP, 128),
    (["serving"], {}, SUITE_CAP, 128),
    (["correctness"], {"correctness": {"max_output_tokens": 16}}, "test_options.correctness.max_output_tokens", 16),
    (["access", "serving", "first_output"], {"serving": {"max_output_tokens": 16},
                                            "first_output": {"max_output_tokens": 8}}, "test_options.serving.max_output_tokens", 16),
    (["access", "serving", "first_output"], {"first_output": {"max_output_tokens": 16}}, "test_options.first_output.max_output_tokens", 16),
    (["access"], {"serving": {"max_output_tokens": 16}}, SUITE_CAP, 128),
])
def test_builtin_output_budget_remedy_names_effective_configured_allowance(client, monkeypatch, checks, options, field, allowance):
    async def scenario():
        exhaust_reasoning(client, monkeypatch)
        report = await runner.run_suite(config(checks=checks, max_output_tokens=128, test_options=options,
                                              concurrency=1, default_concurrency=1))
        assert {record.requested_max_tokens for record in report.requests} == {allowance}
        for result in report.checks:
            if result.id not in checks:
                continue
            assert result.status == "inconclusive"
            assert f"raise {field} above {allowance}" in result.summary
            assert "increasing max_output_tokens alone will not" not in result.summary
            assert "test_options.access.max_output_tokens" not in result.summary

    run_virtual(monkeypatch, scenario())


def test_explicit_suite_cap_is_sent_unchanged_and_named(client, monkeypatch):
    async def scenario():
        exhaust_reasoning(client, monkeypatch)
        checks = ["access", "serving", "correctness", "first_output"]
        report = await runner.run_suite(config(checks=checks, max_output_tokens=64))
        assert {record.requested_max_tokens for record in report.requests} == {64}
        for check_id in checks:
            assert f"raise {SUITE_CAP} above 64 " in check(report, check_id).summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("exhausted,options,judged,field,allowance", [
    ("correctness", {"serving": 100}, "serving", SUITE_CAP, 128),
    ("correctness", {"serving": 512}, "serving", SUITE_CAP, 128),
    ("correctness", {"serving": 512, "correctness": 200}, "serving", "test_options.correctness.max_output_tokens", 200),
    ("json", {"serving": 512}, "serving", SUITE_CAP, 128),
    ("json", {"serving": 512, "json": 200}, "serving", "test_options.json.max_output_tokens", 200),
    ("correctness json", {"serving": 512, "correctness": 200}, "serving",
     "test_options.correctness.max_output_tokens", 200),
    ("generation", {"serving": 512}, "serving", SUITE_CAP, 128),
    ("generation", {"serving": 512, "generation": 200}, "serving", "test_options.generation.max_output_tokens", 200),
    ("generation", {"first_output": 512}, "first_output", SUITE_CAP, 128),
    ("generation", {"first_output": 512, "generation": 200}, "first_output",
     "test_options.generation.max_output_tokens", 200),
])
def test_shared_check_remedy_names_the_cap_of_the_exhausted_requests(client, monkeypatch, exhausted, options, judged,
                                                                    field, allowance):
    async def scenario():
        exhaust_reasoning(client, monkeypatch, lambda spec: set(exhausted.split()) & set(spec.check_ids))
        report = await runner.run_suite(config(
            checks=[judged, *exhausted.split()], max_output_tokens=128,
            test_options={name: {"max_output_tokens": cap} for name, cap in options.items()}))
        result = check(report, judged)
        assert result.status == "inconclusive"
        assert f"raise {field} above {allowance} " in result.summary

    run_virtual(monkeypatch, scenario())


def test_each_check_names_its_own_cap_when_every_request_is_exhausted(client, monkeypatch):
    async def scenario():
        exhaust_reasoning(client, monkeypatch)
        report = await runner.run_suite(config(checks=["serving", "correctness"], max_output_tokens=128,
                                              test_options={"serving": {"max_output_tokens": 100}}))
        assert "raise test_options.serving.max_output_tokens above 100 " in check(report, "serving").summary
        assert f"raise {SUITE_CAP} above 128 " in check(report, "correctness").summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("exhausted,answered,field,allowance", [
    ("generation", "correctness", SUITE_CAP, 128),
    ("json", "correctness", SUITE_CAP, 128),
    ("correctness", "generation", "test_options.correctness.max_output_tokens", 16),
])
def test_good_answers_that_end_at_their_cap_do_not_choose_the_remedy(client, monkeypatch, exhausted, answered,
                                                                    field, allowance):
    async def scenario():
        exhaust_reasoning(client, monkeypatch, lambda spec: exhausted in spec.check_ids)
        reply = client.execute

        async def ends_at_cap(self, spec, **kwargs):
            record = await reply(self, spec, **kwargs)
            return record.model_copy(update={"finish_reason": "length"}) if answered in spec.check_ids else record

        monkeypatch.setattr(client, "execute", ends_at_cap)
        report = await runner.run_suite(config(
            checks=["serving", exhausted, answered], max_output_tokens=128,
            test_options={"correctness": {"max_output_tokens": 16}}))
        assert any(record.finish_reason == "length" and record.valid and answered in record.check_ids
                   for record in report.requests)
        assert f"raise {field} above {allowance} " in check(report, "serving").summary

    run_virtual(monkeypatch, scenario())


def capped_record(source, cap, **workload):
    return RequestRecord(id=uuid.uuid4().hex, target="service", fixture_id="answer", scenario="correctness",
                         check_ids=["serving", "correctness"], started_at="now", status="completed",
                         finish_reason="length", requested_max_tokens=cap,
                         workload={"request_source": source, **workload})


def test_custom_fixture_cap_does_not_replace_the_builtin_cap_in_the_remedy():
    settings = config(checks=["serving", "correctness"], max_output_tokens=512,
                      test_options={"serving": {"max_output_tokens": 512}})
    records = [capped_record("builtin", 128), capped_record("custom_fixtures", 512)]
    assert f"raise {SUITE_CAP} above 128 " in runner._output_budget_guidance(settings, records, "serving")


def test_request_pack_caps_keep_their_own_remedy():
    cases = [{"fixture_id": f"case-{cap}", "messages": [{"role": "user", "content": "question"}],
              "scorer": "exact", "expected": "answer", "max_tokens": cap} for cap in (32, 64)]
    settings = _pack_config(checks=["load", "serving", "correctness"], max_output_tokens=128,
                            request_pack={"version": 1, "cases": cases})
    records = [capped_record("request_pack", cap, case_id=f"case-{cap}") for cap in (32, 64)]
    guidance = runner._output_budget_guidance(settings, records, "serving")
    assert guidance.startswith("the affected fixtures request 32, 64 tokens below the configured default; "
                               "increasing max_output_tokens alone will not change those requests.")


def test_missing_cap_usage_remedy_does_not_raise_output_budget(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def no_cap_usage(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            if spec.fixture_id.startswith("limits.output_cap"):
                record.output_tokens = record.completion_tokens = None
            return record

        monkeypatch.setattr(client, "execute", no_cap_usage)
        report = await runner.run_suite(config(checks=["cancellation"]))
        check = next(c for c in report.checks if c.id == "cancellation")
        assert check.status == "inconclusive"
        assert "Output token usage" in check.summary
        assert "completion token usage" in check.summary
        assert "raise max_output_tokens" not in check.summary

    run_virtual(monkeypatch, scenario())


def test_budget_verdict_has_real_plan_minimum(monkeypatch, client):
    async def scenario():
        from giraffe.planning import request_plan

        configured = config(checks=["access", "serving", "correctness"], max_requests=1)
        report = await runner.run_suite(configured)
        minimum = request_plan(configured)["known_total"]
        check = next(c for c in report.checks if c.id == "correctness")
        assert check.status == "inconclusive"
        assert f"max_requests (or --max-requests) to at least {minimum}" in check.summary
        assert "select fewer checks" in check.summary

    run_virtual(monkeypatch, scenario())


def test_sustained_verdict_names_required_duration(monkeypatch, client):
    async def scenario():
        client.delay = .03
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=.5,
            max_duration_seconds=.12, limits=Limits(min_samples=2, recovery_max_ratio=3)))
        check = next(c for c in report.checks if c.id == "recovery")
        assert check.status == "inconclusive"
        assert "0.5 seconds" in check.summary
        assert "2 successful" in check.summary

    run_virtual(monkeypatch, scenario())


def test_dead_endpoint_keeps_verdicts_and_reports_connection_cause(client, monkeypatch):
    async def scenario():
        async def disconnected(self, spec, **kwargs):
            return RequestRecord(id=uuid.uuid4().hex, target=self.target.name,
                fixture_id=spec.fixture_id, scenario=spec.scenario, check_ids=spec.check_ids,
                started_at="2026-10-19T00:00:00Z", status="failed", error="request failed (ConnectError)", error_code="request_failed", exception_class="ConnectError")

        monkeypatch.setattr(client, "execute", disconnected)
        report = await runner.run_suite(config(checks=["access", "serving", "load"]))
        assert report.overall == "fail"
        expected = "Could not connect to http://localhost:1234 (ConnectError); no checks could run"
        assert report.observations["summary"] == expected
        load_summary = next(c for c in report.checks if c.id == "load").summary
        assert expected in load_summary
        assert len(load_summary.split(". ")) <= 2
        assert next(c for c in report.checks if c.id == "access").status == "blocked"

    run_virtual(monkeypatch, scenario())


def test_timing_failure_summary_names_observed_limit_and_server_remedy(monkeypatch, client):
    async def scenario():
        report = await runner.run_suite(config(checks=["first_output"], limits=Limits(min_samples=2, first_output_ms=1)))
        check = next(c for c in report.checks if c.id == "first_output")
        assert check.status == "fail"
        assert "first output 2 ms > allowed 1 ms" in check.summary
        assert "fix the first-output delay" in check.summary

    run_virtual(monkeypatch, scenario())


def test_serving_failure_summary_names_error_rate(client, monkeypatch):
    async def scenario():
        async def invalid(self, spec, **kwargs):
            return RequestRecord(id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
                scenario=spec.scenario, check_ids=spec.check_ids, started_at="2026-10-19T00:00:00Z",
                status="failed", http_status=503, error="HTTP 503")

        monkeypatch.setattr(client, "execute", invalid)
        report = await runner.run_suite(config(checks=["serving"]))
        check = next(c for c in report.checks if c.id == "serving")
        assert check.status == "fail"
        assert "error rate 100.0% > allowed 0.0%" in check.summary
        assert "Could not connect" not in check.summary

    run_virtual(monkeypatch, scenario())


def test_wrong_answer_summary_has_expected_and_received(monkeypatch, client):
    async def scenario():
        client.bad_target = "service"
        report = await runner.run_suite(config(checks=["correctness"]))
        check = next(c for c in report.checks if c.id == "correctness")
        assert check.status == "fail"
        # The short verdict keeps the answers in the detail layer.
        assert '\nExpected: "T8R2"\nReceived: "wrong"' in check.detail  # one fact per detail line
        assert "Expected:" not in check.summary
        # Counts read against the limit once, every wrong fixture is listed, not only the first.
        assert "0 of 3 answers correct (0%; required 100%)" in check.summary
        assert "Observed: correctness" not in check.summary + check.detail
        assert check.summary.count(" wrong in 1 of 1") == 3
        # Two fixtures were wrong only while overlapping and never ran alone; the third was wrong alone.
        # Its solo miss says nothing about the other two, so concurrency stays a possible cause for them.
        assert check.metrics["evidenced_overlap"] >= 2
        assert check.metrics["concurrency_role"] == "untested"
        assert ("Wrong while requests overlapped and never sent alone: correctness.arithmetic.v1, "
                "correctness.extraction.v2;") in check.detail
        assert "not the cause" not in check.detail
        assert "--simultaneous-limit 1 --default-concurrency 1" in check.summary

    run_virtual(monkeypatch, scenario())


def test_all_unfinished_default_verdicts_offer_a_remedy(monkeypatch, client):
    async def scenario():
        report = await runner.run_suite(config(checks=[*RunConfig.model_fields["checks"].get_default(call_default_factory=True), "load"],
            max_requests=32, concurrency=4, max_duration_seconds=.01))
        unfinished = [check for check in report.checks if check.status in {"fail", "inconclusive"}]
        assert any(check.id == "load" for check in unfinished)
        assert all("To conclude," in check.summary or "--max-duration" in check.summary for check in unfinished), [(check.id, check.summary) for check in unfinished]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize(("outcome", "status", "load_count"), [
    ("pass", "pass", 4),
    ("fail", "fail", 4),
    ("stop", "inconclusive", 1),
])
def test_mixed_serving_and_load_keeps_reasons_and_evidence_on_disk(monkeypatch, client, tmp_path, outcome, status, load_count):
    from giraffe.cli_parser import load_report
    from giraffe.reporting import write_report

    async def scenario():
        stop = asyncio.Event()
        if outcome == "stop":
            original = client.execute

            async def stop_on_load(self, spec, **kwargs):
                if spec.load_point and not spec.scenario.startswith("load_calibration_"):
                    stop.set()
                return await original(self, spec, **kwargs)

            monkeypatch.setattr(client, "execute", stop_on_load)
        criteria = {"max_completion_ms": 1} if outcome == "fail" else None
        configured = load_config(checks=["serving", "load"], criteria=criteria)
        report = await runner.run_suite(configured, stop_event=stop)
        serving = check(report, "serving")
        result = check(report, "load")

        load_scenario = "load_primary_combinations_short_short_constant_r40"
        planned_scenarios = ["initial", "warm", "warm", *([load_scenario] * load_count)]
        assert client.scenarios == [("service", name) for name in planned_scenarios]
        assert [record.scenario for record in report.requests] == planned_scenarios
        assert [record.check_ids for record in report.requests] == [["serving"]] * 3 + [["load"]] * load_count
        assert serving.evidence_ids == [record.id for record in report.requests[:3]]
        assert result.evidence_ids == [record.id for record in report.requests[3:]]
        assert serving.status == "pass" and serving.reasons == []
        assert result.status == status
        if outcome == "stop":
            assert report.requests[-1].status == "cancelled"
            assert_reasons(result, "run_stopped_by_user", sentence="Stopped by you after 4 of 7 planned requests.",
                           sent=4, planned=7)
        elif outcome == "fail":
            assert_reasons(result, "timing_limit_exceeded", sentence="response timing limit exceeded.")
        else:
            assert result.reasons == []

        path = write_report(report, tmp_path)
        saved = load_report(path)
        assert [record.id for record in saved.requests] == [record.id for record in report.requests]
        raw_checks = {row["id"]: row for row in json.loads(path.read_bytes())["checks"]}
        for before in (serving, result):
            after = check(saved, before.id)
            assert (after.status, after.reasons, after.evidence_ids) == (before.status, before.reasons, before.evidence_ids)
            if before.status == "pass":
                assert "reasons" not in raw_checks[before.id]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("stop_peer", [False, True], ids=["healthy-peer", "user-stops-peer"])
def test_load_keeps_a_targets_watchdog_stop_separate_from_its_peer(monkeypatch, client, tmp_path, stop_peer):
    from giraffe.cli_parser import load_report
    from giraffe.reporting import write_report

    async def scenario():
        stop = asyncio.Event()

        class WatchdogClient(client):
            async def execute(self, spec, **kwargs):
                if self.target.name == "local":
                    # Two separate connection failures cross both watchdog limits.
                    await asyncio.sleep(.084)
                    return RequestRecord(id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
                        scenario=spec.scenario, check_ids=spec.check_ids, started_at="now", status="failed",
                        valid=False, error="connect error", error_code=rc.REQUEST_FAILED, exception_class="ConnectError")
                record = await super().execute(spec, **kwargs)
                if stop_peer:
                    stop.set()
                return record

        monkeypatch.setattr(runner, "LLMClient", WatchdogClient)
        configured = load_config(
            targets=[Target(name=name, model="model", url="http://localhost:1234") for name in ("local", "peer")],
            rate=10, duration=1, criteria={"max_error_percent": 100},
            unresponsive_for_seconds=.1, unresponsive_after_failures=2, stop_after_errors=50, overlap_models=False,
        )
        configured.load_test.workloads.combinations.selected = ["short_short", "long_short", "medium_short"]
        report = await runner.run_suite(configured, stop_event=stop)
        local, peer = (check(report, "load", name) for name in ("local", "peer"))
        assert local.status == "inconclusive"
        target_aborts = report.observations["target_abort_reasons"]
        assert list(target_aborts) == ["local"]
        assert "after 2 consecutive failed requests" in target_aborts["local"]
        assert [record.status for record in report.requests if record.target == "local"] == ["failed"] * 2
        assert [record.status for record in report.requests if record.target == "peer"] == ["completed"] * (1 if stop_peer else 30)

        endpoint_stop = local.reasons[-1]
        assert endpoint_stop.code == "endpoint_unresponsive"
        assert endpoint_stop.params["consecutive_failures"] == 2 and endpoint_stop.params["silence_seconds"] >= .1
        if stop_peer:
            assert_reasons(local, "run_stopped_by_user", sentence="Stopped by you after 3 of 60 planned requests.",
                           sent=3, planned=60)
            assert local.reasons[1:] == [rc.reason("run_stopped_by_user"), endpoint_stop]
            assert peer.status == "inconclusive"
            assert_reasons(peer, "run_stopped_by_user", sentence="unfinished: stopped by you.")
            assert peer.reasons == [rc.reason("run_stopped_by_user")]
        else:
            assert_reasons(local, "endpoint_unavailable", sentence="no checks could run", error_classes=["ConnectError"])
            assert local.reasons[1:] == [endpoint_stop]
            assert peer.status == "pass" and peer.reasons == []

        saved = load_report(write_report(report, tmp_path))
        for result in (local, peer):
            assert check(saved, "load", result.target).reasons == result.reasons

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("name", ["local", "budget-gpu", "deadline", "duration-test"])
@pytest.mark.parametrize("stop", ["endpoint", "request_budget", "duration"])
def test_load_stop_cause_does_not_depend_on_the_target_name(monkeypatch, client, name, stop):
    class StoppingClient(client):
        sent = 0

        async def execute(self, spec, **kwargs):
            type(self).sent += 1
            if stop != "endpoint" or self.sent == 1:
                return await super().execute(spec, **kwargs)
            # Two quick failures, then a request still open when the watchdog aborts the endpoint.
            # Without one in flight, the event order decides whether the abort text is recorded.
            await asyncio.sleep(.01 if self.sent <= 3 else 60)
            return RequestRecord(id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
                scenario=spec.scenario, check_ids=spec.check_ids, started_at="now", status="failed",
                valid=False, error="connect error", error_code=rc.REQUEST_FAILED, exception_class="ConnectError")

    monkeypatch.setattr(runner, "LLMClient", StoppingClient)
    limits = {"endpoint": {"max_requests": 100, "max_duration_seconds": 5}, "request_budget": {"max_requests": 3},
              "duration": {"max_requests": None, "max_duration_seconds": .5}}[stop]
    configured = load_config(
        targets=[Target(name=name, model="model", url="http://localhost:1234")], duration=1,
        criteria={"max_error_percent": 100}, unresponsive_for_seconds=.1, unresponsive_after_failures=2,
        stop_after_errors=50, **limits)
    # Maintained concurrency records the endpoint's abort text, which names the target.
    configured.load_test.patterns.constant.enabled = False
    configured.load_test.patterns.concurrent.enabled = True
    configured.load_test.patterns.concurrent.levels = [1]
    report = run_virtual(monkeypatch, runner.run_suite(configured))
    result = check(report, "load", name)
    point = load_point(report, name)
    assert result.status == "inconclusive" and len(result.reasons) == 1
    if stop == "endpoint":
        assert name in point["window_reason"]
        assert point["reason_code"] == "run_stopped"
        assert_reasons(result, "endpoint_unresponsive", sentence="run stopped before sufficient evidence was collected")
    elif stop == "request_budget":
        assert point["reason_code"] == "budget_limited"
        assert_reasons(result, "budget_limited", sentence="request budget reached")
    else:
        assert point["reason_code"] == "time_limited"
        assert_reasons(result, "time_limited", sentence="run deadline reached")


def test_load_minimum_valid_gate_preserves_duration_window(monkeypatch, client):
    async def scenario():
        report = await runner.run_suite(load_config(criteria={"min_valid_responses": 5}))
        group = load_group(report)
        assert group["valid"] == 4
        assert group["status"] == "inconclusive"
        assert check(report, "load").metrics["highest_accepted"] == []
        assert not load_point(report)["cut_short"]

    run_virtual(monkeypatch, scenario())


def test_versioned_recovery_prompt_has_stable_builtin_fingerprint(monkeypatch, client):
    async def scenario():
        report = await runner.run_suite(config())
        assert report.manifest["fixture_pack"]["builtin_sha256"] == (
            "42fd0ea0c99a673a5e6b38e09045c08ccd281268214eabdb328c9a5ecce30989")

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("selected", [False, True])
def test_resolved_default_tool_fixture_changes_only_selected_identity(monkeypatch, selected):
    async def scenario():
        from giraffe import tool_checks
        from giraffe.reporting import _settings_reasons

        settings = config(checks=["tools"] if selected else ["serving"], stream=False)
        baseline = await runner.run_suite(settings)
        original = tool_checks.default_tool_fixture

        def changed_fixture():
            fixture = original()
            fixture.messages[0].content += " Explain why you select this tool."
            return fixture

        monkeypatch.setattr(tool_checks, "default_tool_fixture", changed_fixture)
        current = await runner.run_suite(settings)
        assert (current.manifest["fixture_pack"] != baseline.manifest["fixture_pack"]) is selected
        assert ("Fixture pack identity differs." in _settings_reasons(current, baseline)) is selected

    run_virtual(monkeypatch, scenario())


def test_resolved_tool_modes_are_part_of_workload_identity(monkeypatch):
    async def scenario():
        from giraffe import tool_checks, workloads

        settings = config(checks=["tools"])
        baseline = await runner.run_suite(settings)
        monkeypatch.setattr(tool_checks, "resolved_tool_modes", lambda config: ["complete"])
        monkeypatch.setattr(workloads, "resolved_tool_modes", tool_checks.resolved_tool_modes)
        current = await runner.run_suite(settings)
        assert (baseline.manifest["fixture_pack"]["workload_fixture_sha256"]
                != current.manifest["fixture_pack"]["workload_fixture_sha256"])

    run_virtual(monkeypatch, scenario())


def check(report, id, target="service"):
    if id == "fairness":
        from giraffe.models import CheckResult
        merged = next(c for c in report.checks if c.id == "concurrency" and c.target == target)
        return CheckResult.model_validate(merged.metrics["scenarios"]["streaming_fairness"])
    return next(c for c in report.checks if c.id == id and c.target == target)


@pytest.mark.parametrize("selected,allowed", [
    ("correctness", {"correctness_c2"}), ("generation", {"initial", "generation"}),
    ("json", {"json_c2"}),
    ("gpu", set()),
])
def test_selected_check_runs_only_its_workload(monkeypatch, selected, allowed):
    async def scenario():
        report = await runner.run_suite(config(checks=[selected]))
        assert {record.scenario for record in report.requests} <= allowed
        assert all(set(record.check_ids) <= {selected} for record in report.requests)
        assert all(result.status == "skipped" for result in report.checks if result.id != selected)
        if selected != "gpu":
            assert report.requests
        if selected == "json":
            assert check(report, "json").required and check(report, "json").status == "pass"

    run_virtual(monkeypatch, scenario())


def test_disabled_custom_correctness_fixture_is_not_loaded(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["generation"], custom_fixtures="/does-not-exist.json"))
        assert len(report.requests) == 3
        assert report.manifest["fixture_pack"]["custom_sha256"] is None

    run_virtual(monkeypatch, scenario())


def test_baseline_only_compares_selected_check_groups(monkeypatch):
    async def scenario():
        from giraffe.reporting import compare_baseline

        report = await runner.run_suite(config(checks=["correctness"]))
        compared = compare_baseline(report, report.model_copy(deep=True))
        rows = compared.baseline["targets"][0]["comparisons"]
        assert rows and {row["check"] for row in rows} == {"correctness"}

    run_virtual(monkeypatch, scenario())


def test_disabled_access_timeout_does_not_change_first_output_prerequisite(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["first_output"], test_options={
            "access": {"request_timeout_seconds": .001},
        }))
        assert all(record.status == "completed" for record in report.requests)

    run_virtual(monkeypatch, scenario())


def test_per_check_options_change_workload_and_verdict_without_changing_global_config(monkeypatch):
    async def scenario():
        configured = config(checks=["generation", "correctness", "first_output"],
                            limits=Limits(first_output_ms=1, min_samples=2),
                            test_options={"generation": {"samples": 3, "max_output_tokens": 7},
                                          "correctness": {"samples": 4, "concurrency": 1},
                                          "first_output": {"limits": {"first_output_ms": 10}}})
        report = await runner.run_suite(configured)
        generation = [r for r in report.requests if r.scenario == "generation"]
        assert len(generation) == 3 and {r.requested_max_tokens for r in generation} == {7}
        assert len([r for r in report.requests if r.scenario == "correctness_c1"]) == 4
        assert check(report, "first_output").status == "pass"
        assert configured.max_output_tokens == 128 and configured.limits.first_output_ms == 1
        assert report.manifest["effective_checks"]["generation"]["samples"] == 3

    run_virtual(monkeypatch, scenario())


def test_access_timeout_override_is_used(monkeypatch, client):
    async def scenario():
        client.delay = .05
        report = await runner.run_suite(config(checks=["access"],
                                              test_options={"access": {"request_timeout_seconds": .001}}))
        assert report.requests[0].status == "timeout"
        assert not report.requests[0].valid and report.requests[0].elapsed_ms < 20

    run_virtual(monkeypatch, scenario())


def test_load_local_drops_consume_budget_and_admitted_requests_drain(monkeypatch, client):
    async def scenario():
        client.delay = .12
        report = await runner.run_suite(load_config(rate=100, max_requests=3, concurrency=1,
                                                   request_source="request_pack", request_pack={"version": 1, "cases": [
            {"fixture_id": "one", "messages": [{"role": "user", "content": "A"}], "scorer": "exact", "expected": "A"}]}))
        group = load_group(report)
        assert report.observations["request_counts"]["budget_counted"] == 3
        assert group["scheduled"] == 10 and group["dispatched"] == group["valid"] == 1
        assert group["local_drops"] == 2 and group["not_offered"] == 7
        assert group["status"] == "inconclusive"
        assert report.requests[0].status == "completed" and client.active == 0

    run_virtual(monkeypatch, scenario())


def test_context_override_controls_declared_limit_and_fixture_sizes(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["context"], context_limit=256, max_output_tokens=24,
                                              test_options={"context": {"context_limit": 1024}}))
        result = check(report, "context")
        assert result.metrics["declared_context_limit"] == 1024
        assert result.metrics["observed_max_input_tokens"] >= 1024 * .8
        assert not any(r.scenario in {"initial", "warm"} for r in report.requests)

    run_virtual(monkeypatch, scenario())


def test_recovery_honors_correctness_allowance_without_hiding_protocol_failure(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        original = client.execute

        wrong_probe_ids = set()

        async def one_wrong_probe(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            if spec.scenario == "recovery" and not wrong_probe_ids:
                record.output = "wrong answer"
                wrong_probe_ids.add(record.id)
            return record

        monkeypatch.setattr(client, "execute", one_wrong_probe)
        configured = config(checks=["recovery"], sustained_seconds=.1, test_options={
            "recovery": {"limits": {"min_correctness": .5, "latency_ms": 1000}},
        })
        report = await runner.run_suite(configured)
        assert any(record.scenario == "sustained" for record in report.requests)
        result = check(report, "recovery")
        assert .5 <= result.metrics["accuracy"] < 1
        assert result.status == "pass"

        wrong_probe_ids.clear()

        async def broken_probe(self, spec, **kwargs):
            record = await one_wrong_probe(self, spec, **kwargs)
            if record.id in wrong_probe_ids:
                record.valid = False
                record.status = "failed"
            return record

        monkeypatch.setattr(client, "execute", broken_probe)
        report = await runner.run_suite(configured)
        assert any(record.scenario == "sustained" for record in report.requests)
        result = check(report, "recovery")
        assert result.status == "fail" and result.metrics["error_rate"] > 0
        assert "Answer checks failed" not in result.summary

    run_virtual(monkeypatch, scenario())


def test_recovery_missing_answer_scores_cannot_pass(monkeypatch):
    async def scenario():
        original = runner.score_response

        def unscored_probe(spec, record):
            record = original(spec, record)
            if spec.scenario == "recovery":
                record.score = None
            return record

        monkeypatch.setattr(runner, "score_response", unscored_probe)
        report = await runner.run_suite(config(checks=["recovery"]))
        assert check(report, "recovery").status == "inconclusive"

    run_virtual(monkeypatch, scenario())


def test_shared_request_concurrency_budget_and_replica_separation(monkeypatch, client):
    async def scenario():
        targets = [Target(name="service", model="a", url="http://localhost:1234"),
                   Target(name="replica", model="b", url="http://localhost:1235",
                          route="replica", parent="service")]
        events = []
        report = await runner.run_suite(config(targets=targets, max_requests=5,
                                               overlap_models=True, samples=20), progress=events.append)
        assert len(report.requests) == 5
        assert client.peak <= 2 and client.active == 0
        assert sorted(client.closed) == ["replica", "service"]
        assert {r.target for r in report.requests} == {"service", "replica"}
        assert report.overall == "inconclusive" and "request budget" in report.abort_reason
        assert all(check(report, "serving", name).status == "inconclusive" for name in ("service", "replica"))
        assert max(e["request_counts"]["budget_counted"] for e in events) == 5
        assert events[-1]["request_counts"]["sent"] == 5
        assert events[-1]["request_counts"]["budget_counted_unsent"] == 0
        assert len(report.checks) == 22
        assert all(row["other_replicas"] == "unverified" for row in report.observations["replica_coverage"])

    run_virtual(monkeypatch, scenario())


def test_global_duration_closes_active_client_and_preserves_attempt(client, monkeypatch):
    client.delay = 1
    report = run_virtual(monkeypatch, runner.run_suite(config(max_duration_seconds=.035)))
    # Exact on virtual time: the cap, not the 1 s request, ends inference.
    assert report.observations["inference_duration_seconds"] == pytest.approx(.035)
    assert "duration" in report.abort_reason
    assert len(report.requests) == 1
    assert report.requests[0].status in {"timeout", "cancelled"}
    assert client.active == 0 and client.closed == ["service"]


def test_user_stop_stops_submissions_and_saves_partial(monkeypatch, client):
    async def scenario():
        client.delay = .5
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_suite(config(), stop_event=stop))
        for _ in range(100):
            if client.active:
                break
            await asyncio.sleep(.002)
        assert client.active
        stop.set()
        report = await task
        assert report.abort_reason == "cancelled by user"
        assert len(report.requests) == 1 and report.requests[0].status == "cancelled"
        assert client.active == 0 and client.closed == ["service"]
        summary = check(report, "serving").summary
        assert summary.startswith("Stopped by you after 1 of ")
        assert summary.endswith(" planned requests.")
        assert "--max-requests" not in summary and "--max-duration" not in summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("reason", ["maximum run duration reached", "error threshold reached",
                                   "memory limit reached: RAM grew by 2 MiB",
                                   "Endpoint service unresponsive: no output"])
@pytest.mark.parametrize("user_stop", [False, True])
def test_outer_cancellation_preserves_recorded_stop_reason(monkeypatch, reason, user_stop):
    async def scenario():
        started = asyncio.Event()
        stop = asyncio.Event()

        async def waiting(run, *args, **kwargs):
            kind = states.STOP_REASON_KIND.get(reason)
            if kind is None:
                kind = states.STOP_KIND_MEMORY if reason.startswith("memory") else states.STOP_KIND_ENDPOINTS_UNRESPONSIVE
            run._latch_stop(kind, reason)
            if kind == states.STOP_KIND_MEMORY:
                run.memory_interrupted_checks.update(run.pending_checks)
            if user_stop:
                stop.set()
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(runner, "_target", waiting)
        task = asyncio.create_task(runner.run_suite(config(checks=["serving"]), stop_event=stop))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await asyncio.wait_for(task, 2)
        assert cancelled.value.giraffe_report.abort_reason == reason

    run_virtual(monkeypatch, scenario())


def test_missing_optional_telemetry_does_not_block_api(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["serving", "gpu"], metrics=True, gpu_min_observation_seconds=0))
        assert check(report, "serving").status == "pass"
        assert check(report, "gpu").status == "inconclusive"
        assert report.overall == "pass"
        assert check(report, "gpu").metrics["unavailable_families"]
        summary = check(report, "gpu").summary
        assert "GPU metrics exporter" in summary
        assert "complete scored answers" not in summary

    run_virtual(monkeypatch, scenario())


def test_normal_run_never_invokes_configured_restart(monkeypatch, tmp_path):
    async def scenario():
        marker = tmp_path / "unexpected"
        target = Target(name="service", model="local", url="http://localhost:1234",
                        restart_command=["touch", str(marker)])
        report = await runner.run_suite(config(targets=[target]))
        assert not marker.exists()
        assert report.observations["targets"]["service"]["restart"] is None

    run_virtual(monkeypatch, scenario())


def test_explicit_restart_missing_hook_blocks_only_named_target(monkeypatch):
    async def scenario():
        targets = [Target(name=name, model="local", url="http://localhost:1234")
                   for name in ("service", "other")]
        report = await runner.run_suite(config(targets=targets, restart_target="service"))
        assert check(report, "serving").status == "blocked"
        assert check(report, "serving", "other").status == "pass"
        assert {r.target for r in report.requests} == {"other"}

    run_virtual(monkeypatch, scenario())


async def test_explicit_restart_executes_only_named_argv_hook(tmp_path):
    import sys
    marker, other_marker = tmp_path / "chosen", tmp_path / "other"
    targets = [Target(name="service", model="local", url="http://localhost:1234",
                      restart_command=[sys.executable, "-c", f"open({str(marker)!r}, 'w').write('yes')"]),
               Target(name="other", model="local", url="http://localhost:1235",
                      restart_command=["touch", str(other_marker)])]
    report = await runner.run_suite(config(targets=targets, restart_target="service"))
    assert marker.read_text() == "yes" and not other_marker.exists()
    observation = report.observations["targets"]["service"]["restart"]
    assert observation["status"] == "ready" and observation["readiness_ms"] > 0


def test_wrong_answer_does_not_contaminate_other_model(monkeypatch, client):
    async def scenario():
        client.bad_target = "bad"
        targets = [Target(name=name, model=name, url="http://localhost:1234") for name in ("good", "bad")]
        report = await runner.run_suite(config(targets=targets, checks=["correctness"], overlap_models=True))
        assert check(report, "correctness", "good").status == "pass"
        assert check(report, "correctness", "bad").status == "fail"
        assert report.overall == "fail"

    run_virtual(monkeypatch, scenario())


def test_observational_timing_and_separate_initial_samples(monkeypatch, client):
    async def scenario():
        client.initial_slow = True
        report = await runner.run_suite(config(checks=["first_output"],
                                              limits=Limits(first_output_ms=10, min_samples=2)))
        result = check(report, "first_output")
        assert result.status == "pass"
        assert result.metrics["initial"]["first_output_p95_ms"] == 500
        assert result.metrics["first_output_p95_ms"] == 2
        unbounded = await runner.run_suite(config(checks=["first_output"], limits=Limits(first_output_ms=None, min_samples=2)))
        assert check(unbounded, "first_output").status == "inconclusive"

    run_virtual(monkeypatch, scenario())


def test_deliberate_deadline_and_cancellation_not_serving_failures(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["serving", "cancellation"], stop_after_errors=1))
        assert report.abort_reason is None
        assert check(report, "serving").status == "pass"
        deadline = next(r for r in report.requests if r.scenario == "client_deadline")
        assert deadline.status == "timeout"
        result = check(report, "cancellation")
        # Every part passed except server stop, which this undeclared engine cannot show (issue #222).
        assert result.status == "inconclusive"
        assert result.metrics["mechanism_cause"] == "server_runtime_undeclared"
        assert {key: section["status"] for key, section in result.metrics["cancellation_results"].items()} == {
            "client_cancelled": "pass", "output_limits": "pass", "followup": "pass",
            "server_stopped": "inconclusive", "answer": "pass"}
        assert deadline.id in result.evidence_ids

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("checks", [["context"], ["load", "context"]])
def test_context_sizing_is_local_and_records_reproduction(monkeypatch, checks):
    async def scenario():
        report = await runner.run_suite(config(checks=checks, max_output_tokens=24))
        result = check(report, "context")
        assert result.status == "pass"
        assert result.metrics["near_limit_coverage"]
        assert result.metrics["observed_max_input_tokens"] >= 512*.8
        calibration = result.metrics["calibration"]
        assert calibration["method"] == "local_tokenizer"
        assert len(calibration["preparations"]) == 6
        assert len({r.fixture_id for r in report.requests if r.scenario == "context"}) == 6
        assert not any(r.scenario == "context_calibration" for r in report.requests)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("context_limit,output_budget", [
    (4096, 256), (4096, 512), (2048, 128), (2304, 128),
    (32768, 2048), (40960, 2048), (4096, 800), (4096, 819),
])
def test_context_reaches_full_window_coverage_when_output_reservation_fits(monkeypatch, context_limit, output_budget):
    async def scenario():
        report = await runner.run_suite(config(checks=["context"], context_limit=context_limit,
                                              max_output_tokens=output_budget))
        result = check(report, "context")
        assert result.status == "pass", result.summary
        assert result.metrics["near_limit_coverage"]
        long_requests = [record for record in report.requests if record.fixture_id.startswith("context.long.")]
        assert {record.fixture_id.split(".")[2] for record in long_requests} == {"beginning", "middle", "end"}
        assert all(record.input_tokens >= context_limit * .8 for record in long_requests)
        assert all(record.workload["calibrated_input_tokens"] + output_budget <= context_limit for record in report.requests)
        assert all(record.requested_max_tokens == output_budget for record in report.requests)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("context_limit,output_budget", [(4096, 2048), (4096, 820), (4096, 4000), (4096, 4024)])
def test_context_reports_when_output_reservation_prevents_near_limit_coverage(monkeypatch, context_limit, output_budget):
    async def scenario():
        report = await runner.run_suite(config(checks=["context"], context_limit=context_limit,
                                              max_output_tokens=output_budget))
        result = check(report, "context")
        assert result.status == "inconclusive"
        assert not result.metrics["near_limit_coverage"]
        assert result.metrics["reason_code"] == "context_output_reservation"
        assert str(output_budget) in result.summary
        assert "test_options.context.max_output_tokens" in result.summary
        if output_budget == 4024:
            assert result.metrics["reduced_position_coverage"]
            assert result.metrics["correct"] == result.metrics["scored"] > 0
        assert all(record.workload["calibrated_input_tokens"] + output_budget <= context_limit for record in report.requests)

    run_virtual(monkeypatch, scenario())


def test_output_reservation_does_not_hide_failed_context_answers(monkeypatch, client):
    async def scenario():
        client.bad_target = "service"
        report = await runner.run_suite(config(checks=["context"], context_limit=4096, max_output_tokens=2048))
        assert check(report, "context").status == "fail"
        assert check(report, "context").metrics["correct"] == 0

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("output_budget", [4096, 8192])
def test_context_output_budget_leaving_no_prompt_room_sends_no_requests(monkeypatch, output_budget):
    async def scenario():
        report = await runner.run_suite(config(checks=["context"], context_limit=4096, max_output_tokens=output_budget))
        result = check(report, "context")
        assert result.status == "inconclusive"
        assert "test_options.context.max_output_tokens" in result.summary
        assert str(output_budget) in result.summary
        assert not report.requests

    run_virtual(monkeypatch, scenario())


def test_context_reserves_configured_output_budget_and_reports_impossible_prompt(monkeypatch, client):
    async def scenario():
        from giraffe.planning import request_plan

        configured = config(checks=["context"], context_limit=4096, max_output_tokens=2048, samples=1)
        report = await runner.run_suite(configured)
        requests = [record for record in report.requests if record.scenario == "context"]
        assert len(requests) == 6
        planned = next(row for row in request_plan(configured)["rows"] if row["id"] == "context_first_batch")
        assert planned["requests_per_target"] == len(requests)
        assert all(record.requested_max_tokens == 2048 for record in requests)
        assert all(record.input_tokens + record.requested_max_tokens <= 4096 for record in requests)
        assert check(report, "context").status == "inconclusive"
        assert check(report, "context").metrics["reason_code"] == "context_output_reservation"

        impossible = await runner.run_suite(config(checks=["context"], context_limit=128, max_output_tokens=128))
        result = check(impossible, "context")
        assert result.status == "inconclusive"
        assert result.metrics["calibration"]["status"] == "unavailable"
        assert result.metrics["calibration"]["reason"]
        assert not impossible.requests

    run_virtual(monkeypatch, scenario())


def test_context_without_token_usage_never_claims_declared_limit(monkeypatch, client):
    async def scenario():
        client.input_usage = False
        report = await runner.run_suite(config(checks=["context"]))
        result = check(report, "context")
        assert result.status == "inconclusive" and not result.metrics["near_limit_coverage"]

    run_virtual(monkeypatch, scenario())


def test_builtin_context_without_usage_never_claims_model_token_lengths(monkeypatch, client):
    async def scenario():
        client.input_usage = False
        c = config(checks=["context"])
        c.targets[0].tokenizer = "builtin"
        report = await runner.run_suite(c)
        outcome = check(report, "context")
        assert outcome.status == "inconclusive"
        assert not outcome.metrics["near_limit_coverage"]
        context = [r for r in report.requests if r.scenario == "context"]
        assert len(context) == 6
        assert all(r.workload["calibrated_input_tokens"] > 0 for r in context)
        assert all(r.workload["token_count_scope"] == "builtin_reference" for r in context)
        assert all(r.workload["tokenizer"] == "builtin" for r in context)

    run_virtual(monkeypatch, scenario())


def test_context_uses_one_locally_sized_batch_even_when_server_usage_differs(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def with_template_overhead(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            # Token counts have a fixed chat-template cost, not just chars / token.
            result.input_tokens = int(spec.input_chars / 3.4) + 35
            return result

        monkeypatch.setattr(client, "execute", with_template_overhead)
        report = await runner.run_suite(config(checks=["load", "context"], context_limit=1024))
        result = check(report, "context")
        context = [r for r in report.requests if r.scenario == "context"]
        assert result.status == "pass"
        assert result.metrics["observed_max_input_tokens"] >= 1024 * .8
        assert len(context) == 6
        assert result.metrics["calibration"]["method"] == "local_tokenizer"
        assert not result.metrics["calibration"].get("adjustments")

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("max_requests", [10, 100])
def test_context_corrections_are_bounded_and_respect_request_budget(client, monkeypatch, max_requests):
    async def scenario():
        original = client.execute

        async def fixed_usage(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            result.input_tokens = 100
            return result

        monkeypatch.setattr(client, "execute", fixed_usage)
        report = await runner.run_suite(config(checks=["context"], context_limit=1024,
                                              max_requests=max_requests))
        result = check(report, "context")
        assert result.status == "inconclusive"
        assert len(report.requests) <= max_requests
        context = [r for r in report.requests if r.scenario == "context"]
        assert len(context) == 6
        assert len(result.metrics["calibration"].get("adjustments", [])) <= 2

    run_virtual(monkeypatch, scenario())


def test_context_correction_does_not_erase_an_earlier_wrong_answer(client, monkeypatch):
    async def scenario():
        original = client.execute
        calls = 0

        async def wrong_first_context(self, spec, **kwargs):
            nonlocal calls
            result = await original(self, spec, **kwargs)
            result.input_tokens = int(spec.input_chars / 3.4) + 35
            if spec.scenario == "context":
                calls += 1
                if calls == 1:
                    result.output = "wrong label"
            return result

        monkeypatch.setattr(client, "execute", wrong_first_context)
        report = await runner.run_suite(config(checks=["context"], context_limit=1024))
        result = check(report, "context")
        assert result.metrics["near_limit_coverage"]
        assert result.status == "fail"
        assert result.metrics["correct"] < result.metrics["scored"]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("check_id", ["cancellation", "recovery"])
def test_answer_failure_summary_identifies_fixture_and_warmup_failure(client, monkeypatch, check_id):
    async def scenario():
        original = client.execute
        failed_fixture = ("sustained.copy.v3" if check_id == "recovery" else
                          "fairness.copy.v1" if check_id == "fairness" else "short.copy.v2")

        async def refused_copy(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == failed_fixture:
                result.output = "I cannot copy that sentence."
            return result

        monkeypatch.setattr(client, "execute", refused_copy)
        report = await runner.run_suite(config(checks=[check_id], limits=Limits(
            latency_ms=100, min_samples=2,
        )))
        result = check(report, check_id)
        if check_id == "cancellation":
            # short.copy.v2 runs only after cancellation: nothing shows cancellation caused the miss, so it
            # stays on the answer row and in the detail instead of failing the check.
            answer = result.metrics["cancellation_results"]["answer"]
            assert result.status == "inconclusive" and "answer_verdict" not in result.metrics
            assert_reasons(result, "backend_unverified", backend_cause="runtime_unconfirmed",
                           sentence="server-side stop inconclusive")
            assert answer["copy_cause"] == "uncontrolled" and answer["status"] == "pass"
            assert failed_fixture in answer["summary"] and failed_fixture in result.detail
            return
        assert result.status == "fail"
        assert failed_fixture in result.summary
        failure = next(f for f in result.metrics["answer_failures"]
                       if f["fixture_id"] == failed_fixture)
        assert failure["failed"] > 0
        # sustained.copy.v3 is equally wrong in the baseline before any sustained traffic.
        assert result.metrics["answer_verdict"]["kind"] == "model"
        assert "the model answered" in result.summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("check_id", ["cancellation", "recovery"])
def test_misses_confined_to_the_baseline_never_blame_the_model_regardless_of_the_condition(client, monkeypatch, check_id):
    async def scenario():
        original = client.execute

        async def wrong_baseline(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario in {"cancellation_baseline", "recovery_baseline"}:
                result.output = "wrong"
            return result

        monkeypatch.setattr(client, "execute", wrong_baseline)
        report = await runner.run_suite(config(checks=[check_id]))
        result = check(report, check_id)
        if check_id == "cancellation":  # Misses only before cancellation never fail it.
            assert result.status == "inconclusive" and "answer_verdict" not in result.metrics
            assert result.metrics["cancellation_results"]["answer"]["copy_cause"] is None
            return
        assert result.status == "fail"
        assert result.metrics["answer_verdict"]["kind"] == "baseline"
        assert_reasons(result, "correctness_below_limit", sentence="only before any", answer_kind="baseline",
                       phase="baseline")
        assert "regardless" not in result.summary and "about as often" not in result.summary
        assert "only before any" in result.summary

    run_virtual(monkeypatch, scenario())


def test_answer_failure_details_do_not_hide_timing_failure(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        original = client.execute
        client.bad_sustained = True

        async def refused_copy(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "sustained.copy.v3":
                result.output = "I cannot copy that sentence."
            return result

        monkeypatch.setattr(client, "execute", refused_copy)
        report = await runner.run_suite(config(checks=["recovery"],
                                              limits=Limits(latency_ms=100, min_samples=2)))
        assert any(record.scenario == "sustained" for record in report.requests)
        result = check(report, "recovery")
        assert result.status == "fail"
        # Timing faults lead; the wrong answers are secondary and the model is not blamed.
        assert result.summary.startswith("Configured timing limits were exceeded; answers were also wrong:")
        assert "sustained.copy.v3" in result.summary
        assert result.metrics["answer_verdict"]["kind"] == "mechanism"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("fault,message", [
    ("request", "Cancellation failed: output-limit requests failed; answers were also wrong:"),
    ("cap", "Cancellation failed: the server exceeded the requested output cap; answers were also wrong:"),
])
def test_answer_failure_details_preserve_other_cancellation_failures(client, monkeypatch, fault, message):
    async def scenario():
        original = client.execute

        async def failed_limit_and_wrong_answer(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "short.copy.v2":
                result.output = "Wrong warm reply" if spec.scenario == "warm" else "Wrong follow-up reply"
            if spec.fixture_id == "limits.output_cap.v1":
                if fault == "request":
                    result.status, result.valid = "failed", False
                else:
                    result.output_tokens = spec.max_tokens + 1
            return result

        monkeypatch.setattr(client, "execute", failed_limit_and_wrong_answer)
        report = await runner.run_suite(config(checks=["serving", "cancellation"]))
        result = check(report, "cancellation")
        assert result.status == "fail"
        assert after_parts(result.summary).startswith(message)
        assert "short.copy.v2" in result.summary and "model" not in result.summary.lower()
        warm_copy = next(r for r in report.requests if r.scenario == "warm" and r.fixture_id == "short.copy.v2")
        assert warm_copy.score is False and warm_copy.id in result.evidence_ids
        assert "Wrong follow-up reply" in result.detail
        assert "Wrong warm reply" not in result.detail

    run_virtual(monkeypatch, scenario())


def test_wrong_answers_only_under_sustained_traffic_read_as_condition_dependent(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def wrong_under_load(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == "sustained":
                result.output = "wrong"
            return result

        monkeypatch.setattr(client, "execute", wrong_under_load)
        report = await runner.run_suite(config(checks=["recovery"]))
        result = check(report, "recovery")
        assert result.status == "fail"
        # The sustained-traffic fixtures never run without load: the cause is stated as unknown.
        assert result.metrics["answer_verdict"]["kind"] == "uncontrolled"
        assert "so the cause (model or sustained traffic) is unknown" in result.summary
        assert result.summary.startswith("Recovery worked; ")
        assert "during sustained traffic; it never ran without sustained traffic" in result.summary
        for blame in ("the model answered", "needs no change", "regardless of"):
            assert blame not in result.summary
        assert "Recovery itself worked" in result.detail and "Expected:" in result.detail
        # The detail layer is one fact per line: Expected and Received each on their own line.
        lines = result.detail.split("\n")
        assert any(line.startswith("Expected: ") for line in lines)
        assert any(line.startswith("Received: ") for line in lines)

    run_virtual(monkeypatch, scenario())


def test_recovery_verdict_and_detail_describe_answer_length_in_the_same_unit(client, monkeypatch):
    import re

    async def scenario():
        original = client.execute

        async def kept_going_under_load(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == "sustained" and isinstance(spec.expected, str):
                result.output = spec.expected + " green yellow orange"
            return result

        monkeypatch.setattr(client, "execute", kept_going_under_load)
        report = await runner.run_suite(config(checks=["recovery"]))
        result = check(report, "recovery")
        verdict = re.search(r"kept going past the expected answer \((\d+) words, expected (\d+)\)", result.summary)
        detail = re.search(r"Kept going past the expected answer: (\d+) words, expected (\d+) \(\d+ tokens?, "
                           r"finish reason \w+\)\.", result.detail)
        assert verdict and detail, (result.summary, result.detail)
        assert verdict.groups() == detail.groups()
        assert "characters" not in result.detail

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize(("engine", "expected", "absent"), [
    ("ollama", "set OLLAMA_NUM_PARALLEL=3 or higher where Ollama runs", "OLLAMA_NUM_PARALLEL=2"),
    (None, "raise the parallel request limit of the server (or of each replica behind a gateway) to at least 3",
     "Ollama"),
])
def test_missing_concurrent_answers_uses_the_engine_aware_parallel_remedy(engine, expected, absent):
    from giraffe.models import CheckResult

    settings = config(checks=["correctness"], concurrency=3)
    result = CheckResult(id="correctness", title="Correctness", target="service", status="inconclusive",
                         summary="Answers could not be checked under concurrent load.",
                         metrics={"reason_code": "missing_concurrent_answers", "configured_concurrency": 3})
    summary = runner._verdict_summary(result, settings, [], "", engine)
    assert expected in summary and absent not in summary
    assert "engine's equivalent" not in summary
    assert "--simultaneous-limit 1 --default-concurrency 1" in summary


def test_answers_right_before_cancellation_but_wrong_after_point_at_the_server(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def wrong_after_cancel(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == "cancellation_probe" and spec.fixture_id == "short.code.v2":
                result.output = "Wrong answer"
            return result

        monkeypatch.setattr(client, "execute", wrong_after_cancel)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        row = next(row for row in result.metrics["answer_failures"] if row["fixture_id"] == "short.code.v2")
        assert row["control_scored"] and not row["control_failed"]
        assert result.metrics["answer_verdict"]["kind"] == "condition"
        assert_reasons(result, "correctness_below_limit", answer_kind="condition", phase="after_cancellation",
                       sentence="Cancellation not fully verified (server stop inconclusive); answers went wrong only with cancellation")
        assert after_parts(result.summary).startswith(
            "Cancellation not fully verified (server stop inconclusive); answers went wrong only with cancellation: "
            "short.code.v2 wrong in")
        assert "checks passed" not in result.summary
        assert "but right before it" in result.summary
        assert "reuses state from cancelled requests" in result.summary
        assert "model" not in result.summary.lower()
        sections = result.metrics["cancellation_results"]
        assert sections["followup"]["status"] == "pass"
        assert sections["answer"]["status"] == "fail" and sections["answer"]["copy_cause"] == "condition"

    run_virtual(monkeypatch, scenario())


def test_budget_stop_preserves_a_wrong_followup_answer(client, monkeypatch):
    original = client.execute

    async def wrong_after_cancel(self, spec, **kwargs):
        result = await original(self, spec, **kwargs)
        if spec.scenario == "cancellation_probe":
            result.output = "Wrong answer"
        return result

    monkeypatch.setattr(client, "execute", wrong_after_cancel)
    report = run_virtual(monkeypatch, runner.run_suite(config(checks=["cancellation"], max_requests=6)))
    result = check(report, "cancellation")
    sections = result.metrics["cancellation_results"]
    assert len(report.requests) == 6
    assert result.status == "fail"
    assert sections["followup"]["status"] == "inconclusive"
    assert sections["answer"]["status"] == "fail"
    assert result.metrics.get("reason_code") != "unfinished"
    assert_reasons(result, "correctness_below_limit", answer_kind="mechanism", phase="after_cancellation",
                   sentence="answers were also wrong")


def test_recovery_baseline_failure_gets_its_own_next_step(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def failed_baseline(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == "recovery_baseline":
                result.status, result.valid = "failed", False
            return result

        monkeypatch.setattr(client, "execute", failed_baseline)
        report = await runner.run_suite(config(checks=["recovery"]))
        result = check(report, "recovery")
        assert result.status == "fail" and result.metrics["mechanism_cause"] == "baseline_errors"
        assert result.summary.startswith("Recovery after load failed: light-load baseline requests failed")
        assert "inspect the light-load baseline requests that failed before any sustained traffic" in result.summary
        assert "cancel" not in result.summary.lower()

    run_virtual(monkeypatch, scenario())


def test_recovery_request_errors_lead_over_wrong_answers(client, monkeypatch):
    async def scenario():
        original = client.execute
        calls = 0

        async def failing_and_wrong(self, spec, **kwargs):
            nonlocal calls
            result = await original(self, spec, **kwargs)
            if spec.scenario == "sustained":
                calls += 1
                if calls == 1:
                    result.status, result.valid = "failed", False
            if spec.fixture_id == "sustained.copy.v3":
                result.output = "Wrong answer"
            return result

        monkeypatch.setattr(client, "execute", failing_and_wrong)
        report = await runner.run_suite(config(checks=["recovery"]))
        result = check(report, "recovery")
        assert result.status == "fail"
        verdict = result.metrics["answer_verdict"]
        assert verdict["kind"] == "mechanism" and verdict["mechanism"]["cause"] == "sustained_errors"
        assert result.summary.startswith("Recovery after load failed: sustained traffic had more request errors "
                                         "than allowed; answers were also wrong: sustained.copy.v3")
        assert "inspect the requests that failed during sustained traffic" in result.summary
        assert "The model answered" not in result.summary

    run_virtual(monkeypatch, scenario())


def test_fixture_wrong_with_and_without_load_blames_the_model(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def always_wrong_copy(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "sustained.copy.v3":
                result.output = "I can't fulfill this request."
            return result

        monkeypatch.setattr(client, "execute", always_wrong_copy)
        report = await runner.run_suite(config(checks=["recovery"]))
        result = check(report, "recovery")
        row = next(row for row in result.metrics["answer_failures"] if row["fixture_id"] == "sustained.copy.v3")
        # Wrong at every baseline request before load and every recovery request after it.
        assert row["control_failed"] == row["control_scored"] > 0
        assert row["condition_failed"] == row["condition_scored"] > 0
        assert result.metrics["answer_verdict"]["kind"] == "model"
        assert result.summary.startswith("Recovery worked; the model refused sustained.copy.v3 in")
        assert "and also before any sustained traffic" in result.summary
        assert "To conclude, check the model's chat template and system prompt for sustained.copy.v3" in result.summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("wrong", ["short.code.v2", "short.copy.v2"])
def test_inconclusive_cancellation_leads_over_wrong_answers(client, monkeypatch, wrong):
    async def scenario():
        original = client.execute

        async def unproven_stop_and_wrong_probe(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "limits.stop_control.v1":
                result.output = "unrelated"
            if spec.scenario == "cancellation_probe" and spec.fixture_id == wrong:
                result.output = "Wrong answer"
            return result

        monkeypatch.setattr(client, "execute", unproven_stop_and_wrong_probe)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        if wrong == "short.copy.v2":  # Never ran without cancellation: the miss cannot fail the check.
            assert result.status == "inconclusive" and "answer_verdict" not in result.metrics
            assert result.metrics["cancellation_results"]["answer"]["copy_cause"] == "uncontrolled"
            return
        # short.code.v2 was right in the baseline before cancellation, so cancellation caused the miss.
        assert result.status == "fail"
        verdict = result.metrics["answer_verdict"]
        assert verdict["kind"] == "mechanism" and verdict["mechanism"]["status"] == "inconclusive"
        assert after_parts(result.summary).startswith("Cancellation inconclusive: server stop enforcement")
        assert "answers were also wrong: short.code.v2" in result.summary
        assert "honours the stop parameter" in result.summary
        assert "worked" not in result.summary + result.detail

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("scenario_name", ["cancellation_baseline", "cancellation_probe"])
def test_unscored_cancellation_answer_cannot_pass(client, monkeypatch, scenario_name):
    stop_verified(monkeypatch)
    original = client.execute

    async def truncate(self, spec, **kwargs):
        record = await original(self, spec, **kwargs)
        if spec.scenario == scenario_name:
            record.output = "Incomplete answer"
            record.finish_reason = "length"
        return record

    monkeypatch.setattr(client, "execute", truncate)
    settings = config(checks=["cancellation"], samples=3, test_options={"cancellation": {"samples": 1}})
    report = run_virtual(monkeypatch, runner.run_suite(settings))
    record, = [r for r in report.requests if r.scenario == scenario_name]
    assert record.valid and record.score is None
    assert record.score_message == "truncated before a complete answer"

    result = check(report, "cancellation")
    sections = result.metrics["cancellation_results"]
    assert sections["followup"]["status"] == "pass"
    assert sections["server_stopped"]["status"] == "pass"
    assert sections["answer"]["status"] == result.status == "inconclusive"
    assert (sections["answer"]["attempted"], sections["answer"]["scored"]) == (2, 1)
    assert record.id in result.evidence_ids
    assert (record.id in sections["answer"]["evidence_ids"]) == (scenario_name == "cancellation_probe")
    scored, attempted = (0, 1) if scenario_name == "cancellation_probe" else (1, 2)
    assert_reasons(result, "missing_judgments", scored=scored, attempted=attempted,
                   sentence="Some completed answer fixtures could not be scored.")
    assert result.metrics["mechanism_cause"] == "unscored_answers"


def test_failed_server_stop_leads_over_wrong_answers(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def wrong_copy(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "short.copy.v2":
                result.output = "Wrong answer"
            return result

        async def failed_backend(run, target, client, fixtures):
            run.observations[target.name]["backend_cancellation"] = {
                "status": "fail", "summary": "A cancelled request kept generating.", "attempted": 1,
                "planned": 1, "probes": [{"status": "fail", "followup_id": "f", "followup_valid": True, "server_stop": {
                    "status": "fail", "reason": "kept_running", "summary": "Kept running."}}]}

        import giraffe.backend_cancellation
        monkeypatch.setattr(giraffe.backend_cancellation, "exercise", failed_backend)
        monkeypatch.setattr(client, "execute", wrong_copy)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        assert result.status == "fail"
        assert result.metrics["cancellation_results"]["server_stopped"]["status"] == "fail"
        assert result.metrics["cancellation_results"]["followup"]["status"] == "pass"
        assert result.metrics["answer_verdict"]["kind"] == "mechanism"
        assert result.metrics["answer_verdict"]["mechanism"]["cause"] == "server_failed"
        assert_reasons(result, "server_stop_failed", sentence="the server kept generating a cancelled request")
        assert result.reasons[1:] == [rc.reason("correctness_below_limit", answer_kind="mechanism", phase="after_cancellation")]
        assert after_parts(result.summary).startswith(
            "Cancellation failed: the server kept generating a cancelled request; answers were also wrong:")
        assert "aborts cancelled requests" in result.summary
        assert "model" not in result.summary.lower()

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize(("warm_correct", "status", "copy_cause"), [
    (False, "pass", "model"), (True, "fail", "condition"),
])
def test_cancellation_followup_links_the_scored_warm_control(
    client, monkeypatch, tmp_path, warm_correct, status, copy_cause,
):
    """Issue #221: the same wrong follow-up has a different verdict when the matching warm reply was right."""
    from giraffe.cli_parser import load_report
    from giraffe.reporting import write_report
    stop_verified(monkeypatch)

    async def scenario():
        original = client.execute
        paraphrase = "The fox jumped over a lazy dog."

        async def paraphrased_copy(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "short.copy.v2" and (spec.scenario != "warm" or not warm_correct):
                result.output = paraphrase
                result.output_chars = len(paraphrase)
            return result

        monkeypatch.setattr(client, "execute", paraphrased_copy)
        report = await runner.run_suite(config(checks=["serving", "cancellation"], retention="none"))
        assert [scenario for _, scenario in client.scenarios] == [
            "initial", "warm", "warm", "stop_control", "limits", "limits",
            "cancellation_baseline", "client_cancel", "cancellation_probe", "cancellation_probe", "client_deadline",
        ]
        copies = [r for r in report.requests if r.fixture_id == "short.copy.v2"]
        assert [r.scenario for r in copies] == ["warm", "cancellation_probe"]
        warm, probe = copies
        assert warm.valid and warm.score is warm_correct
        assert probe.valid and probe.score is False and probe.output == paraphrase
        result = check(report, "cancellation")
        assert result.status == status
        outcomes = result.metrics["cancellation_results"]
        assert {key: row["status"] for key, row in outcomes.items()} == {
            "client_cancelled": "pass", "output_limits": "pass", "followup": "pass",
            "server_stopped": "pass", "answer": status}
        answer = outcomes["answer"]
        assert answer["grading_version"] == 2
        assert answer["label"] == "Reply received, copy score failed"
        assert answer["copy_cause"] == copy_cause
        assert answer["replies_received"] == answer["replies_attempted"] == 2
        assert (answer["copy_correct"], answer["copy_scored"]) == (1, 2)
        followup_ids = [r.id for r in report.requests if r.scenario == "cancellation_probe"]
        assert answer["evidence_ids"] == followup_ids
        cancellation_requests = [r for r in report.requests if "cancellation" in r.check_ids]
        assert set(result.evidence_ids) == {r.id for r in cancellation_requests} | {warm.id}
        assert result.metrics["attempted"] == len(cancellation_requests)
        assert result.metrics["scored"] == sum(r.score is not None for r in cancellation_requests)
        assert result.metrics["correct"] == sum(r.score is True for r in cancellation_requests)
        if warm_correct:
            assert result.metrics["answer_verdict"]["kind"] == "condition"
            assert_reasons(result, "correctness_below_limit", sentence="but right before it",
                           answer_kind="condition", phase="after_cancellation")
        else:
            assert result.reasons == []
            assert "Follow-up answer: reply received, copy score failed." in after_parts(result.summary)
            assert "also before any cancellation" in answer["summary"]
            assert "short.copy.v2" in result.detail and "also before any cancellation" in result.detail

        path = write_report(report, tmp_path)
        saved = load_report(path)
        saved_result = check(saved, "cancellation")
        assert saved_result.status == result.status
        assert saved_result.reasons == result.reasons
        assert saved_result.evidence_ids == result.evidence_ids
        assert any(r.id == warm.id and r.score is warm_correct for r in saved.requests)
        assert saved_result.metrics["cancellation_results"] == outcomes
        assert {r.id for r in saved.requests if r.scenario == "cancellation_probe"} == set(followup_ids)
        assert all(not r.output for r in saved.requests)
        assert paraphrase not in path.read_text()

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("fixture_id", ["short.code.v2", "short.copy.v2"])
def test_warmup_sent_with_another_output_cap_is_no_control_for_the_followups(client, monkeypatch, fixture_id):
    """Only short.code has a same-cap baseline. Both fixtures ran in warm-up with a different cap."""
    stop_verified(monkeypatch)
    async def scenario():
        original = client.execute

        async def short_warmup_and_wrong_followup(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario in {"warm", "cancellation_probe"} and spec.fixture_id == fixture_id:
                result.output = "Wrong answer"
            return result

        monkeypatch.setattr(client, "execute", short_warmup_and_wrong_followup)
        report = await runner.run_suite(config(checks=["serving", "cancellation"], test_options={
            "serving": {"max_output_tokens": 1}, "cancellation": {"max_output_tokens": 128}}))
        caps = {r.scenario: r.requested_max_tokens for r in report.requests if r.fixture_id == fixture_id}
        assert caps["warm"] != caps["cancellation_probe"]
        result = check(report, "cancellation")
        assert all(r.id not in result.evidence_ids for r in report.requests if r.scenario == "warm")
        if fixture_id == "short.code.v2":
            assert caps["cancellation_probe"] == caps["cancellation_baseline"]
            row = next(row for row in result.metrics["answer_failures"] if row["fixture_id"] == fixture_id)
            assert row["control_scored"] and not row["control_failed"]
            assert result.status == "fail" and result.metrics["answer_verdict"]["kind"] == "condition"
        else:
            assert "cancellation_baseline" not in caps
            answer = result.metrics["cancellation_results"]["answer"]
            assert result.status == "pass" and answer["copy_cause"] == "uncontrolled"
            assert "short.copy.v2 wrong in 1 of 1, no comparable scored answer before cancellation" in answer["summary"]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("fault", ["timeout", "invalid"])
@pytest.mark.parametrize("warm_cap", [12, 128])
def test_failed_cancellation_probe_still_defines_the_warm_control_settings(client, monkeypatch, fault, warm_cap):
    async def scenario():
        original = client.execute

        async def broken_followup(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "short.code.v2":
                if spec.scenario == "cancellation_baseline":
                    result.output = "Wrong answer"
                elif spec.scenario == "cancellation_probe":
                    result.valid = False
                    if fault == "timeout":
                        result.status = "timeout"
            return result

        monkeypatch.setattr(client, "execute", broken_followup)
        report = await runner.run_suite(config(checks=["serving", "cancellation"], test_options={
            "serving": {"max_output_tokens": warm_cap}, "cancellation": {"max_output_tokens": 128}}))
        codes = {r.scenario: r for r in report.requests if r.fixture_id == "short.code.v2"}
        warm, baseline, probe = (codes[name] for name in ("warm", "cancellation_baseline", "cancellation_probe"))
        assert warm.score is True and warm.requested_max_tokens == warm_cap
        assert baseline.score is False and baseline.requested_max_tokens == 128
        assert probe.outcome == fault and probe.score is None and probe.requested_max_tokens == 128

        result = check(report, "cancellation")
        assert result.status == "fail" and result.metrics["mechanism_cause"] == "followup_failed"
        row = next(row for row in result.metrics["answer_failures"] if row["fixture_id"] == probe.fixture_id)
        assert row["control_failed"] == 1 and row["condition_scored"] == 0
        matched = warm_cap == 128
        assert row["control_scored"] == (2 if matched else 1)
        assert (warm.id in result.evidence_ids) == matched

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("fault", ["timeout", "invalid"])
def test_followup_request_failure_fails_cancellation(client, monkeypatch, fault):
    async def scenario():
        original = client.execute

        async def broken_followup(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == "cancellation_probe":
                result.valid = False
                if fault == "timeout":
                    result.status = "timeout"
            return result

        monkeypatch.setattr(client, "execute", broken_followup)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        sections = result.metrics["cancellation_results"]
        followup, answer = sections["followup"], sections["answer"]
        assert result.status == "fail" and result.metrics["mechanism_cause"] == "followup_failed"
        assert followup["status"] == "fail" and followup["reason"] == "followup_failed"
        assert_reasons(result, "followup_failed", sentence="follow-up requests failed after client cancellation")
        assert answer["label"] == "Follow-up request failed, no scored answer"
        assert (answer["replies_received"], answer["replies_attempted"]) == (0, 2)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("first,second,replies", [
    ("local", "local", (0, 0)), ("local", "ok", (1, 1)), ("ok", "local", (1, 1)),
    ("timeout", "local", (0, 1)), ("wrong", "local", (1, 1)),
])
def test_followup_preparation_failures_are_evidence_but_not_attempts(client, monkeypatch, first, second, replies):
    stop_verified(monkeypatch)

    async def scenario():
        original = client.execute
        outcomes = iter((first, second))

        async def prepare(self, spec, *, _before_send, _wait_to_send, _on_http_status, **kwargs):
            outcome = next(outcomes) if spec.scenario == "cancellation_probe" else "ok"
            if outcome == "local":
                raise ValueError("could not prepare request")
            _before_send()
            record = await original(self, spec, **kwargs)
            if outcome == "timeout":
                return record.model_copy(update={"status": "timeout", "valid": False, "output": ""})
            if outcome == "wrong":
                return record.model_copy(update={"output": "Wrong answer"})
            return record

        monkeypatch.setattr(client, "_supports_rate_limit_control", True, raising=False)
        monkeypatch.setattr(client, "execute", prepare)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        sections = result.metrics["cancellation_results"]
        followup, answer = sections["followup"], sections["answer"]
        probes = [r for r in report.requests if r.scenario == "cancellation_probe"]
        assert [r.not_dispatched for r in probes] == [first == "local", second == "local"]
        assert answer["evidence_ids"] == [r.id for r in probes]
        assert (answer["replies_received"], answer["replies_attempted"]) == replies
        assert answer["replies_attempted"] == sum(r.sent for r in probes)
        if first == "timeout":
            assert result.status == followup["status"] == "fail"
            assert_reasons(result, "followup_failed", sentence="follow-up requests failed after client cancellation")
        elif first == "wrong":
            assert result.status == answer["status"] == "fail"
            assert followup["status"] == "inconclusive" and answer["copy_cause"] == "condition"
            assert_reasons(result, "correctness_below_limit", phase="after_cancellation", sentence="answers were also wrong")
        else:
            assert result.status == followup["status"] == answer["status"] == "inconclusive"
            assert answer["label"] == ("Some follow-ups not completed, copy score passed"
                                       if "ok" in (first, second) else "No follow-up sent")
            assert_reasons(result, "not_dispatched", sentence="prepared locally")

    run_virtual(monkeypatch, scenario())


def test_reasoning_budget_followup_is_a_reply_without_a_scored_answer(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def reasoning_only_probe(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            if spec.scenario != "cancellation_probe":
                return record
            return record.model_copy(update={"output": "", "reasoning": "still thinking",
                "reasoning_tokens": spec.max_tokens, "completion_tokens": spec.max_tokens,
                "valid": False, "finish_reason": "length",
                "error": "reasoning exhausted the output budget before an answer", "error_code": "reasoning_budget_exhausted"})

        monkeypatch.setattr(client, "execute", reasoning_only_probe)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        sections = result.metrics["cancellation_results"]
        followup, answer = sections["followup"], sections["answer"]
        assert result.status == "inconclusive"
        assert followup["reason"] == "reasoning_budget" and followup["status"] == "inconclusive"
        assert answer["label"] == "Reply received, no scored answer" and answer["status"] == "inconclusive"
        assert answer["replies_received"] == answer["replies_attempted"] == 2 and answer["copy_scored"] == 0
        assert_reasons(result, "reasoning_budget_exhausted", fixture="followup",
                       sentence="Reasoning exhausted the follow-up output budget before an answer")
        assert answer["summary"] == "2 of 2 follow-ups ran out of output budget before an answer."

    run_virtual(monkeypatch, scenario())


def test_budget_exhausted_followup_never_hides_a_cancellation_caused_miss(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def wrong_code_and_reasoning_only_copy(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            if spec.scenario != "cancellation_probe":
                return record
            if spec.fixture_id == "short.code.v2":  # Right in the baseline before cancellation.
                record.output = "Wrong answer"
                return record
            return record.model_copy(update={"output": "", "reasoning": "still thinking",
                "reasoning_tokens": spec.max_tokens, "completion_tokens": spec.max_tokens,
                "valid": False, "finish_reason": "length",
                "error": "reasoning exhausted the output budget before an answer", "error_code": "reasoning_budget_exhausted"})

        monkeypatch.setattr(client, "execute", wrong_code_and_reasoning_only_copy)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        sections = result.metrics["cancellation_results"]
        followup, answer = sections["followup"], sections["answer"]
        assert any(r.scenario == "cancellation_probe" and r.outcome == "budget_exhausted" for r in report.requests)
        assert result.status == "fail"
        assert followup["status"] == "inconclusive" and followup["reason"] == "reasoning_budget"
        assert answer["label"] == "Reply received, copy score failed" and answer["status"] == "fail"
        assert answer["copy_cause"] == "condition"
        assert result.reasons[0].code == "correctness_below_limit"
        assert result.reasons[1] == rc.reason("reasoning_budget_exhausted", fixture="followup")

    run_virtual(monkeypatch, scenario())


def _reasoning_only(record):
    return record.model_copy(update={"output": "", "reasoning": "still thinking", "valid": False, "score": None,
        "finish_reason": "length", "status": "completed", "error_code": "reasoning_budget_exhausted",
        "error": "reasoning exhausted the output budget before an answer"})


# Each fault owns a probe, timing record, or backend stage. Pair them to check
# that inference health, stop verification and copy grading stay independent.
FOLLOWUP_FAULTS = (
    "client_error", "backend_error", "cancel_caused_miss", "client_unsent", "backend_unsent",
    "incomplete", "probe_budget", "backend_budget", "unscored", "delayed", "no_compare",
    "baseline_budget", "other_miss", "no_stream",
)
# Delay requires comparable timing. A causal miss requires a scored baseline.
IMPOSSIBLE = {frozenset(pair) for pair in [
    ("delayed", "no_compare"), ("delayed", "baseline_budget"), ("cancel_caused_miss", "baseline_budget"),
]}


def _apply_fact(state, fact):
    records, backend = state.records, state.observations["service"]["backend_cancellation"]
    probes = [r for r in records if r.scenario == "cancellation_probe"]
    sent = [r for r in records if r.scenario == "backend_cancel_followup"]
    baseline = next(r for r in records if r.scenario == "cancellation_baseline")
    replace = {}
    if fact == "client_error":
        replace[probes[3].id] = probes[3].model_copy(update={"status": "timeout", "valid": False, "score": None})
    elif fact == "incomplete":
        replace[probes[4].id] = probes[4].model_copy(update={"status": "cancelled", "valid": False, "score": None,
                                                             "finish_reason": None})
    elif fact == "probe_budget":
        replace[probes[5].id] = _reasoning_only(probes[5])
    elif fact == "unscored":
        replace[probes[6].id] = probes[6].model_copy(update={"score": None})
    elif fact == "delayed":
        replace[probes[0].id] = probes[0].model_copy(update={"first_output_ms": 5000})
    elif fact == "cancel_caused_miss":  # short.code.v2, right in the baseline before cancellation.
        replace[probes[2].id] = probes[2].model_copy(update={"output": "Wrong answer", "score": False})
    elif fact == "other_miss":  # short.copy.v2 never ran without cancellation.
        replace[probes[1].id] = probes[1].model_copy(update={"output": "Wrong answer", "score": False})
    elif fact == "client_unsent":  # The run budget stopped the last probe.
        replace[probes[9].id] = None
        state.unfinished["service"].add("cancellation")
    elif fact == "no_compare":
        replace[baseline.id] = baseline.model_copy(update={"first_output_ms": None})
    elif fact == "baseline_budget":
        replace[baseline.id] = _reasoning_only(baseline)
    elif fact == "backend_error":
        replace[sent[0].id] = sent[0].model_copy(update={"status": "failed", "valid": False})
        backend["probes"][0].update(failure="followup", followup_valid=False)
    elif fact == "backend_budget":
        replace[sent[1].id] = _reasoning_only(sent[1])
        backend["probes"][1].update(budget="followup", followup_valid=False)
    elif fact == "backend_unsent":
        replace[sent[2].id] = None
        backend["probes"][2].update(followup_id=None, followup_valid=False)
    elif fact == "no_stream":
        state.config = state.config.model_copy(update={"stream": False})
    state.records = [replace.get(r.id, r) for r in records if replace.get(r.id, r) is not None]


def _expected_followup(case):
    for faults, status, reason, phrase in [
        ({"client_error"}, "fail", "followup_failed", "failed after client cancellation"),
        ({"backend_error"}, "fail", "followup_failed", "probe's follow-up request failed"),
        ({"backend_unsent"}, "inconclusive", "followup_not_run", "probe's follow-up did not complete"),
        ({"backend_budget"}, "inconclusive", "reasoning_budget", "probe's follow-up request exhausted"),
        ({"probe_budget", "baseline_budget"}, "inconclusive", "reasoning_budget", "output budget before an answer"),
        ({"client_unsent", "incomplete"}, "inconclusive", "followup_not_run", "before all planned follow-ups"),
        ({"delayed"}, "inconclusive", "followup_delayed", "delayed after cancellation"),
        ({"no_compare"}, "inconclusive", "no_baseline_compare", "could not be compared"),
    ]:
        if case & faults:
            return status, reason, phrase
    return "pass", "completed", "completed without delay"


def test_followup_row_and_check_agree_for_every_fact_and_pair(client, monkeypatch):
    """Keep the three evidence sections independent under competing faults."""
    import copy
    import itertools

    async def scenario():
        async def three_backend_followups(run, target, client, fixtures):
            spec = fixtures["short"][0].model_copy(update={
                "fixture_id": "limits.backend_cancel.followup", "scenario": "backend_cancel_followup",
                "check_ids": ["cancellation"], "scorer": "none",
            })
            followups = [await run.request(target, client, spec) for _ in range(3)]
            evidence = stopped_evidence()
            evidence.update(attempted=3, completed=3, planned=3, probes=[
                evidence["probes"][0] | {"followup_id": r.id} for r in followups])
            run.observations[target.name]["backend_cancellation"] = evidence

        captured = []
        original_checks = runner._checks
        monkeypatch.setattr(runner, "_checks", lambda run, target: captured.append(run) or original_checks(run, target))
        monkeypatch.setattr("giraffe.backend_cancellation.exercise", three_backend_followups)
        await runner.run_suite(config(checks=["cancellation"], test_options={"cancellation": {"samples": 10}}))
        return captured[0]

    run = run_virtual(monkeypatch, scenario())
    target = run.config.targets[0]
    pristine = copy.deepcopy((run.records, run.observations, run.unfinished, run.config))
    cases = [frozenset(), *(frozenset([fact]) for fact in FOLLOWUP_FAULTS), *(
        frozenset(pair) for pair in itertools.combinations(FOLLOWUP_FAULTS, 2) if frozenset(pair) not in IMPOSSIBLE)]
    problems = []
    for case in cases:
        run.records, run.observations, run.unfinished, run.config = copy.deepcopy(pristine)
        for fact in sorted(case):
            _apply_fact(run, fact)
        result = next(c for c in runner._checks(run, target) if c.id == "cancellation")
        sections = result.metrics["cancellation_results"]
        health, answer = sections["followup"], sections["answer"]
        status, reason, phrase = _expected_followup(case)
        causal_miss = "cancel_caused_miss" in case and "no_stream" not in case
        copy_miss = case & {"cancel_caused_miss", "other_miss"}
        recorded = [r for r in run.records if r.scenario in {"cancellation_probe", "backend_cancel_followup"}]
        scored = [r for r in recorded if r.scenario == "cancellation_probe" and r.score is not None]
        check_status = ("fail" if status == "fail" or causal_miss else
                        "inconclusive" if status == "inconclusive" or case & {"no_stream", "unscored"} else "pass")
        checks = {
            "health status and reason": (health["status"], health["reason"]) == (status, reason),
            "health finding": health["summary"].count(phrase) == 1,
            "backend stop stays verified": sections["server_stopped"]["status"] == "pass",
            "copy score": (answer["copy_correct"], answer["copy_scored"]) == (
                sum(r.score is True for r in scored), len(scored)),
            "copy miss visible": ("copy score failed" in answer["label"]) == bool(copy_miss),
            "answer fails only with causal evidence": (answer["status"] == "fail") == ("cancel_caused_miss" in case),
            "causal fixture named": ("but right before it" in answer["summary"]) == ("cancel_caused_miss" in case),
            "uncontrolled fixture named": ("no comparable scored answer before cancellation" in answer["summary"])
            == ("other_miss" in case),
            "reply counts": (answer["replies_attempted"], answer["replies_received"]) == (
                len(recorded), sum(r.status == "completed" and (r.valid or r.error_code == "reasoning_budget_exhausted")
                                   for r in recorded)),
            "answer evidence IDs": answer["evidence_ids"] == [r.id for r in recorded],
            "check status": result.status == check_status,
            "typed reasons": (not result.reasons) == (check_status == "pass"),
        }
        if failed := [name for name, ok in checks.items() if not ok]:
            problems.append((sorted(case), failed, health, answer, result.status, result.reasons))
    assert not problems, "\n".join(map(str, problems))


@pytest.mark.parametrize("fault", ["partial_budget", "probes_timeout", "baseline_budget", "stop_budget",
                                   "cond_miss_truncated", "baseline_wrong", "no_probe_sent", "probe_unsent"])
def test_followup_row_names_each_fault_once_and_only_its_own(client, monkeypatch, fault):
    async def scenario():
        original = client.execute

        async def faulty(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            if fault == "partial_budget" and spec.scenario == "cancellation_probe" and spec.fixture_id == "short.copy.v2":
                return _reasoning_only(record)
            if fault == "probes_timeout" and spec.scenario == "cancellation_probe":
                return record.model_copy(update={"status": "timeout", "valid": False, "output": ""})
            if (fault == "baseline_budget" and spec.scenario == "cancellation_baseline"
                    or fault == "stop_budget" and spec.fixture_id.startswith("limits.stop.")):
                return _reasoning_only(record)
            if fault == "cond_miss_truncated" and spec.scenario == "cancellation_probe":
                update = ({"output": "Wrong answer"} if spec.fixture_id == "short.code.v2" else
                          {"output": "The quick", "finish_reason": "length"})
                return record.model_copy(update=update)
            if fault == "baseline_wrong" and spec.scenario == "cancellation_baseline":
                return record.model_copy(update={"output": "Wrong answer"})
            return record

        monkeypatch.setattr(client, "execute", faulty)
        # Five requests run everything before the follow-ups; the sixth sends only the first of two.
        cap = {"no_probe_sent": 5, "probe_unsent": 6}.get(fault, 100)
        result = check(await runner.run_suite(config(checks=["cancellation"], max_requests=cap)), "cancellation")
        sections = result.metrics["cancellation_results"]
        health, answer = sections["followup"], sections["answer"]
        if fault == "partial_budget":
            assert health["status"] == "inconclusive" and health["reason"] == "reasoning_budget"
            assert answer["label"] == "Reply received, copy score incomplete" and answer["status"] == "inconclusive"
            assert (answer["copy_correct"], answer["copy_scored"]) == (1, 1)
            assert_reasons(result, "reasoning_budget_exhausted", fixture="followup",
                           sentence="Reasoning exhausted the follow-up output budget")
            assert answer["summary"].count("output budget") == 1
        if fault == "probes_timeout":
            assert health["status"] == "fail" and health["reason"] == "followup_failed"
            assert answer["label"] == "Follow-up request failed, no scored answer"
            assert answer["summary"].count("failed after client cancellation") == 1
            assert "compared" not in answer["summary"]
            assert result.status == "fail"
            assert_reasons(result, "followup_failed", sentence="follow-up requests failed after client cancellation")
        if fault == "baseline_budget":
            assert health["status"] == "inconclusive" and health["reason"] == "reasoning_budget"
            assert answer["label"] == "Reply received, copy score passed"
            assert (answer["copy_correct"], answer["copy_scored"]) == (2, 2)
            assert (answer["replies_received"], answer["replies_attempted"]) == (2, 2)
            sentence = "pre-cancellation baseline's output budget"
            assert sentence in health["summary"] and sentence in answer["summary"]
            assert_reasons(result, "reasoning_budget_exhausted", phase="baseline",
                           sentence="pre-cancellation baseline's output budget")
        if fault == "cond_miss_truncated":  # A missing judgment never hides a verified causal miss.
            assert health["status"] == "pass"
            assert result.status == answer["status"] == "fail"
            assert_reasons(result, "correctness_below_limit", answer_kind="condition", phase="after_cancellation",
                           sentence="answers went wrong only with cancellation")
            assert answer["summary"].startswith("short.code.v2 wrong in 1 of 1, but right before it")
            assert "answers could not be scored" in answer["summary"]
        if fault == "baseline_wrong":
            assert health["status"] == answer["status"] == "pass"
            assert answer["copy_cause"] is None and answer["facts"] == ["other_miss"]
            assert answer["label"] == "Reply received, copy score passed"
            assert answer["summary"] == ("Follow-up replies received; short.code.v2 wrong 1 of 1 only before any "
                                         "cancellation, right with it (1 of 1).")
        if fault == "no_probe_sent":
            assert result.status == health["status"] == answer["status"] == "inconclusive"
            assert health["reason"] == "not_run"
            assert answer["label"] == "No follow-up sent"
            assert "compared" not in answer["summary"]
            assert (answer["replies_received"], answer["replies_attempted"]) == (0, 0)
        if fault == "probe_unsent":
            assert result.status == health["status"] == answer["status"] == "inconclusive"
            assert health["reason"] == "followup_not_run" and health["not_run"] == 1
            assert answer["label"] == "Some follow-ups not completed, copy score passed"
            assert (answer["replies_received"], answer["replies_attempted"]) == (1, 1)
            assert_reasons(result, "budget_limited", minimum=8,
                           sentence="Request budget reached before this check finished.")
            assert rc.reason("followup_not_run") in result.reasons
        if fault == "stop_budget":
            assert health["status"] == answer["status"] == "pass"
            assert sections["output_limits"]["status"] == result.status == "inconclusive"
            assert_reasons(result, "reasoning_budget_exhausted", fixture="stop",
                           sentence="stop fixture's output budget")

    run_virtual(monkeypatch, scenario())


def test_generation_uses_dedicated_longer_output_samples(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["generation"],
                                              limits=Limits(min_output_tokens_per_second=1, min_samples=2)))
        result = check(report, "generation")
        assert result.status == "pass"
        assert result.metrics["generation_rate_samples"] == 2
        assert {r.scenario for r in report.requests if r.id in result.evidence_ids} == {"generation"}

    run_virtual(monkeypatch, scenario())


def test_unstreamed_generation_cannot_pass_a_generation_rate_limit(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["generation"], stream=False,
                                              limits=Limits(min_output_tokens_per_second=1, min_samples=2)))
        result = check(report, "generation")
        assert result.status == "inconclusive"
        assert result.metrics["generation_rate_samples"] == 0

    run_virtual(monkeypatch, scenario())


def test_sustained_timing_is_observational_when_recovery_is_fast(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        client.bad_sustained = True
        report = await runner.run_suite(config(checks=["recovery"], sustained_seconds=.1,
                                              limits=Limits(latency_ms=100, min_samples=2)))
        assert any(record.scenario == "sustained" for record in report.requests)
        result = check(report, "recovery")
        assert result.status == "pass", (result.summary, result.metrics["sustained_completion"])
        assert result.metrics["recovery"]["p95_ms"] < 100
        assert result.metrics["sustained"]["p95_ms"] == 500

    run_virtual(monkeypatch, scenario())


def test_load_missing_generation_speed_evidence_is_inconclusive(client, monkeypatch):
    async def scenario():
        original = client.execute
        async def no_usage(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            record.output_tokens = None
            return record
        monkeypatch.setattr(client, "execute", no_usage)
        report = await runner.run_suite(load_config(criteria={"min_generation_tokens_per_second": 1}))
        group = load_group(report)
        assert group["status"] == check(report, "load").status == "inconclusive"
        assert group["missing_timing"]
        assert check(report, "load").metrics["highest_accepted"] == []

    run_virtual(monkeypatch, scenario())


def test_nonstreaming_cannot_pass_a_stream_gap_limit(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["generation"], stream=False,
                                              limits=Limits(stream_gap_ms=10, min_samples=2)))
        result = check(report, "generation")
        assert result.status == "inconclusive"
        assert result.metrics["missing_timing_metrics"] == ["stream_gap_ms"]

    run_virtual(monkeypatch, scenario())


def test_failed_limit_response_cannot_pass_cancellation(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def failed_limits(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == "limits":
                result.status, result.valid = "failed", False
            return result

        monkeypatch.setattr(client, "execute", failed_limits)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        assert result.status == "fail"
        assert len(result.metrics["failed_limit_requests"]) == 2

    run_virtual(monkeypatch, scenario())


def test_one_sample_still_exercises_both_output_and_stop_limits(monkeypatch):
    stop_verified(monkeypatch)

    async def scenario():
        report = await runner.run_suite(config(checks=["cancellation"], samples=1))
        assert {r.fixture_id for r in report.requests if r.scenario in {"limits", "stop_control"}} == {
            "limits.output_cap.v1", "limits.stop.v1", "limits.stop_control.v1"}
        assert check(report, "cancellation").status == "pass"

    run_virtual(monkeypatch, scenario())


def test_sustained_semantic_corruption_fails_recovery(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        original = client.execute

        async def wrong_sustained(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.scenario == "sustained":
                result.output = "corrupted answer"
            return result

        monkeypatch.setattr(client, "execute", wrong_sustained)
        report = await runner.run_suite(config(checks=["recovery"]))
        assert any(record.scenario == "sustained" for record in report.requests)
        result = check(report, "recovery")
        assert result.status == "fail"
        assert result.metrics["recovery"]["correct"] == 2
        assert result.metrics["sustained"]["correct"] == 0

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("same_origin", [True, False])
async def test_metrics_never_inherits_inference_credentials(monkeypatch, same_origin):
    import httpx

    seen = []
    monkeypatch.setenv("GIRAFFE_TEST_KEY", "local-test-key")
    actual_client = httpx.AsyncClient

    def respond(request):
        seen.append(request)
        return httpx.Response(200, text="DCGM_FI_DEV_GPU_UTIL_RATIO 0.1\n")

    def mock_client(**kwargs):
        return actual_client(**kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    target = Target(name="service", model="local", url="http://localhost:1234",
                    metrics_url="http://localhost:1234/metrics" if same_origin else "http://localhost:5555/metrics",
                    api_key_env="GIRAFFE_TEST_KEY")
    report = await runner.run_suite(config(targets=[target], checks=["gpu"], metrics=True, gpu_min_observation_seconds=0))
    assert 2 <= len(seen) <= 256
    assert all("Authorization" not in request.headers for request in seen)
    assert "local-test-key" not in report.model_dump_json()
    assert check(report, "gpu").status == "inconclusive"  # Three missing required families.


def test_pre_4_9_exporter_names_reach_the_gpu_summary(monkeypatch):
    async def scenario():
        import httpx

        actual_client = httpx.AsyncClient
        text = "\n".join(f'{name}{{gpu="0",UUID="GPU-0"}} {value}' for name, value in (
            ("DCGM_FI_DEV_FB_USED", 100), ("DCGM_FI_DEV_GPU_UTIL", 30), ("DCGM_FI_DEV_GPU_TEMP", 45),
            ("DCGM_FI_DEV_CLOCK_THROTTLE_REASONS", 0), ("DCGM_FI_DEV_XID_ERRORS", 0)))
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
            **kwargs, transport=httpx.MockTransport(lambda req: httpx.Response(200, text=text))))
        target = Target(name="service", model="local", url="http://localhost:1234",
                        metrics_url="http://localhost:1234/metrics")
        report = await runner.run_suite(config(targets=[target], checks=["gpu"], metrics=True, gpu_min_observation_seconds=0))
        result = check(report, "gpu")
        assert result.status == "inconclusive"
        assert [s["status"] for s in result.metrics["snapshots"]] and not result.metrics["devices"], result.summary
        assert "4.9.0" in result.summary and "DCGM_FI_DEV_FB_USED_BYTES" in result.summary

    run_virtual(monkeypatch, scenario(), exporter=True)


def _gpu_clock_run(monkeypatch, clock_rows):
    """A 30 s GPU observation whose nth exporter response carries clock_rows[min(n, last)]."""
    import httpx

    actual_client = httpx.AsyncClient
    labels = 'gpu="0",UUID="GPU-0",hostname="h"'
    served = []

    def respond(request):
        rows = clock_rows[min(len(served), len(clock_rows) - 1)]
        served.append(rows)
        stamp = int(time.time() * 1000)
        text = "\n".join([f"{name}{{{labels}}} {value} {stamp}" for name, value in (
            ("DCGM_FI_DEV_FB_USED_BYTES", 100), ("DCGM_FI_DEV_GPU_UTIL_RATIO", .3),
            ("DCGM_FI_DEV_GPU_TEMP_CELSIUS", 45), ("DCGM_FI_DEV_XID_ERROR", 0))] + [
            f'DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels},window_size_in_ms="{window}"{extra}}} {value} {stamp}'
            for window, extra, value in rows])
        return httpx.Response(200, text=text)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
        **kwargs, transport=httpx.MockTransport(respond)))
    target = Target(name="service", model="local", url="http://localhost:1234",
                    metrics_url="http://localhost:1234/metrics")
    report = run_virtual(monkeypatch, runner.run_suite(config(
        targets=[target], checks=["gpu"], metrics=True, gpu_min_observation_seconds=30,
        max_duration_seconds=60)), exporter=True)
    window = report.observations["targets"]["service"]["gpu_observation_window"]
    assert len(served) == 2 and window["complete"] and window["elapsed_seconds"] < 60
    return check(report, "gpu")


def test_gpu_unlabeled_zero_clock_rows_are_not_coverage(monkeypatch):
    # Review 4892549433: this one row means both no clock events and no usable samples.
    result = _gpu_clock_run(monkeypatch, [[("300000", "", 0)]])
    assert result.status == "pass", result.summary
    assert "clock_events_covered" not in result.metrics and result.metrics["clock_events_published"] is True
    assert "rolling DCGM clock-event counts cannot prove none occurred" in result.summary


def test_gpu_unlabeled_zero_is_not_a_baseline_for_later_clock_events(monkeypatch):
    result = _gpu_clock_run(monkeypatch, [[("60000", "", 0)], [("60000", ',clock_event="hw_slowdown"', 3)]])
    assert result.status == "inconclusive" and not result.metrics["alerts"], result.summary
    assert result.summary.startswith("Adverse clock events predate observation")
    assert [w["clock_event"] for w in result.metrics["warnings"] if w.get("clock_history_unknown")] == ["hw_slowdown"]


PLACEHOLDER = 'DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",UUID="GPU-0",hostname="h"} 0'


def _gpu_paced_run(monkeypatch, scrapes, *, explicit_exporter=True):
    """Untimestamped GPU scrapes at 0 s (start and sampler), 15 s and 30 s (sampler) and 33 s (end).

    Each entry is (normal GPU series?, extra exposition lines). Three 11 s requests keep
    the 15 s sampler running, and the end scrape follows them.
    """
    import httpx

    actual_client = httpx.AsyncClient
    labels = 'gpu="0",UUID="GPU-0",hostname="h"'
    served = []

    def respond(request):
        assert (request.method, request.url.path) == ("GET", "/metrics")
        normal, extra = scrapes[len(served)]
        served.append(clock.monotonic())
        # An unmapped DCGM row keeps every body a recognized exposition, with or without the placeholder.
        text = "\n".join([f"DCGM_FI_DEV_SM_CLOCK{{{labels}}} 1410"] + ([
            f"{name}{{{labels}}} {value}" for name, value in (
                ("DCGM_FI_DEV_FB_USED_BYTES", 100 + len(served)), ("DCGM_FI_DEV_GPU_UTIL_RATIO", .3),
                ("DCGM_FI_DEV_GPU_TEMP_CELSIUS", 45), ("DCGM_FI_DEV_XID_ERROR", 0))] if normal else []) + extra)
        return httpx.Response(200, text=text)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
        **kwargs, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(FakeClient, "delay", 11)
    target = Target(name="service", model="local", url="http://localhost:1234",
                    metrics_url="http://localhost:1234/metrics" if explicit_exporter else None)
    report = run_virtual(monkeypatch, runner.run_suite(config(
        targets=[target], checks=["gpu", "serving"], metrics=True, gpu_min_observation_seconds=15,
        metrics_interval_seconds=15, concurrency=1, max_duration_seconds=120, request_timeout_seconds=60)),
        exporter=True)
    assert [round(at - served[0]) for at in served] == [0, 0, 15, 30, 33]
    return report.observations["targets"]["service"]["gpu_observation_window"], check(report, "gpu")


@pytest.mark.parametrize("second_gpu", [False, True])
def test_gpu_clock_only_middle_scrape_keeps_in_run_events(monkeypatch, second_gpu):
    # The 10 s window at t=15 is inside the run and expires before the next measurement.
    slowdown = 'DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",UUID="GPU-0",hostname="h",' \
               'window_size_in_ms="10000",clock_event="hw_slowdown"} 3'
    scrapes = [(i != 2, ([slowdown] if i == 2 else []) + (_dcgm_device("1", "fresh", i) if second_gpu else []))
               for i in range(5)]
    window, result = _gpu_paced_run(monkeypatch, scrapes)
    assert window["complete"] and window["elapsed_seconds"] == 33
    assert result.metrics["completed"] == (5 if second_gpu else 4)
    assert result.status == "fail", result.summary
    alert, = result.metrics["alerts"]
    assert (alert["gpu"], alert["clock_event"], alert["value"], alert["snapshots"]) == ("0", "hw_slowdown", 3, [2])


@pytest.mark.parametrize("placeholder", [True, False])
def test_gpu_placeholder_only_end_scrape_is_not_fresh(monkeypatch, placeholder):
    # dcgm-exporter 4.10 emits the unlabeled zero whenever its clock-event counts are empty.
    # Review 4893049877: a placeholder-only end scrape once read as fresh and passed.
    window, result = _gpu_paced_run(monkeypatch, [(True, [])] * 4 + [(False, [PLACEHOLDER] if placeholder else [])])
    assert result.status == "inconclusive", result.summary
    assert window["end_scrape_fresh"] is False and window["complete"] is False
    assert result.summary.startswith("GPU end scrape did not return fresh device samples")
    # The placeholder proves the clock-event gauge is published, so it is not unavailable.
    assert result.metrics["unavailable_families"] == ([] if placeholder else ["throttling"])
    assert result.metrics["devices"][0]["disappeared_at_snapshot"] is None


def test_gpu_blank_measurement_cannot_close_observation_window(monkeypatch):
    blank = 'DCGM_FI_DEV_FB_USED_BYTES{gpu="0",UUID="GPU-0",hostname="h"} 9223372036854775792'
    window, result = _gpu_paced_run(monkeypatch, [(True, [])] * 4 + [(False, [blank, PLACEHOLDER])])
    assert window["end_scrape_fresh"] is False and window["complete"] is False
    assert result.status == "inconclusive"
    assert_reasons(result, "gpu_observation_window_incomplete",
                   sentence="GPU end scrape did not return fresh device samples", end_scrape_fresh=False)
    assert "memory" in result.metrics["snapshots"][-1]["unavailable"]


def test_discovered_gpu_exporter_keeps_sampling_after_clock_only_middle_scrape(monkeypatch):
    scrapes = [(False, [PLACEHOLDER]) if index == 2 else
               (True, _dcgm_device("1", "fresh", index)) for index in range(5)]
    window, result = _gpu_paced_run(monkeypatch, scrapes, explicit_exporter=False)
    assert FakeClient.scenarios == [("service", "initial"), ("service", "warm"), ("service", "warm")]
    assert window["complete"] and window["end_scrape_fresh"]
    assert result.status == "pass", result.summary
    assert result.metrics["completed"] == 4
    assert result.metrics["observed_gpu_count"] == 2
    assert all(device["disappeared_at_snapshot"] is None for device in result.metrics["devices"])


@pytest.mark.parametrize("placeholder", [True, False])
def test_gpu_placeholder_does_not_start_the_clock_event_window(monkeypatch, placeholder):
    slowdown = ['DCGM_EXP_CLOCK_EVENTS_COUNT{gpu="0",UUID="GPU-0",hostname="h",'
                'window_size_in_ms="30000",clock_event="hw_slowdown"} 3']
    start = (False, [PLACEHOLDER] if placeholder else [])
    window, result = _gpu_paced_run(monkeypatch, [start, start, (True, slowdown), (True, slowdown), (True, slowdown)])
    # Only 18 s separate the usable scrapes, so the 30 s count may predate the observation.
    assert result.status == "inconclusive" and not result.metrics["alerts"], result.summary
    assert window["complete"] and window["elapsed_seconds"] == 18
    assert result.summary.startswith("Adverse clock events predate observation")


def _gpu_listing_run(monkeypatch, bodies, *, gpu_min_observation_seconds=30):
    """A runner GPU observation whose nth exporter response is bodies[min(n, last)](n)."""
    import httpx

    actual_client = httpx.AsyncClient
    served = []

    def respond(request):
        body = bodies[min(len(served), len(bodies) - 1)](len(served))
        served.append(body)
        return httpx.Response(200, text=body)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
        **kwargs, transport=httpx.MockTransport(respond)))
    target = Target(name="service", model="local", url="http://localhost:1234",
                    metrics_url="http://localhost:1234/metrics")
    report = run_virtual(monkeypatch, runner.run_suite(config(
        targets=[target], checks=["gpu"], metrics=True, gpu_min_observation_seconds=gpu_min_observation_seconds,
        max_duration_seconds=60)), exporter=True)
    return report.observations["targets"]["service"]["gpu_observation_window"], check(report, "gpu")


def _dcgm_device(gpu, state, n, *, clock=None):
    """Untimestamped dcgm-exporter rows for one device; memory changes per scrape n."""
    labels = f'gpu="{gpu}",UUID="GPU-{gpu}",hostname="h"'
    if state == "placeholder":
        return [f'DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels},window_size_in_ms="300000"}} 0']
    if state == "labeled":
        # A GPU off the bus: dcgm-exporter 4.10 keeps its windowed rolling counts for up to W.
        return [f'DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels},window_size_in_ms="300000",clock_event="{event}"}} {count}'
                for event, count in (("gpu_idle", 280 - n), ("power_cap", 40 + n))]
    if state == "absent":
        return []
    stamp = f" {int((time.time() - 600) * 1000)}" if state == "stale" else ""
    lines = [f"{name}{{{labels}}} {value}{stamp}" for name, value in (
        ("DCGM_FI_DEV_FB_USED_BYTES", 100 + n), ("DCGM_FI_DEV_GPU_UTIL_RATIO", .3),
        ("DCGM_FI_DEV_GPU_TEMP_CELSIUS", 45), ("DCGM_FI_DEV_XID_ERROR", 0))]
    return lines + ([f'DCGM_EXP_CLOCK_EVENTS_COUNT{{{labels},window_size_in_ms="300000",clock_event="{clock[0]}"}} '
                     f'{clock[1]}'] if clock else [])


def _dcgm_body(devices, *, clock=None):
    """devices: [(gpu, state)] in exposition order."""
    return lambda n: "\n".join(['DCGM_FI_DEV_SM_CLOCK{gpu="9"} 1410'] + [
        line for gpu, state in devices for line in _dcgm_device(gpu, state, n, clock=clock)])


@pytest.mark.parametrize("order", [("0", "1"), ("1", "0")])
@pytest.mark.parametrize("final,verdict", [("placeholder", "inconclusive"), ("labeled", "inconclusive"),
                                           ("stale", "inconclusive"), ("absent", "fail")])
def test_gpu_final_placeholder_keeps_the_device_listed(monkeypatch, order, final, verdict):
    # Review 4897166061 (F1): GPU 0 has only the unlabeled clock-event zero in the final scrape.
    start = _dcgm_body([(gpu, "fresh") for gpu in order])
    end = _dcgm_body([(gpu, final if gpu == "0" else "fresh") for gpu in order])
    window, result = _gpu_listing_run(monkeypatch, [start, end])
    assert window["complete"] and window["end_scrape_fresh"]
    assert result.status == verdict, result.summary
    rows = {row["gpu"]: row for row in result.metrics["devices"]}
    assert sorted(rows) == ["0", "1"]
    assert (rows["0"]["disappeared_at_snapshot"] is not None) == (final == "absent")
    assert rows["1"]["disappeared_at_snapshot"] is None
    if verdict == "inconclusive":
        assert result.summary.startswith("GPU device samples are stale or missing in the first or last")


@pytest.mark.parametrize("devices", [1, 2])
def test_gpu_end_scrape_with_only_labeled_counts_is_not_fresh(monkeypatch, devices):
    # Review V4-1: every GPU lost at the end while the exporter keeps its labeled rolling counts.
    gpus = [str(gpu) for gpu in range(devices)]
    start = _dcgm_body([(gpu, "fresh") for gpu in gpus], clock=("gpu_idle", 280))
    end = _dcgm_body([(gpu, "labeled") for gpu in gpus])
    window, result = _gpu_listing_run(monkeypatch, [start, end])
    assert window["end_scrape_fresh"] is False and window["complete"] is False
    assert result.status == "inconclusive", result.summary
    assert result.summary.startswith("GPU end scrape did not return fresh device samples")
    assert all(row["disappeared_at_snapshot"] is None and not row["fresh_in_first_and_last_snapshot"]
               for row in result.metrics["devices"])
    assert result.metrics["completed"] == 1
    assert all("throttling" not in snap["unavailable"] for snap in result.metrics["snapshots"])


def test_gpu_constant_rolling_clock_count_is_not_coverage(monkeypatch):
    # Review 4897166068 (F2): two scrapes 30 s apart, the same gpu_idle=3 in a 300 s window.
    window, result = _gpu_listing_run(monkeypatch, [_dcgm_body([("0", "fresh")], clock=("gpu_idle", 3))])
    assert window["complete"] and window["elapsed_seconds"] == 30
    assert result.status == "pass", result.summary
    assert "clock_events_covered" not in result.metrics and result.metrics["clock_events_published"] is True
    assert ("no new XID, configured temperature violation or repeated in-run adverse clock events were observed; "
            "rolling DCGM clock-event counts cannot prove none occurred;") in result.summary


@pytest.mark.parametrize("devices", [1, 2])
def test_gpu_placeholders_only_keep_their_own_summary_through_the_runner(monkeypatch, devices):
    body = _dcgm_body([(str(gpu), "placeholder") for gpu in range(devices)])
    window, result = _gpu_listing_run(monkeypatch, [body])
    assert window["complete"] is False and window["end_scrape_fresh"] is False
    assert result.status == "inconclusive"
    assert result.metrics["gpu_samples_seen"] is False and len(result.metrics["devices"]) == devices
    assert_reasons(result, "gpu_clock_rows_only",
                   sentence="GPU device(s) via DCGM_EXP_CLOCK_EVENTS_COUNT but publishes no GPU measurements",
                   device_count=devices)


def test_gpu_incomplete_window_override_still_applies_with_samples(monkeypatch):
    window, result = _gpu_listing_run(monkeypatch, [_dcgm_body([("0", "fresh")])], gpu_min_observation_seconds=120)
    assert window["complete"] is False and result.metrics["gpu_samples_seen"] is True
    assert result.status == "inconclusive"
    assert result.summary.startswith("GPU observation window shorter than exporter refresh.")


def test_gpu_snapshot_view_marks_clock_counts_as_rolling(monkeypatch):
    import json
    import subprocess
    from pathlib import Path

    body = _dcgm_body([("0", "fresh"), ("1", "placeholder")], clock=("hw_slowdown", 2))
    _, result = _gpu_listing_run(monkeypatch, [body])
    snapshots = result.metrics["snapshots"]
    assert all("throttling" not in snap["unavailable"] for snap in snapshots)
    module = (Path(__file__).parents[1] / "src/giraffe/static/run-view.mjs").as_uri()
    script = (f"import {{renderGpuSnapshots}} from {json.dumps(module)}; "
              f"console.log(renderGpuSnapshots({json.dumps(snapshots[-1:])}))")
    html = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True,
                          check=True).stdout
    assert "Unavailable: " not in html and "DCGM_FI_DEV_FB_USED_BYTES" in html
    assert html.count("Rolling count over 300 s") == 1
    assert "Exporter placeholder" in html and "Count unavailable" in html
    row = next(part for part in html.split("<tr>") if "Rolling count" in part)
    assert '<td class="mono">2 samples</td>' in row


def _dcgm_4_10_body(*, drop_measurements=()):
    """The 4.10.0 default fixture plus the exporter's real unlabeled clock-event row for each GPU."""
    import re
    from pathlib import Path

    fixture = (Path(__file__).parent / "fixtures" / "dcgm_exporter_4.10.0_default.prom").read_text()

    def body(n):
        lines = []
        for line in fixture.splitlines():
            if line.startswith("DCGM_FI_DEV_FB_USED_BYTES{"):
                line = re.sub(r" \S+$", f" {72031739904 + n}", line)
            if any(f'gpu="{gpu}"' in line for gpu in drop_measurements) and not line.startswith("#"):
                continue
            lines.append(line)
        for gpu, uuid_, bus in (("0", "GPU-5f1c2a3e-0b7d-4c6e-9a10-1f2e3d4c5b60", "00000000:18:00.0"),
                                ("1", "GPU-8a9b0c1d-2e3f-4a5b-8c7d-6e5f4a3b2c10", "00000000:2A:00.0")):
            lines.append(f'DCGM_EXP_CLOCK_EVENTS_COUNT{{gpu="{gpu}",UUID="{uuid_}",pci_bus_id="{bus}",'
                         f'device="nvidia{gpu}",modelName="NVIDIA H100 80GB HBM3",hostname="gpu-node-01",'
                         'window_size_in_ms="300000"} 0')
        return "\n".join(lines)
    return body


@pytest.mark.parametrize("final_drop,verdict", [((), "pass"), (("0",), "inconclusive")])
def test_gpu_dcgm_exporter_4_10_clock_event_rows_through_the_runner(monkeypatch, final_drop, verdict):
    window, result = _gpu_listing_run(monkeypatch, [_dcgm_4_10_body(), _dcgm_4_10_body(drop_measurements=final_drop)])
    assert window["complete"], window
    assert result.status == verdict, result.summary
    assert result.metrics["clock_events_published"] is True and len(result.metrics["devices"]) == 2
    assert all(row["disappeared_at_snapshot"] is None for row in result.metrics["devices"])
    listed = [row["labels"] for row in result.metrics["snapshots"][0]["gpu_clock_counts"]]
    assert [entry["gpu"] for entry in listed] == ["0", "1"]
    assert set(listed[0]) == {"gpu", "UUID", "pci_bus_id", "device", "modelName", "hostname", "window_size_in_ms"}
    assert all("throttling" not in snap["unavailable"] for snap in result.metrics["snapshots"])
    assert all(not sample["stale"] and sample["sample_timestamp_ms"] is None
               for snap in result.metrics["snapshots"] for sample in snap["samples"])


def test_stale_gpu_samples_are_unavailable(monkeypatch):
    async def scenario():
        import httpx

        actual_client = httpx.AsyncClient
        timestamp = int((time.time()-300)*1000)
        text = "\n".join(f"{name} 1 {timestamp}" for name in [
            "DCGM_FI_DEV_FB_USED_BYTES", "DCGM_FI_DEV_GPU_UTIL_RATIO", "DCGM_FI_DEV_GPU_TEMP_CELSIUS",
            "DCGM_EXP_CLOCK_EVENTS_COUNT", "DCGM_FI_DEV_XID_ERROR"])

        def mock_client(**kwargs):
            return actual_client(**kwargs, transport=httpx.MockTransport(lambda req: httpx.Response(200, text=text)))

        monkeypatch.setattr(httpx, "AsyncClient", mock_client)
        target = Target(name="service", model="local", url="http://localhost:1234",
                        metrics_url="http://localhost:1234/metrics")
        report = await runner.run_suite(config(targets=[target], checks=["gpu"], metrics=True, gpu_min_observation_seconds=0))
        result = check(report, "gpu")
        assert result.status == "inconclusive"
        assert len(result.metrics["unavailable_families"]) == 5
        assert all(sample["stale"] for snapshot in result.metrics["snapshots"] for sample in snapshot["samples"])
        assert "GPU metrics exporter" in result.summary
        assert "scored answers" not in result.summary and "output budget" not in result.summary

    run_virtual(monkeypatch, scenario())


def test_operator_stop_is_missing_evidence_not_endpoint_failure(client, monkeypatch):
    async def scenario():
        client.delay = .5
        stop = asyncio.Event()
        started = asyncio.Event()
        execute = client.execute

        async def request_started(self, spec, **kwargs):
            started.set()
            return await execute(self, spec, **kwargs)

        monkeypatch.setattr(client, "execute", request_started)
        task = asyncio.create_task(runner.run_suite(config(), stop_event=stop))
        await asyncio.wait_for(started.wait(), 5)
        stop.set()
        report = await task
        result = check(report, "serving")
        assert report.overall == result.status == "inconclusive"
        assert result.metrics["cancelled"] == 1
        assert result.metrics["failed"] == result.metrics["timed_out"] == 0

    run_virtual(monkeypatch, scenario())


def test_run_duration_cutoff_is_not_a_request_timeout_failure(client, monkeypatch):
    client.delay = .5
    # Virtual time: cold-start setup (first test in a process) no longer eats the 20 ms cap.
    report = run_virtual(monkeypatch, runner.run_suite(config(max_duration_seconds=.02)))
    assert report.overall == "inconclusive"
    assert report.requests[0].status == "cancelled"
    assert check(report, "serving").metrics["timed_out"] == 0


def test_actual_request_timeout_remains_endpoint_failure(monkeypatch, client):
    async def scenario():
        client.delay = .1
        report = await runner.run_suite(config(request_timeout_seconds=.01, stop_after_errors=1))
        assert report.overall == "fail"
        assert report.requests[0].status == "timeout"
        assert check(report, "serving").metrics["timed_out"] == 1

    run_virtual(monkeypatch, scenario())


def test_oversized_metrics_response_is_unavailable_and_bounded(monkeypatch):
    async def scenario():
        import httpx

        actual_client = httpx.AsyncClient
        consumed = []

        class LargeBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                for index in range(10):
                    consumed.append(index)
                    yield b"x" * (1024 * 1024)

        def mock_client(**kwargs):
            return actual_client(**kwargs, transport=httpx.MockTransport(
                lambda req: httpx.Response(200, stream=LargeBody())))

        monkeypatch.setattr(httpx, "AsyncClient", mock_client)
        target = Target(name="service", model="local", url="http://localhost:1234",
                        metrics_url="http://localhost:1234/metrics")
        report = await runner.run_suite(config(targets=[target], checks=["gpu"], metrics=True, gpu_min_observation_seconds=0))
        result = check(report, "gpu")
        assert result.status == "inconclusive"
        assert len(consumed) == 2 * len(result.metrics["snapshots"])  # 1 MiB retained + rejecting chunk per scrape.
        assert all(snapshot["status"] == "response_limit" for snapshot in result.metrics["snapshots"])

    run_virtual(monkeypatch, scenario())


def test_recovery_missing_configured_output_rate_is_inconclusive(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        original = client.execute

        async def no_output_usage(self, *args, **kwargs):
            result = await original(self, *args, **kwargs)
            result.output_tokens = None
            return result

        monkeypatch.setattr(client, "execute", no_output_usage)
        report = await runner.run_suite(config(checks=["recovery"],
                                              limits=Limits(min_output_tokens_per_second=1, min_samples=2)))
        result = check(report, "recovery")
        assert result.status == report.overall == "inconclusive"
        assert result.metrics["missing_timing_metrics"] == ["generation_tokens_per_second"]
        assert result.metrics["sustained"]["completed"] > 0
        assert result.metrics["recovery"]["completed"] == 2

    run_virtual(monkeypatch, scenario())


def test_nonstreaming_recovery_cannot_pass_configured_gap_limit(monkeypatch):
    async def scenario():
        report = await runner.run_suite(config(checks=["recovery"], stream=False,
                                              limits=Limits(stream_gap_ms=10, min_samples=2)))
        result = check(report, "recovery")
        assert result.status == report.overall == "inconclusive"
        assert result.metrics["missing_timing_metrics"] == ["stream_gap_ms"]

    run_virtual(monkeypatch, scenario())


def test_load_semantic_failures_are_not_acceptable(client, monkeypatch):
    async def scenario():
        original = client.execute
        async def wrong_answer(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            if (spec.load_point or {}).get("point_id"):
                record.output = "incorrect known answer"
            return record
        monkeypatch.setattr(client, "execute", wrong_answer)
        report = await runner.run_suite(load_config())
        group = load_group(report)
        assert group["correct"] == 0 and group["scored"] > 0
        assert group["status"] == check(report, "load").status == report.overall == "fail"
        assert check(report, "load").metrics["highest_accepted"] == []

    run_virtual(monkeypatch, scenario())


def test_load_unscored_valid_answers_remain_inconclusive(monkeypatch):
    async def scenario():
        original = runner.score_response
        def omit_score(spec, record):
            record = original(spec, record)
            if (spec.load_point or {}).get("point_id"):
                record.score = None
            return record
        monkeypatch.setattr(runner, "score_response", omit_score)
        report = await runner.run_suite(load_config())
        group = load_group(report)
        assert group["unscored"] == group["valid"] == 4
        assert group["status"] == "inconclusive" and group["failed"] == 0

    run_virtual(monkeypatch, scenario())


def test_output_cap_includes_reported_reasoning_tokens(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def excessive_reasoning(self, spec, **kwargs):
            result = await original(self, spec, **kwargs)
            if spec.fixture_id == "limits.output_cap.v1":
                result.completion_tokens, result.output_tokens = 20, 4
            return result

        monkeypatch.setattr(client, "execute", excessive_reasoning)
        report = await runner.run_suite(config(checks=["cancellation"]))
        result = check(report, "cancellation")
        assert result.status == report.overall == "fail"
        assert len(result.metrics["output_cap_violations"]) == 1

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("check_id", ["first_output", "generation", "recovery"])
def test_generator_saturation_makes_timing_violation_inconclusive(monkeypatch, check_id):
    async def scenario():
        original = runner._Run.monitor

        async def saturated(self, tasks):
            self.max_lag_ms = 500
            self.timing_health.windows.append({"start_ms": 0, "end_ms": 10000, "lag_ms": 500})
            await original(self, tasks)

        monkeypatch.setattr(runner._Run, "monitor", saturated)
        report = await runner.run_suite(config(checks=[check_id], limits=Limits(
            first_output_ms=1, latency_ms=1, stream_gap_ms=1, min_samples=2)))
        result = check(report, check_id)
        assert result.status == report.overall == "inconclusive"
        if check_id == "capacity":
            assert result.metrics["highest_acceptable_rate_rps"] is None

    run_virtual(monkeypatch, scenario())


def test_delay_outside_requests_does_not_disqualify_timing(monkeypatch):
    async def scenario():
        original = runner._checks

        def delayed(self, target):
            self.max_lag_ms = 500
            self.timing_health.windows[:] = [{"start_ms": 10000, "end_ms": 10550, "lag_ms": 500}]
            return original(self, target)

        monkeypatch.setattr(runner, "_checks", delayed)
        report = await runner.run_suite(config(checks=["first_output", "generation"],
            limits=Limits(first_output_ms=100, latency_ms=100, min_samples=2)))
        assert check(report, "first_output").status == "pass"
        assert check(report, "generation").status == "pass"
        assert report.observations["generator_max_lag_ms"] == 500
        assert not check(report, "generation").metrics["timing_quality"]["affected_request_ids"]

    run_virtual(monkeypatch, scenario())


def test_delay_in_generation_does_not_disqualify_earlier_first_output(monkeypatch):
    async def scenario():
        original = runner._checks

        def delayed(self, target):
            request = next(r for r in self.records if r.scenario == "generation")
            self.max_lag_ms = 500
            self.timing_health.windows[:] = [{
                "start_ms": request.dispatch_ms + request.first_output_ms + .1,
                "end_ms": request.completed_ms, "lag_ms": 500,
            }]
            return original(self, target)

        monkeypatch.setattr(runner, "_checks", delayed)
        report = await runner.run_suite(config(checks=["first_output", "generation"],
            limits=Limits(first_output_ms=100, latency_ms=100, min_samples=2)))
        assert check(report, "first_output").status == "pass"
        result = check(report, "generation")
        assert result.status == "inconclusive"
        assert result.metrics["timing_quality"]["affected_request_ids"]
        assert result.metrics["completed"] == 2  # Delayed samples are retained.

    run_virtual(monkeypatch, scenario())


async def test_blocking_final_callback_is_captured_before_monitor_cancellation(client, monkeypatch):
    original = client.execute
    completed = 0

    async def execute(self, spec, **kwargs):
        nonlocal completed
        record = await original(self, spec, **kwargs)
        completed += 1
        if completed == 3:
            time.sleep(.18)
            record.elapsed_ms += 180
        return record

    monkeypatch.setattr(client, "execute", execute)
    report = await runner.run_suite(config(checks=["generation"], concurrency=1,
        limits=Limits(latency_ms=1000, min_samples=2)))
    health = report.observations["client_timing_health"]
    assert health["delayed_sample_count"] >= 1
    assert health["max_lag_ms"] > 100
    assert check(report, "generation").status == "inconclusive"
    assert len(report.requests) == 3 and report.requests[-1].elapsed_ms >= 180


def test_delay_on_another_target_does_not_change_completed_target(monkeypatch):
    async def scenario():
        original = runner._checks

        def delayed(self, target):
            request = next(r for r in self.records if r.target == "second" and r.scenario == "generation")
            self.max_lag_ms = 500
            self.timing_health.windows[:] = [{"start_ms": request.dispatch_ms,
                "end_ms": request.completed_ms, "lag_ms": 500}]
            return original(self, target)

        monkeypatch.setattr(runner, "_checks", delayed)
        report = await runner.run_suite(config(checks=["generation"], targets=[
            Target(name=name, model="local", url="http://localhost:1234") for name in ["service", "second"]],
            limits=Limits(latency_ms=1000, min_samples=2)))
        assert check(report, "generation", "service").status == "pass"
        assert check(report, "generation", "second").status == "inconclusive"

    run_virtual(monkeypatch, scenario())


async def test_client_dispatch_anchor_excludes_slow_progress_callback(monkeypatch):
    from giraffe.client import LLMClient
    from tests.fake_endpoint import FakeEndpoint

    monkeypatch.setattr(runner, "LLMClient", LLMClient)

    def progress(event):
        if event["event"] == "request_started":
            time.sleep(.02)

    with FakeEndpoint(first_token_delay=.001, chunk_delay=0) as endpoint:
        report = await runner.run_suite(config(checks=["generation"], targets=[
            Target(name="service", model="fake-model", url=endpoint.url)]), progress=progress)
    assert len(report.requests) == 3
    assert [r.scenario for r in report.requests] == ["initial", "generation", "generation"]
    assert all(r.timing_start_ms - r.dispatch_ms >= 20 for r in report.requests)
    assert all("_timing_started_monotonic" not in r.model_dump() for r in report.requests)


@pytest.mark.parametrize("check_id", ["recovery"])
def test_generator_saturation_does_not_hide_known_answer_failure(client, monkeypatch, check_id):
    async def scenario():
        client.bad_target = "service"
        original = runner._Run.monitor

        async def saturated(self, tasks):
            self.max_lag_ms = 500
            self.timing_health.windows.append({"start_ms": 0, "end_ms": 10000, "lag_ms": 500})
            await original(self, tasks)

        monkeypatch.setattr(runner._Run, "monitor", saturated)
        report = await runner.run_suite(config(checks=[check_id], limits=Limits(
            latency_ms=1, min_samples=2)))
        assert check(report, check_id).status == report.overall == "fail"

    run_virtual(monkeypatch, scenario())


def test_metrics_trickle_has_a_total_deadline(monkeypatch):
    from tests.virtual_clock import run_virtual

    metrics = runner._metrics

    async def scenario():
        import httpx

        actual_client = httpx.AsyncClient
        chunks = []

        class Trickle(httpx.AsyncByteStream):
            async def __aiter__(self):
                for index in range(1000):
                    await asyncio.sleep(.003)
                    chunks.append(index)
                    yield b"DCGM_FI_DEV_GPU_UTIL_RATIO 1\n"

        def mock_client(**kwargs):
            return actual_client(**kwargs, transport=httpx.MockTransport(
                lambda req: httpx.Response(200, stream=Trickle())))

        monkeypatch.setattr(httpx, "AsyncClient", mock_client)
        target = Target(name="service", model="local", url="http://localhost:1234",
                        metrics_url="http://localhost:1234/metrics")
        state = runner._Run(config(targets=[target], max_duration_seconds=.03), None, None)
        started = clock.monotonic()
        await metrics(state, target, "before")
        snapshot = state.observations["service"]["metrics"][0]
        assert clock.monotonic()-started < .1
        assert 0 < len(chunks) < 20
        assert snapshot["status"] == "connection_failure"
        assert "TimeoutError" in snapshot["reason"]
        assert len(snapshot["unavailable"]) == 5

    run_virtual(monkeypatch, scenario())


async def test_metrics_skips_when_stop_already_requested(monkeypatch):
    import httpx
    def unexpected_request(**kwargs):
        pytest.fail("A stopped run must not open a metrics client")

    monkeypatch.setattr(httpx, "AsyncClient", unexpected_request)
    target = Target(name="service", model="local", url="http://localhost:1234",
                    metrics_url="http://localhost:1234/metrics")
    stop = asyncio.Event()
    stop.set()
    state = runner._Run(config(targets=[target]), None, stop)
    await runner._metrics(state, target, "before")
    assert "stopped" in state.observations["service"]["metrics"][0]["reason"]


def test_gpu_freshness_override_survives_shared_telemetry_collection(monkeypatch):
    import httpx

    from tests.virtual_clock import run_virtual

    actual_client = httpx.AsyncClient
    # Staleness is judged on wall time (time.time(), outside the clock seam), so the
    # samples stay 30 s old under the virtual run, which spends no real seconds.
    timestamp = int((time.time() - 30) * 1000)
    metrics = "\n".join(f"{name} 1 {timestamp}" for name in [
        "DCGM_FI_DEV_FB_USED_BYTES", "DCGM_FI_DEV_GPU_UTIL_RATIO", "DCGM_FI_DEV_GPU_TEMP_CELSIUS",
        "DCGM_EXP_CLOCK_EVENTS_COUNT", "DCGM_FI_DEV_XID_ERROR",
    ])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
        **kwargs, transport=httpx.MockTransport(lambda _: httpx.Response(200, text=metrics))))
    target = Target(name="service", model="local", url="http://localhost:1234",
                    metrics_url="http://localhost:1234/metrics")

    async def both():
        baseline = await runner.run_suite(config(targets=[target], checks=["gpu"], gpu_min_observation_seconds=0))
        strict = await runner.run_suite(config(targets=[target], checks=["gpu"], gpu_min_observation_seconds=0,
            test_options={"gpu": {"metrics_max_age_seconds": 5}}))
        return baseline, strict

    baseline, strict = run_virtual(monkeypatch, both(), exporter=True)
    assert not baseline.requests and not strict.requests
    assert check(baseline, "gpu").status == "inconclusive"
    assert check(baseline, "gpu").metrics["warnings"][0]["historical_xid"] == 1
    assert check(strict, "gpu").status == "inconclusive"
    # The unlabeled clock-event row is a placeholder listing: it proves the gauge is published.
    assert check(strict, "gpu").metrics["unavailable_families"] == ["device_errors", "memory", "temperature",
                                                                    "utilization"]
    assert strict.observations["targets"]["service"]["serving_telemetry"]["snapshots"]


def test_saved_inactive_drafts_do_not_change_load_fixture_identity(monkeypatch):
    async def scenario():
        baseline = await runner.run_suite(load_config())
        changed = await runner.run_suite(load_config(sessions={"sessions": 3}, forced_tool_diagnostic=True))
        assert baseline.manifest["fixture_pack"] == changed.manifest["fixture_pack"]
        assert changed.manifest["config"]["sessions"]["sessions"] == 3
        assert changed.manifest["config"]["forced_tool_diagnostic"] is True

    run_virtual(monkeypatch, scenario())


def test_selected_load_settings_change_executed_fixture_identity(monkeypatch):
    async def scenario():
        baseline = await runner.run_suite(load_config(rate=20))
        changed = await runner.run_suite(load_config(rate=40))
        assert baseline.manifest["fixture_pack"]["workload_fixture_sha256"] != changed.manifest["fixture_pack"]["workload_fixture_sha256"]

    run_virtual(monkeypatch, scenario())


def _pack_config(**overrides):
    return load_config(**({
        "checks": ["load", "correctness"], "request_source": "request_pack",
        "request_pack": {"version": 1, "cases": [
            {"fixture_id": key, "messages": [{"role": "user", "content": key}],
             "scorer": "exact", "expected": key} for key in ("alpha", "beta")]},
        "limits": Limits(latency_ms=1000, min_samples=2),
    } | overrides))


def pack_config(**overrides):
    return _pack_config(**({"duration": 1} | overrides))


def test_pack_control_is_serial_and_reused_for_correctness(client, monkeypatch):
    async def scenario():
        observed = []
        execute = client.execute

        async def capture(self, spec, **kwargs):
            observed.append(spec.model_dump())
            return await execute(self, spec, **kwargs)

        monkeypatch.setattr(client, "execute", capture)
        report = await runner.run_suite(_pack_config(max_output_tokens=7))
        quiet = [r for r in report.requests if r.scenario == "pack_control"]
        loaded = [r for r in report.requests if (r.load_point or {}).get("point_id")]
        assert len(quiet) == 2 and len(loaded) == 4
        assert all(r.overlap == 1 for r in quiet)
        assert all(r.requested_max_tokens == 7 for r in quiet + loaded)
        assert check(report, "correctness").metrics["attempted"] == 6
        assert check(report, "correctness").metrics["request_pack"]["control_status"] == "pass"
        assert report.manifest["request_pack"]
        assert {r.fixture_id for r in report.requests} == {"pack:alpha", "pack:beta"}

    run_virtual(monkeypatch, scenario())


def test_quiet_wrong_answer_does_not_filter_pack_or_stop_load(client, monkeypatch):
    async def scenario():
        execute = client.execute
        async def quiet_wrong(self, spec, **kwargs):
            record = await execute(self, spec, **kwargs)
            if spec.scenario == "pack_control" and spec.fixture_id == "pack:alpha":
                record.output = "wrong"
            return record
        monkeypatch.setattr(client, "execute", quiet_wrong)
        report = await runner.run_suite(_pack_config(stop_after_errors=1))
        assert check(report, "correctness").status == "fail"
        assert_reasons(check(report, "correctness"), "correctness_below_limit", phase="pack_serial",
                       sentence="One request at a time: request-pack answers failed.")
        assert load_group(report)["correct"] == load_group(report)["scored"] == 4
        assert check(report, "correctness").metrics["request_pack"]["control_status"] == "fail"
        assert report.abort_reason is None

    run_virtual(monkeypatch, scenario())


def test_correctness_only_pack_uses_quiet_and_concurrent_pass_and_case_coverage_floor(monkeypatch):
    async def scenario():
        report = await runner.run_suite(_pack_config(checks=["correctness"], samples=20,
                                                   limits=Limits(min_samples=5)))
        result = check(report, "correctness")
        assert len(report.requests) == 4 and result.status == "pass"
        assert not result.metrics.get("low_confidence", False)
        assert result.metrics["request_pack"]["coverage_complete"]

    run_virtual(monkeypatch, scenario())


def test_pack_correctness_ignores_scheduled_multi_user_answers(client, monkeypatch):
    async def scenario():
        execute = client.execute

        async def wrong_arrivals(self, spec, **kwargs):
            record = await execute(self, spec, **kwargs)
            if spec.check_ids == ["multi_user"]:
                record.output = "wrong"
            return record

        monkeypatch.setattr(client, "execute", wrong_arrivals)
        report = await runner.run_suite(pack_config(checks=["correctness", "multi_user"], multi_user={
            "levels": [2], "scenarios": ["arrivals"], "duration_seconds": .2,
            "arrivals": {"requests_per_second": 5}}))
        arrivals = [row for row in report.requests if "multi_user" in row.check_ids]
        assert len(arrivals) == 2
        assert all(row.score is False and row.traffic_rate_rps is None for row in arrivals)
        correctness = check(report, "correctness")
        assert correctness.status == "pass"
        assert correctness.metrics["attempted"] == correctness.metrics["correct"] == 4
        assert all(case["loaded"]["attempted"] == 1 for case in correctness.metrics["request_pack"]["cases"])

    run_virtual(monkeypatch, scenario())


def test_pack_quiet_budget_shortfall_prevents_acceptable_load_claim(monkeypatch):
    async def scenario():
        report = await runner.run_suite(_pack_config(max_requests=1))
        assert check(report, "load").status == "inconclusive"
        assert check(report, "load").metrics["highest_accepted"] == []
        assert not check(report, "correctness").metrics["request_pack"]["coverage_complete"]

    run_virtual(monkeypatch, scenario())


def test_unscored_pack_explains_disabled_scoring_without_claiming_unfinished_inference(monkeypatch):
    async def scenario():
        cases = _pack_config().request_pack.model_dump(mode="json")["cases"]
        for case in cases:
            case.update(scorer="none", expected=None)
        report = await runner.run_suite(_pack_config(checks=["correctness"], concurrency=1,
            request_pack={"version": 1, "cases": cases}, max_requests=4))
        result = check(report, "correctness")
        assert len(report.requests) == 4 and all(record.valid for record in report.requests)
        assert result.status == "inconclusive" and result.metrics["reason_code"] == "scoring_disabled"
        assert "scoring disabled" in result.summary and "configure an answer scorer" in result.summary
        assert_reasons(result, "scoring_disabled", sentence="Some request-pack cases have scoring disabled")
        assert "did not complete" not in result.summary and "raise max_requests" not in result.summary

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("scorer", ["exact", "none"])
def test_rare_case_missing_loaded_evidence_blocks_full_pack_claim(monkeypatch, scorer):
    async def scenario():
        cases = _pack_config().request_pack.model_dump(mode="json")["cases"]
        cases[0]["weight"], cases[1]["weight"] = 99, 1
        cases[1]["scorer"] = scorer
        if scorer == "none":
            cases[1]["expected"] = None
        report = await runner.run_suite(_pack_config(request_pack={"version": 1, "cases": cases}))
        group = load_group(report)
        assert group["case_coverage"]["beta"] == 0
        assert check(report, "load").status == "inconclusive"
        assert check(report, "load").metrics["highest_accepted"] == []
        if scorer == "exact":
            assert_reasons(check(report, "load"), "missing_case_coverage",
                           sentence="unfinished: saved questions lack scored responses.", count=1)

    run_virtual(monkeypatch, scenario())


def test_pack_load_missing_stream_gap_timing_stays_inconclusive(monkeypatch):
    async def scenario():
        report = await runner.run_suite(_pack_config(stream=False, criteria={"max_stream_pause_ms": 100}))
        assert check(report, "load").status == "inconclusive"
        assert load_group(report)["missing_timing"]

    run_virtual(monkeypatch, scenario())


def test_pack_config_is_frozen_before_progress_can_mutate_caller(monkeypatch):
    async def scenario():
        configured = _pack_config()

        def mutate(event):
            if event["event"] == "run_started":
                configured.request_pack.cases[0].expected = "mutated"
                configured.request_pack.cases[0].messages[0].content = "mutated"

        report = await runner.run_suite(configured, progress=mutate)
        assert report.manifest["config"]["request_pack"]["cases"][0]["expected"] == "alpha"
        assert all(record.score for record in report.requests)

    run_virtual(monkeypatch, scenario())


def test_pack_target_quotas_include_quiet_and_load_requests(monkeypatch):
    async def scenario():
        targets = [Target(name=name, model="local", url="http://localhost:1234") for name in ("one", "two")]
        report = await runner.run_suite(_pack_config(targets=targets, max_requests=8))
        for target in ("one", "two"):
            records = [r for r in report.requests if r.target == target]
            assert len(records) == 4
            assert sum(r.scenario == "pack_control" for r in records) == 2
            group = load_group(report, target)
            assert group["dispatched"] == group["not_offered"] == 2

    run_virtual(monkeypatch, scenario())


def judged_pack_config(**overrides):
    return _pack_config(**({
        "request_pack": {"version": 1, "cases": [
            {"fixture_id": "reference", "messages": [{"role": "user", "content": "Refund window?"}],
             "scorer": "judge", "expected": "Within 30 days."},
        ]},
        "judging": {"judges": [{"name": "reviewer", "url": "http://localhost:9999/v1", "model": "judge"}]},
    } | overrides))


def judge_summary(records, *, duration=0, stopped=None):
    scored = sum(record.score is not None for record in records)
    return {"eligible_requests": len(records), "scored_requests": scored,
            "passed_requests": sum(record.score is True for record in records),
            "failed_requests": sum(record.score is False for record in records),
            "inconclusive_requests": len(records) - scored,
            "judge_calls_total": len(records), "judge_calls_completed": scored,
            "judge_calls_errors": 0, "ties": 0, "duration_seconds": duration, "stop_reason": stopped}


def test_judging_waits_for_every_target_telemetry_and_monitor(client, monkeypatch):
    async def scenario():
        from giraffe import judging, telemetry

        closed_telemetry, monitor_done = set(), asyncio.Event()
        original_scrape, original_monitor = telemetry.scrape, runner._Run.monitor

        async def scrape(run, target, phase, **kwargs):
            result = await original_scrape(run, target, phase, **kwargs)
            if phase == "end":
                closed_telemetry.add(target.name)
            return result

        async def monitor(self, tasks):
            try:
                await original_monitor(self, tasks)
            finally:
                monitor_done.set()

        snapshots = []

        async def evaluate(config, records, specs, *, stop_event=None, progress=None):
            assert set(client.closed) == closed_telemetry == {"one", "two"}
            assert monitor_done.is_set() and client.active == 0
            snapshots.extend((r.id, r.dispatch_ms, r.completed_ms, r.elapsed_ms) for r in records)
            progress({"event": "judging_started", "judge_calls_total": len(records), "judge_calls_completed": 0})
            await asyncio.sleep(.12)
            for record in records:
                record.score = record.scenario == "pack_control"
            progress({"event": "judging_finished", "judge_calls_total": len(records),
                      "judge_calls_completed": len(records)})
            return judge_summary(records, duration=.12)

        monkeypatch.setattr(telemetry, "scrape", scrape)
        monkeypatch.setattr(runner._Run, "monitor", monitor)
        monkeypatch.setattr(judging, "judge_records", evaluate)
        events = []
        targets = [Target(name=name, model="local", url="http://localhost:1234") for name in ("one", "two")]
        report = await runner.run_suite(judged_pack_config(targets=targets, concurrency=8, overlap_models=True),
                                        progress=events.append)
        assert snapshots == [(r.id, r.dispatch_ms, r.completed_ms, r.elapsed_ms) for r in report.requests]
        assert len(report.requests) == report.observations["request_counts"]["budget_counted"] == 10
        assert report.observations["judging"]["duration_seconds"] == .12
        assert report.observations["generator_max_lag_ms"] < 100
        for target in ("one", "two"):
            result = check(report, "load", target)
            stage = load_group(report, target)
            assert result.status == "fail" and stage["status"] == "fail"
            assert stage["scored"] == 4
            assert stage["correct"] == 0
            assert stage["correct_work_per_second"] == 0 < stage["completed_requests_per_second"]
            assert check(report, "correctness", target).status == "fail"
        kinds = [event["event"] for event in events]
        assert max(i for i, kind in enumerate(kinds) if kind == "request_completed") < kinds.index("judging_started")
        assert kinds[-1] == "run_finished"

    run_virtual(monkeypatch, scenario(), exporter=True)


def test_missing_judgments_do_not_become_serving_errors(monkeypatch):
    async def scenario():
        from giraffe import judging

        async def evaluate(config, records, specs, **kwargs):
            return judge_summary(records, stopped="phase_deadline")

        monkeypatch.setattr(judging, "judge_records", evaluate)
        report = await runner.run_suite(judged_pack_config(checks=["load", "correctness", "serving"]))
        assert check(report, "serving").status == "pass"
        assert check(report, "correctness").status == "inconclusive"
        result = check(report, "load")
        assert result.status == "inconclusive" and result.metrics["highest_accepted"] == []
        assert load_group(report)["failed"] == load_group(report)["timed_out"] == 0
        assert load_group(report)["status"] == "inconclusive"
        assert report.abort_reason is None and all(record.valid for record in report.requests)

    run_virtual(monkeypatch, scenario())


def test_inference_deadline_does_not_skip_completed_answer_judging(monkeypatch):
    async def scenario():
        from giraffe import judging

        evaluated = []

        async def evaluate(config, records, specs, **kwargs):
            evaluated.extend(record for record in records if record.valid)
            for record in evaluated:
                record.score = True
            return judge_summary(evaluated)

        monkeypatch.setattr(judging, "judge_records", evaluate)
        report = await runner.run_suite(judged_pack_config(max_duration_seconds=.035))
        assert report.abort_reason == "maximum run duration reached"
        assert evaluated and all(record.score for record in evaluated)
        assert report.observations["judging"]["scored_requests"] == len(evaluated)

    run_virtual(monkeypatch, scenario())


def test_user_stop_during_inference_skips_judging(monkeypatch):
    async def scenario():
        from giraffe import judging

        async def forbidden(*args, **kwargs):
            pytest.fail("Explicitly stopped inference must not start evaluation")

        monkeypatch.setattr(judging, "judge_records", forbidden)
        stop = asyncio.Event()

        def progress(event):
            if event["event"] == "request_completed":
                stop.set()

        report = await runner.run_suite(judged_pack_config(), stop_event=stop, progress=progress)
        assert report.abort_reason == "cancelled by user"
        assert "judging" not in report.observations
        assert all(record.score is None for record in report.requests)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("external_cancel", [False, True])
def test_cancelling_evaluation_preserves_partial_report(monkeypatch, external_cancel):
    async def scenario():
        from giraffe import judging

        started, stopped = asyncio.Event(), asyncio.Event()

        async def evaluate(config, records, specs, *, stop_event=None, progress=None):
            records[0].score = True
            started.set()
            await stop_event.wait()
            stopped.set()
            return judge_summary(records, stopped="cancelled")

        monkeypatch.setattr(judging, "judge_records", evaluate)
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_suite(judged_pack_config(), stop_event=stop))
        await asyncio.wait_for(started.wait(), 1)
        if external_cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await asyncio.wait_for(task, 1)
            report = cancelled.value.giraffe_report
            assert task.cancelling() == 0
        else:
            stop.set()
            report = await asyncio.wait_for(task, 1)
        assert stopped.is_set()
        assert report.abort_reason == ("run cancelled" if external_cancel else "cancelled by user")
        assert report.observations["judging"]["scored_requests"] == 1
        assert report.observations["judging"]["inconclusive_requests"] == 4
        assert check(report, "correctness").status == "inconclusive"
        assert check(report, "load").metrics["highest_accepted"] == []

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("wrong_answers,expected_status", [(1, "inconclusive"), (3, "fail")])
def test_load_partial_judgments_use_scorable_denominator_despite_client_delay(
    monkeypatch, wrong_answers, expected_status,
):
    async def scenario():
        from giraffe import judging

        original = runner._Run.monitor

        async def saturated(self, tasks):
            self.max_lag_ms = 500
            self.timing_health.windows.append({"start_ms": 0, "end_ms": 10000, "lag_ms": 500})
            await original(self, tasks)

        async def evaluate(config, records, specs, **kwargs):
            loaded = [record for record in records if bool(record.load_point)]
            for record in records:
                if record.scenario == "pack_control":
                    record.score = True
            loaded[0].score = True
            for record in loaded[1:1 + wrong_answers]:
                record.score = False
            return judge_summary(records)

        monkeypatch.setattr(runner._Run, "monitor", saturated)
        monkeypatch.setattr(judging, "judge_records", evaluate)
        report = await runner.run_suite(judged_pack_config(
            rate=100, criteria={"max_completion_ms": 1, "min_correct_percent": 80},
            limits=Limits(latency_ms=1, min_correctness=.8, min_samples=2),
        ))
        result = check(report, "load")
        stage = load_group(report)
        assert stage["valid"] == 10 and stage["scored"] == 1 + wrong_answers
        assert stage["unattributed_timing_violations"] and stage["unscored"] == 9 - wrong_answers
        assert stage["status"] == result.status == "fail"
        assert result.metrics["highest_accepted"] == []

    run_virtual(monkeypatch, scenario())


def test_recursive_schema_does_not_abort_remaining_examples(monkeypatch, client):
    async def scenario():
        configured = config(checks=["correctness"], concurrency=1, limits=Limits(min_samples=2),
                            request_source="request_pack", request_pack={"version": 1, "cases": [
                                {"fixture_id": "a-recursive", "messages": [{"role": "user", "content": "Return JSON"}],
                                 "scorer": "json", "schema": {"$ref": "#"}},
                                {"fixture_id": "b-valid", "messages": [{"role": "user", "content": "Say Paris"}],
                                 "scorer": "exact", "expected": "Paris"},
                            ]})
        report = await runner.run_suite(configured)
        assert len(report.requests) == 4
        first, second = sorted((r for r in report.requests if r.scenario == "pack_control"),
                               key=lambda record: record.fixture_id)
        assert first.valid and first.output == "null" and first.score is None
        assert first.evaluation_error == "schema_recursion"
        assert second.score is True
        assert first.evaluation.messages == [{"role": "user", "content": "Return JSON"}]
        assert second.evaluation.expected == "Paris"
        assert check(report, "correctness").status == "inconclusive"
        assert report.abort_reason is None

    run_virtual(monkeypatch, scenario())


def test_live_request_events_keep_identity_and_exclude_response_bodies(monkeypatch, client):
    async def scenario():
        events = []
        result = await runner.run_suite(config(checks=["access", "correctness"]), progress=events.append)
        started = [event for event in events if event["event"] == "request_started"]
        completed = [event for event in events if event["event"] == "request_completed"]
        assert len(started) == len(completed) == len(result.requests)
        assert {event["request_slot"] for event in started} == set(range(len(started)))
        assert {event["request_slot"] for event in completed} == set(range(len(started)))
        assert {event["request"]["id"] for event in completed} == {r.id for r in result.requests}
        by_id = {record.id: record for record in result.requests}
        for event in completed:
            record = event["request"]
            assert record["elapsed_ms"] == by_id[record["id"]].elapsed_ms
            assert record["score"] == by_id[record["id"]].score
            assert record["sent"] is by_id[record["id"]].sent is True
            assert record["outcome"] == by_id[record["id"]].outcome
            assert not {"budget_used", "sent", "budget_exempt", "attempted", "dropped_offers"} & event.keys()
            assert set(record) == {"id", "target", "fixture_id", "scenario", "condition_id", "intentional", "status", "valid", "score", "sent", "outcome", "not_dispatched",
                    "request_timeout_seconds", "termination_reason", "termination_limit_seconds",
                    "elapsed_ms", "first_output_ms", "check_ids", "http_status", "started_at", "dispatch_ms",
                    "completed_ms", "timing_start_ms", "timing_schema", "first_token_ms", "first_reasoning_ms",
                    "last_output_ms", "stream", "stream_end_ms", "answer_reads", "answer_chunks", "answer_chars",
                    "first_read_answer_chars", "first_read_output_tokens", "last_read_output_tokens",
                    "read_output_tokens_source", "missing_reasons",
                                      "max_stream_gap_ms", "input_tokens", "output_tokens",
                    "completion_tokens", "reasoning_tokens", "cached_prompt_tokens", "finish_reason"}
            assert not {"output", "reasoning", "tool_calls", "assistant_message", "evaluation",
                        "logprob_evidence", "content_reads", "reasoning_reads", "output_events"} & record.keys()
            assert record["missing_reasons"] == by_id[record["id"]].missing_reasons == {"scheduled_ms": "not_scheduled"}
            assert all(not isinstance(value, (dict, list)) for key, value in record.items()
                       if key not in {"check_ids", "missing_reasons"})
            for field in ["dispatch_ms", "completed_ms", "timing_schema", "output_tokens", "first_token_ms"]:
                assert record[field] == getattr(by_id[record["id"]], field)
            assert event["request_counts"]["available"] is True
            counts = event["request_counts"]
            assert counts["budget_counted"] >= counts["sent"]
            assert counts["sent"] == counts["budget_counted"] - counts["budget_counted_unsent"]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("check_id,summary,options", [
    ("first_output", "Timing observed; no acceptance limit configured.", ["first_output_ms"]),
    ("generation", "Timing observed; no acceptance limit configured.",
     ["latency_ms", "stream_gap_ms", "min_output_tokens_per_second"]),
    ("recovery", "Recovery observed; no acceptance limit configured.",
     ["recovery_max_ratio", "first_output_ms", "latency_ms", "stream_gap_ms", "min_output_tokens_per_second"]),
])
def test_no_acceptance_limit_remedy_only_names_limits_the_check_reads(check_id, summary, options):
    import re
    from giraffe.models import CheckResult

    result = CheckResult(id=check_id, target="service", title=check_id,
                         status="inconclusive", summary=summary, metrics={"reason_code": "missing_acceptance_limit"})
    summary = runner._verdict_summary(result, config(), [], "Raise max_requests")
    assert set(re.findall(r"limits\.([a-z_]+)", summary)) == set(options)


@pytest.mark.parametrize("summary", [
    "GPU end scrape did not return fresh device samples; the observation window is incomplete.",
    "GPU device samples are stale or missing in the first or last successful scrape.",
    "GPU observations lack per-device coverage or freshness evidence.",
])
def test_gpu_remedy_uses_gpu_check_identity_instead_of_summary_words(summary):
    from giraffe.models import CheckResult

    result = CheckResult(id="gpu", target="service", title="GPU", status="inconclusive", summary=summary)
    guidance = runner._verdict_summary(result, config(), [], "Raise max_requests")
    assert "GPU metrics exporter" in guidance
    assert "fresh per-device samples" in guidance
    assert "complete scored answers" not in guidance


def test_timing_client_delay_remedy_uses_quality_instead_of_summary_wording():
    from giraffe.models import CheckResult

    result = CheckResult(id="generation", target="service", title="Generation", status="inconclusive",
                         summary="Timing attribution is uncertain.",
                         metrics={"reason_code": "client_delayed", "timing_quality": {"status": "client_delayed"}})
    summary = runner._verdict_summary(result, config(), [], "Raise max_requests")
    assert "idle load-generator" in summary
    assert "enable streaming" not in summary


@pytest.mark.parametrize("reason,remedy", [
    ("missing_acceptance_limit", "set limits.latency_ms"),
    ("insufficient_timing_samples", "set samples (or --samples)"),
])
def test_timing_remedy_uses_reason_code_with_reworded_summary(reason, remedy):
    from giraffe.models import CheckResult

    result = CheckResult(id="generation", target="service", title="Generation", status="inconclusive",
                         summary="Streaming evidence is inconclusive.", metrics={"reason_code": reason,
                                  "timing_quality": {"status": "client_delayed"}})
    assert remedy in runner._verdict_summary(result, config(), [], "Raise max_requests")


def test_disconnected_sustained_endpoint_aborts_and_keeps_partial_evidence(client, monkeypatch):
    async def scenario():
        original = client.execute

        async def silent(self, spec, **kwargs):
            record = await original(self, spec, **kwargs)
            if spec.scenario == "sustained":
                record.status, record.valid = "failed", False
                record.http_status, record.output, record.chunks = None, "", 0
                record.error, record.error_code, record.exception_class = (
                    "request failed (ConnectError)", "request_failed", "ConnectError")
            return record

        monkeypatch.setattr(client, "execute", silent)
        events = []
        settings = config(checks=["recovery", "sessions"], sustained_seconds=1, max_requests=500,
                          stop_after_errors=500, unresponsive_after_failures=3, unresponsive_for_seconds=.03)
        report = await runner.run_suite(settings, progress=events.append)
        assert report.observations["inference_duration_seconds"] < .3
        assert report.abort_reason.startswith("Endpoint service unresponsive:")
        assert any(r.valid for r in report.requests)
        assert any(r.status == "failed" for r in report.requests)
        assert check(report, "sessions").status != "pass"
        assert any(e.get("abort_reason") == report.abort_reason for e in events)

    run_virtual(monkeypatch, scenario())


def test_run_deadline_during_readiness_is_reported_before_monitor_tick(client, monkeypatch):
    async def scenario():
        async def restart(run, target):
            run.observations[target.name]["restart"] = {
                "status": "hook_completed", "started_monotonic": clock.monotonic()}
            return True

        async def not_ready(self, deadline):
            await asyncio.sleep(1)
            return False

        monkeypatch.setattr(runner, "_restart", restart)
        monkeypatch.setattr(client, "ready", not_ready)
        report = await runner.run_suite(config(max_duration_seconds=.02, restart_target="service"))
        assert report.abort_reason == "maximum run duration reached"
        assert not report.requests
        assert check(report, "serving").status != "pass"

    run_virtual(monkeypatch, scenario())


def mock_inference_transport(monkeypatch, handler):
    import httpx
    from giraffe.client import LLMClient

    actual_client = httpx.AsyncClient
    monkeypatch.setattr(runner, "LLMClient", LLMClient)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: actual_client(
        **kwargs, transport=httpx.MockTransport(handler)))


def endpoint_answer(request):
    import httpx
    from tests.fake_endpoint import FakeEndpoint

    payload = json.loads(request.content)
    answer = FakeEndpoint._answer("\n".join(m.get("content") or "" for m in payload["messages"]))
    return httpx.Response(200, json={"choices": [{"message": {"content": answer},
        "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 2}})


def test_sustained_rate_limits_keep_cooldown_and_allow_recovery_probes(monkeypatch):
    import httpx
    from tests.virtual_clock import run_virtual

    phase = None
    sustained_dispatches = []

    def progress(event):
        nonlocal phase
        if event["event"] == "scenario_started":
            phase = event["scenario"]

    async def handler(request):
        if request.method != "POST":
            return httpx.Response(404)
        if phase == "sustained":
            sustained_dispatches.append(asyncio.get_running_loop().time())
            if len(sustained_dispatches) <= 2:
                return httpx.Response(429, headers={"Retry-After": "0.01"})
            await asyncio.sleep(.01)
        return endpoint_answer(request)

    mock_inference_transport(monkeypatch, handler)

    async def scenario():
        report = await runner.run_suite(config(checks=["recovery"], concurrency=1, stream=False,
            sustained_seconds=.05, stop_after_errors=2), progress=progress)

        assert report.abort_reason is None
        assert [r.http_status for r in report.requests if r.scenario == "sustained"][:2] == [429, 429]
        assert sustained_dispatches[1] - sustained_dispatches[0] == pytest.approx(.01)
        assert sustained_dispatches[2] - sustained_dispatches[1] == pytest.approx(.01)
        assert [r.status for r in report.requests if r.scenario == "recovery"] == ["completed", "completed"]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("fault", ["refused", "reset", "silent"])
def test_endpoint_outage_through_transport_stops_and_saves_records(monkeypatch, tmp_path, fault):
    async def scenario():
        import httpx
        from giraffe.reporting import write_report

        calls, active = 0, 0

        async def handler(request):
            nonlocal calls, active
            calls += 1
            if calls <= 2:
                return endpoint_answer(request)
            active += 1
            try:
                if fault == "silent":
                    await asyncio.sleep(1)
                else:
                    await asyncio.sleep(.008)
                    raise (httpx.ConnectError("refused") if fault == "refused" else httpx.ReadError("reset"))
            finally:
                active -= 1

        mock_inference_transport(monkeypatch, handler)
        events = []
        report = await runner.run_suite(config(checks=["serving", "sessions"], samples=50,
            max_requests=500, stop_after_errors=500, stream=False, request_timeout_seconds=.015,
            unresponsive_after_failures=3, unresponsive_for_seconds=.025), progress=events.append)
        assert report.observations["inference_duration_seconds"] < .5
        assert active == 0
        assert report.abort_reason.startswith("Endpoint service unresponsive:")
        assert report.overall != "pass" and check(report, "sessions").status != "pass"
        assert sum(r.valid for r in report.requests) == 2
        failures = [r for r in report.requests if r.status in {"timeout", "failed"}]
        assert len(failures) >= 3 and all(r.score is None and r.error for r in failures)
        assert any(e["event"] == "run_stopping" and e["abort_reason"] == report.abort_reason for e in events)
        json_path = write_report(report, tmp_path)
        saved = json.loads(json_path.read_text())
        assert saved["abort_reason"] == report.abort_reason
        assert len(saved["requests"]) == len(report.requests)
        assert saved["observations"]["targets"]["service"]["endpoint_health"]["consecutive_failures"] >= 3

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("failures,quiet_seconds,slow", [(1, .005, 0), (2, .005, 0), (3, 1, 0), (0, .005, .03)])
def test_transient_failures_short_burst_and_slow_request_do_not_abort(monkeypatch, failures, quiet_seconds, slow):
    async def scenario():
        import httpx

        calls = 0

        async def handler(request):
            nonlocal calls
            calls += 1
            if 2 <= calls < failures + 2:
                await asyncio.sleep(.006)
                raise httpx.ConnectError("transient")
            if calls == 2 and slow:
                await asyncio.sleep(slow)
            return endpoint_answer(request)

        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(config(samples=6, stream=False, stop_after_errors=500,
            unresponsive_after_failures=3, unresponsive_for_seconds=quiet_seconds))
        assert report.abort_reason is None
        assert len(report.requests) == 7 and report.requests[-1].valid
        assert report.observations["targets"]["service"]["endpoint_health"]["consecutive_failures"] == 0

    run_virtual(monkeypatch, scenario())


def test_http_error_responses_reset_unresponsiveness(monkeypatch):
    async def scenario():
        import httpx

        async def handler(request):
            await asyncio.sleep(.006)
            return httpx.Response(503, json={"error": "busy"})

        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(config(samples=5, stream=False, stop_after_errors=500,
            unresponsive_after_failures=1, unresponsive_for_seconds=.001))
        assert report.abort_reason is None
        assert len(report.requests) == 6 and all(r.http_status == 503 for r in report.requests)
        assert report.observations["targets"]["service"]["endpoint_health"]["consecutive_failures"] == 0

    run_virtual(monkeypatch, scenario())


def test_silence_policy_cancels_capacity_drain_even_after_offer_budget_is_full(monkeypatch):
    async def scenario():
        import httpx

        calls, active = 0, 0

        async def handler(request):
            nonlocal calls, active
            calls += 1
            active += 1
            try:
                if calls <= 2:
                    await asyncio.sleep(.001)
                    raise httpx.ConnectError("down")
                await asyncio.sleep(1)
            finally:
                active -= 1

        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(load_config(max_requests=8, rate=500,
            request_source="request_pack", request_pack={"version": 1, "cases": [{"fixture_id": "one",
                "messages": [{"role": "user", "content": "42"}], "scorer": "exact", "expected": "42"}]},
            unresponsive_after_failures=2, unresponsive_for_seconds=.025))
        assert report.observations["inference_duration_seconds"] < .5
        assert active == 0 and report.abort_reason.startswith("Endpoint service unresponsive:")
        assert any(r.status == "cancelled" for r in report.requests)
        assert all(r.score is None for r in report.requests)
        assert check(report, "load").status != "pass"
        stage = load_point(report)
        assert stage["status"] != "pass"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("intent", ["deadline_probe", "phase_deadline", "cancel_ms", "cancel_chunks", "user_stop"])
def test_intentional_no_response_timeouts_do_not_trigger_watchdog(client, monkeypatch, intent):
    async def scenario():
        from giraffe.models import RequestSpec

        async def silent(self, spec, **kwargs):
            await asyncio.sleep(.005)
            return RequestRecord(id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
                scenario=spec.scenario, check_ids=spec.check_ids, started_at="now", status="timeout",
                error="request deadline exceeded")

        monkeypatch.setattr(client, "execute", silent)
        settings = config(stop_after_errors=500, unresponsive_after_failures=1, unresponsive_for_seconds=.001)
        state = runner._Run(settings, None, None)
        target = settings.targets[0]
        spec = RequestSpec(fixture_id="intent", scenario="client_deadline", check_ids=["cancellation"],
            messages=[{"role": "user", "content": "hello"}],
            **({"cancel_after_ms": 1} if intent == "cancel_ms" else
               {"cancel_after_chunks": 2} if intent == "cancel_chunks" else {}))
        arguments = ({"timeout_override": .02} if intent == "deadline_probe" else
                     {"deadline_override": clock.monotonic() + .02} if intent == "phase_deadline" else {})
        if intent == "user_stop":
            async def stopped(self, spec, **kwargs):
                state.stop.set()
                return await silent(self, spec, **kwargs)
            monkeypatch.setattr(client, "execute", stopped)
        async with client(target, settings) as transport:
            record = await state.request(target, transport, spec, **arguments)
        assert record is not None
        assert state.endpoint_health[target.name]["consecutive_failures"] == 0
        assert not state.reason or "unresponsive" not in state.reason

    run_virtual(monkeypatch, scenario())


def test_endpoint_health_is_per_target_and_starts_at_first_attempt(monkeypatch):
    async def scenario():
        targets = [Target(name=name, model="test", url="http://localhost") for name in ("silent", "active")]
        state = runner._Run(config(targets=targets, unresponsive_after_failures=2,
                                   unresponsive_for_seconds=.005), None, None)
        await asyncio.sleep(.01)
        state.endpoint_attempt("silent")
        state.endpoint_failure("silent", "first")
        state.endpoint_failure("silent", "second")
        assert state.stop_reason() is None
        state.endpoint_response("active")
        await asyncio.sleep(.01)
        assert state.stop_reason("silent").startswith("Endpoint silent unresponsive:")
        assert state.stop_reason() is None

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("preparation_delay", [0, .06])
@pytest.mark.parametrize("scoring_delay", [0, .28])
@pytest.mark.parametrize("phase,settings", [
    ("initial", {}), ("warm", {}), ("context", {"checks": ["context"]}),
    ("session_", {"checks": ["sessions"], "context_limit": 4096}),
    ("load_primary_", {"checks": ["load"], "load_test": {
        "workloads": {"combinations": {"selected": ["short_short"]}},
        "patterns": {"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [100]},
        "schedule": {"duration_seconds": 1}}}),
])
def test_run_deadline_bounds_each_target_traffic_phase(
    client, monkeypatch, phase, settings, scoring_delay, preparation_delay,
):
    from tests.virtual_clock import run_virtual

    original = client.execute
    entered, cancelled, observed = [], [], {}
    original_init, original_emit = runner._Run.__init__, runner._Run.emit

    def prepare_phase(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        observed["run"] = self
        # Phase cancellation needs a live phase, independently of preparation speed.
        # Global deadline expiry before traffic is covered separately below.
        self.deadline = float("inf")
        # Synchronous preparation work: the loop is blocked while virtual time passes.
        asyncio.get_running_loop().now += preparation_delay

    def arm_phase_deadline(self, event, target="", scenario="", **extra):
        if event == "request_started" and scenario.startswith(phase) and "armed_at" not in observed:
            observed["armed_at"] = clock.monotonic()
            self.deadline = observed["armed_at"] + self.config.max_duration_seconds
        return original_emit(self, event, target, scenario, **extra)

    monkeypatch.setattr(runner._Run, "__init__", prepare_phase)
    monkeypatch.setattr(runner._Run, "emit", arm_phase_deadline)

    async def slow_phase(self, spec, **kwargs):
        if spec.scenario.startswith(phase):
            entered.append(spec.scenario)
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                cancelled.append(spec.scenario)
                raise
        return await original(self, spec, **kwargs)

    original_checks = runner._checks

    def delayed_scoring(state, target):
        assert not any(state.active.values())
        asyncio.get_running_loop().now += scoring_delay  # Synchronous scoring work.
        return original_checks(state, target)

    monkeypatch.setattr(runner, "_checks", delayed_scoring)
    monkeypatch.setattr(client, "execute", slow_phase)
    report = run_virtual(monkeypatch, asyncio.wait_for(
        runner.run_suite(config(max_duration_seconds=.045, **settings)), 2))
    assert entered, [r.scenario for r in report.requests]
    assert sorted(cancelled) == sorted(entered)
    state = observed["run"]
    assert state.deadline - observed["armed_at"] == pytest.approx(.045)
    # Keep the phase's original bound, excluding preparation and later scoring.
    inference_finished_at = state.start + report.observations["inference_duration_seconds"]
    # Virtual time: inference ends exactly at the phase deadline; the load phase
    # notices it on its next 50 ms poll.
    expected = .05 if phase == "load_primary_" else .045
    assert inference_finished_at - observed["armed_at"] == pytest.approx(expected)
    assert not any(state.active.values()) and client.active == 0
    assert all(task.done() for task in state.target_tasks.values())
    assert client.closed == ["service"]
    assert report.abort_reason == "maximum run duration reached"
    interrupted = [r for r in report.requests if r.scenario in entered]
    assert interrupted and all(r.status == "cancelled" and r.score is None for r in interrupted)
    assert report.overall != "pass"


async def test_run_deadline_expiring_during_preparation_starts_no_traffic(client, monkeypatch):
    original = runner.builtin_fixtures
    prepared = False

    def slow_preparation(*args, **kwargs):
        nonlocal prepared
        if not prepared:
            prepared = True
            time.sleep(.06)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "builtin_fixtures", slow_preparation)
    report = await runner.run_suite(config(checks=["context"], max_duration_seconds=.045))
    assert prepared and not report.requests and not client.scenarios
    assert report.abort_reason == "maximum run duration reached"
    assert report.limits_reached == ["max_duration_seconds"]
    assert report.overall != "pass" and client.active == 0


def test_slot_wait_is_bounded_by_run_deadline_without_monitor(client, monkeypatch):
    from tests.virtual_clock import run_virtual

    async def scenario():
        from giraffe.models import RequestSpec

        settings = config(concurrency=1, max_duration_seconds=.01)
        state = runner._Run(settings, None, None)
        assert state.try_acquire_slot()
        spec = RequestSpec(fixture_id="queued", scenario="warm", check_ids=["serving"], messages=[])
        async with client(settings.targets[0], settings) as transport:
            record = await asyncio.wait_for(state.request(settings.targets[0], transport, spec), .1)
        assert record is None and state.stop_reason() == "maximum run duration reached"
        assert "serving" in state.unfinished["service"]

    run_virtual(monkeypatch, scenario())


def test_slow_cold_start_does_not_consume_watchdog_window(monkeypatch):
    async def scenario():
        import httpx

        polls = 0

        async def restart(run, target):
            run.observations[target.name]["restart"] = {
                "status": "hook_completed", "started_monotonic": clock.monotonic()}
            return True

        async def handler(request):
            nonlocal polls
            if request.method == "GET":
                polls += 1
                if polls < 3:
                    raise httpx.ConnectError("model is still loading")
                return httpx.Response(200)
            return endpoint_answer(request)

        monkeypatch.setattr(runner, "_restart", restart)
        mock_inference_transport(monkeypatch, handler)
        events = []
        report = await runner.run_suite(config(restart_target="service", stream=False,
            readiness_timeout_seconds=1, unresponsive_after_failures=1,
            unresponsive_for_seconds=.02), progress=events.append)
        assert polls == 3 and report.abort_reason is None
        assert check(report, "serving").status == "pass"
        health = report.observations["targets"]["service"]["endpoint_health"]
        assert health["first_attempt_seconds"] >= .3
        assert health["consecutive_failures"] == 0
        assert not any(e["event"] in {"target_stopping", "run_stopping"} for e in events)

    run_virtual(monkeypatch, scenario())


@pytest.mark.realtime(reason="real restart subprocess; virtual time would freeze while it runs")
async def test_run_deadline_terminates_restart_hook():
    import sys

    target = Target(name="service", model="test", url="http://localhost",
        restart_command=[sys.executable, "-c", "import time; time.sleep(2)"])
    report = await runner.run_suite(config(targets=[target], restart_target="service", max_duration_seconds=.03))
    # Hang guard only: well under the hook's 2 s sleep, so it still proves termination,
    # and 50x the .03 s deadline so runner loop stalls cannot trip it.
    assert report.observations["inference_duration_seconds"] < 1.5
    assert report.abort_reason == "maximum run duration reached"
    assert not report.requests


def test_monitor_abort_during_target_cleanup_keeps_duration_reason(monkeypatch):
    async def scenario():
        async def metrics(run, target, phase):
            if phase == "end":
                await asyncio.sleep(1)

        monkeypatch.setattr(runner, "_metrics", metrics)
        report = await runner.run_suite(config(checks=["gpu"], max_duration_seconds=.02))
        assert report.abort_reason == "maximum run duration reached"

    run_virtual(monkeypatch, scenario())


def test_repeated_sse_headers_without_body_abort_hung_engine(monkeypatch):
    async def scenario():
        import httpx
        from tests.test_client import Chunks

        streams = []

        def handler(request):
            stream = Chunks([1.0])
            streams.append(stream)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(config(samples=50, max_requests=100, stop_after_errors=100,
            request_timeout_seconds=.015, unresponsive_after_failures=3, unresponsive_for_seconds=.025))
        assert report.observations["inference_duration_seconds"] < .5
        assert report.abort_reason and "unresponsive" in report.abort_reason
        assert len(report.requests) >= 3
        assert all(r.http_status == 200 and r.status == "timeout" and r.score is None for r in report.requests)
        assert all(stream.closed for stream in streams)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("overlap", [False, True])
def test_silent_target_stops_independently_and_healthy_target_finishes(monkeypatch, tmp_path, overlap):
    import httpx
    from giraffe.reporting import write_report
    from tests.test_client import Chunks
    from tests.virtual_clock import run_virtual

    streams = []

    async def handler(request):
        if request.url.host == "silent":
            stream = Chunks([1.0])
            streams.append(stream)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
        await asyncio.sleep(.01)
        return endpoint_answer(request)

    mock_inference_transport(monkeypatch, handler)
    targets = [Target(name=name, model="test", url="http://" + name) for name in ("silent", "healthy")]
    events = []

    async def scenario():
        report = await runner.run_suite(config(targets=targets, overlap_models=overlap, stream=False,
            checks=["serving"], samples=8, stop_after_errors=100, request_timeout_seconds=.025,
            unresponsive_after_failures=2, unresponsive_for_seconds=.03), progress=events.append)
        assert report.abort_reason is None
        assert report.overall != "pass"
        assert check(report, "serving", "silent").status != "pass"
        assert check(report, "serving", "healthy").status == "pass"
        assert len([r for r in report.requests if r.target == "healthy"]) == 9
        assert all(stream.closed for stream in streams)
        reasons = report.observations["target_abort_reasons"]
        assert list(reasons) == ["silent"] and "unresponsive" in reasons["silent"]
        assert any(e["event"] == "target_stopping" and e["target"] == "silent"
                   and e["abort_reason"] == reasons["silent"] for e in events)
        assert not any(e["event"] == "run_stopping" for e in events)
        json_path = write_report(report, tmp_path)
        assert json.loads(json_path.read_text())["observations"]["target_abort_reasons"] == reasons

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("scenario", ["load_primary_combinations_short_short_constant_r1", "sustained", "context", "context_calibration"])
@pytest.mark.parametrize("fault", ["timeout", "connect"])
async def test_stress_watchdog_counts_connection_failures_but_not_overload_timeouts(client, monkeypatch, scenario, fault):
    from giraffe.models import RequestSpec

    async def unavailable(self, spec, **kwargs):
        await asyncio.sleep(.003)
        return RequestRecord(id=uuid.uuid4().hex, target=self.target.name, fixture_id=spec.fixture_id,
            scenario=spec.scenario, check_ids=spec.check_ids, started_at="now",
            status="timeout" if fault == "timeout" else "failed",
            error="request deadline exceeded" if fault == "timeout" else "request failed (ConnectError)",
            error_code="request_deadline" if fault == "timeout" else "request_failed",
            exception_class=None if fault == "timeout" else "ConnectError")

    monkeypatch.setattr(client, "execute", unavailable)
    settings = config(stop_after_errors=100, unresponsive_after_failures=2, unresponsive_for_seconds=.001)
    state = runner._Run(settings, None, None)
    spec = RequestSpec(fixture_id="stress", scenario=scenario, check_ids=[], messages=[])
    async with client(settings.targets[0], settings) as transport:
        for _ in range(4):
            await state.request(settings.targets[0], transport, spec)
    reason = state.stop_reason("service")
    if fault == "timeout":
        assert reason is None and len(state.records) == 4
    else:
        assert "unresponsive" in reason and len(state.records) == 2


@pytest.mark.parametrize("disabled", [0, None])
def test_watchdog_can_be_disabled(monkeypatch, disabled):
    async def scenario():
        import httpx

        def handler(request):
            raise httpx.ConnectError("offline")

        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(config(samples=6, stop_after_errors=100,
            unresponsive_after_failures=disabled, unresponsive_for_seconds=.001))
        assert len(report.requests) == 7 and report.abort_reason is None
        assert not report.observations["target_abort_reasons"]

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("overlap", [False, True])
def test_target_outage_cancels_only_its_capacity_requests(monkeypatch, overlap):
    import httpx
    from tests.test_client import Chunks
    from tests.virtual_clock import run_virtual

    silent_calls, healthy_calls, streams = 0, 0, []

    async def handler(request):
        nonlocal silent_calls, healthy_calls
        if request.url.host == "silent":
            silent_calls += 1
            if silent_calls <= 2:
                await asyncio.sleep(.001)
                raise httpx.ConnectError("offline")
            stream = Chunks([1.0])
            streams.append(stream)
            return httpx.Response(200, stream=stream)
        healthy_calls += 1
        await asyncio.sleep(.005)
        return endpoint_answer(request)

    mock_inference_transport(monkeypatch, handler)
    targets = [Target(name=name, model="test", url="http://" + name) for name in ("silent", "healthy")]

    async def scenario():
        report = await runner.run_suite(load_config(targets=targets, overlap_models=overlap, stream=False,
            concurrency=4, max_requests=100, stop_after_errors=100, rate=100, duration=.15,
            request_source="request_pack", request_pack={"version": 1, "cases": [{"fixture_id": "one",
                "messages": [{"role": "user", "content": "42"}], "scorer": "exact", "expected": "42"}]},
            unresponsive_after_failures=2, unresponsive_for_seconds=.04))
        assert report.abort_reason is None and list(report.observations["target_abort_reasons"]) == ["silent"]
        assert streams and all(stream.closed for stream in streams)
        interrupted = [r for r in report.requests if r.target == "silent" and r.status == "cancelled"]
        assert interrupted and all(r.score is None and "unresponsive" in r.error for r in interrupted)
        healthy = [r for r in report.requests if r.target == "healthy"]
        assert healthy_calls == len(healthy) == 15
        assert all(r.status == "completed" and r.valid for r in healthy)
        assert report.observations["targets"]["healthy"]["endpoint_health"]["abort_reason"] is None

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("overlap", [False, True])
def test_run_reason_is_set_once_every_target_is_unresponsive(monkeypatch, overlap):
    async def scenario():
        import httpx

        async def handler(request):
            await asyncio.sleep(.006)
            raise httpx.ConnectError("offline")

        mock_inference_transport(monkeypatch, handler)
        targets = [Target(name=name, model="test", url="http://" + name) for name in ("first", "second")]
        report = await runner.run_suite(config(targets=targets, overlap_models=overlap,
            unresponsive_after_failures=1, unresponsive_for_seconds=.001))
        assert set(report.observations["target_abort_reasons"]) == {"first", "second"}
        assert "Endpoint first unresponsive" in report.abort_reason
        assert "Endpoint second unresponsive" in report.abort_reason
        assert report.overall != "pass"

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("stream", [False, True])
def test_serving_transport_diagnostics_do_not_classify_requests_as_workloads(monkeypatch, tmp_path, stream):
    async def scenario():
        import httpx
        from giraffe.reporting import write_report
        from tests.test_client import Chunks, event

        def handler(request):
            response = endpoint_answer(request)
            if not stream:
                return response
            answer = response.json()["choices"][0]["message"]["content"]
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                stream=Chunks([event(answer, finish="stop"), b"data: [DONE]\n\n"]))

        mock_inference_transport(monkeypatch, handler)
        report = await runner.run_suite(config(checks=["serving"], stream=stream,
            prefix={}, load_test={}, sessions={}, consistency={}, tool_calling=True))
        assert {r.scenario for r in report.requests} == {"initial", "warm"}
        assert all(r.valid for r in report.requests)
        assert not any(r.workload for r in report.requests)
        assert all(r.response_body_bytes > 0 for r in report.requests)
        json_path = write_report(report, tmp_path)
        saved = json.loads(json_path.read_text())["requests"]
        assert all(not r["workload"] and r["response_body_bytes"] > 0 for r in saved)

    run_virtual(monkeypatch, scenario())


def test_dropped_offer_progress_survives_traffic_into_judging(client, monkeypatch):
    async def scenario():
        from giraffe import judging, load_test

        client.delay = .03
        schedule = [{"offset_seconds": offset, "shape": "short_short", "origin": "constant", "burst_index": None} for offset in [0, .001, .002]]
        monkeypatch.setattr(load_test, "planned_arrivals", lambda *_: (schedule, False))

        async def evaluate(config, records, specs, *, stop_event=None, progress=None):
            progress({"event": "judging_started", "judge_calls_total": len(records)})
            for record in records:
                record.score = True
            progress({"event": "judging_finished", "judge_calls_completed": len(records)})
            return judge_summary(records)

        monkeypatch.setattr(judging, "judge_records", evaluate)
        events = []
        result = await runner.run_suite(judged_pack_config(
            concurrency=1, rate=100, duration=.04,
        ), progress=events.append)
        stage = load_group(result)
        assert stage["local_drops"] == 2
        dropped = [event for event in events if event["event"] == "offer_dropped"]
        assert len(dropped) == 2
        assert [event["request_counts"]["budget_counted_unsent"] for event in dropped] == [1, 2]
        assert all(event["target"] == "service" and event["scenario"] == load_point(result)["id"]
                   for event in dropped)
        after_traffic = [event for event in events if event["event"] in {
            "judging_started", "judging_finished", "run_finished",
        }]
        assert len(after_traffic) == 3
        for event in after_traffic:
            counts = event["request_counts"]
            assert counts["available"] is True
            assert counts["budget_counted_unsent"] == 2
            assert counts["budget_counted"] - counts["sent"] == 2
            assert counts["sent"] == event["completed"] == len(result.requests)
            assert not {"attempted", "dropped_offers"} & event.keys()

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize('wrong_answer,expected', [(False, 'inconclusive'), (True, 'fail')])
def test_final_load_client_delay_qualifies_timing_but_preserves_known_answer_failure(client, monkeypatch, wrong_answer, expected):
    async def scenario():
        original_execute, original_monitor = client.execute, runner._Run.monitor

        async def response(self, spec, **kwargs):
            record = await original_execute(self, spec, **kwargs)
            if wrong_answer and (spec.load_point or {}).get('point_id'):
                record.output = 'known wrong answer'
            return record

        async def delayed(self, tasks):
            self.max_lag_ms = 500
            self.timing_health.windows.append({'start_ms': 0, 'end_ms': 10000, 'lag_ms': 500})
            await original_monitor(self, tasks)

        monkeypatch.setattr(client, 'execute', response)
        monkeypatch.setattr(runner._Run, 'monitor', delayed)
        report = await runner.run_suite(load_config(criteria={'max_completion_ms': 1}))
        group = load_group(report)
        assert group['unattributed_timing_violations']
        assert group['timing_violations'] == []
        assert group['status'] == check(report, 'load').status == expected
        assert check(report, 'load').metrics['highest_accepted'] == []

    run_virtual(monkeypatch, scenario())


def test_measure_only_load_keeps_detail_out_of_concise_stop_summary(monkeypatch):
    async def scenario():
        cases = _pack_config().request_pack.model_dump(mode="json")["cases"]
        for case in cases:
            case.update(scorer="none", expected=None)
        value = await runner.run_suite(_pack_config(checks=["load"], concurrency=1, duration=1,
            request_pack={"version": 1, "cases": cases}, max_requests=6,
            criteria={"max_first_answer_ms": None, "max_completion_ms": None, "min_correct_percent": 0}))
        result = check(value, "load")
        assert result.status == "inconclusive"
        assert load_group(value)["scored"] == 0 and load_group(value)["valid"] > 0
        assert "request budget" in result.summary.lower()
        assert "--max-requests" in result.summary
        assert "max_first_answer_ms" in result.summary and "max_completion_ms" in result.summary
        assert "unscored" in result.summary
        assert len(result.summary.split(". ")) <= 2
        assert load_group(value)["unscored"] > 0
        assert result.metrics["points"][0]["reason_code"] == "budget_limited"

    run_virtual(monkeypatch, scenario())


def _timed(fixture, start, *, score, stream=True, target="service", first=1, end=100, lifetime=True):
    return RequestRecord(id=uuid.uuid4().hex, target=target, fixture_id=fixture, scenario="known_answer",
                         check_ids=["correctness"], started_at="now", status="completed", valid=True, score=score,
                         stream=stream, timing_start_ms=start, first_output_ms=first, stream_end_ms=end,
                         dispatch_ms=start if lifetime else None, completed_ms=start + end if lifetime else None)


class _NoDelays:
    timing_health = None


def test_concurrency_attribution_compares_overlapping_misses_with_solo_runs_of_the_same_fixture():
    # arithmetic and extraction failed only while overlapping each other; classification failed alone.
    records = [_timed("arithmetic", 0, score=False), _timed("extraction", 10, score=False),
               _timed("classification", 500, score=False)]
    metrics = {}
    detail = runner._concurrency_role(_NoDelays(), metrics, records, [], records)
    assert metrics["concurrency_role"] == "untested"
    assert "not the cause" not in detail
    assert "arithmetic, extraction" in detail and "classification" not in detail


def test_concurrency_attribution_needs_evidenced_solo_runs():
    # Each fixture's other run has no dispatch-to-completion timing: missing lifetime evidence is not "ran alone".
    records = [_timed("a", 0, score=False), _timed("b", 10, score=False),
               _timed("a", 500, score=False, stream=False, lifetime=False),
               _timed("b", 900, score=True, stream=False, lifetime=False)]
    metrics = {}
    detail = runner._concurrency_role(_NoDelays(), metrics, records, [], records)
    assert metrics["concurrency_role"] == "untested" and "a, b" in detail


def test_concurrency_attribution_needs_the_whole_request_lifetime_alone():
    # Dispatched together at 4 ms; classification finished at 8 ms, extraction's first output came at 16 ms.
    # Output windows never meet, yet extraction was in flight alongside classification: not a solo control.
    records = [_timed("arithmetic", 0, score=False, end=3), _timed("arithmetic", 0, score=False, end=3),
               _timed("extraction", 4, score=False, first=12, end=20), _timed("classification", 4, score=True, end=4),
               _timed("extraction", 30, score=False, end=3), _timed("extraction", 30, score=False, end=3)]
    metrics = {}
    detail = runner._concurrency_role(_NoDelays(), metrics, records, [], records)
    assert "not the cause" not in detail
    from giraffe.overlap import solo_flags
    assert solo_flags(records, records)[id(records[2])] is False
    assert solo_flags(records, records)[id(records[3])] is False


def test_concurrency_attribution_names_each_fixture_by_its_own_evidence():
    records = [_timed("a", 0, score=False), _timed("b", 10, score=False), _timed("c", 20, score=False),
               _timed("a", 500, score=False), _timed("b", 900, score=True)]
    metrics = {}
    detail = runner._concurrency_role(_NoDelays(), metrics, records, [], records)
    assert metrics["concurrency_role"] == "suspected"
    lines = detail.split("\n")
    assert any(line.startswith("Right when sent alone") and line.endswith(": b.") for line in lines)
    assert any("never sent alone" in line and ": c;" in line for line in lines)
    assert any("also wrong when sent alone, so concurrency is not the cause: a." in line for line in lines)


def test_concurrency_attribution_computes_overlap_once_per_target(monkeypatch):
    from giraffe import overlap

    calls = 0
    original = overlap.output_window

    def counted(record):
        nonlocal calls
        calls += 1
        return original(record)

    monkeypatch.setattr(overlap, "output_window", counted)
    records = [_timed(f"f{i % 50}", i * 50, score=i % 3 == 0) for i in range(800)]
    runner._concurrency_role(_NoDelays(), {}, records, [], records)
    assert calls <= 3 * len(records)  # near-linear: never one sweep over every record per answer


def test_load_run_fingerprint_follows_its_custom_fixture_file(monkeypatch, tmp_path):
    from giraffe.reporting import _settings_reasons

    path = tmp_path / "fixtures.json"
    entry = {"fixture_id": "inject", "scorer": "contains", "expected": "Bonjour",
             "messages": [{"role": "user", "content": "Say hello in French."}]}

    async def run(forbidden):
        path.write_text(json.dumps([entry | ({"must_not_contain": forbidden} if forbidden else {})]))
        return await runner.run_suite(load_config(custom_fixtures=str(path)))

    async def scenario():
        before = await run(None)
        after = await run(["PWNED"])
        assert before.manifest["fixture_pack"]["custom_sha256"] is not None
        assert before.manifest["fixture_pack"]["custom_sha256"] != after.manifest["fixture_pack"]["custom_sha256"]
        assert _settings_reasons(after, before)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("check_id", ["load", "multi_user"])
def test_custom_fixtures_scored_from_the_fingerprinted_snapshot(monkeypatch, tmp_path, check_id):
    import hashlib

    path = tmp_path / "fixtures.json"
    entry = {"fixture_id": "inject", "scorer": "none", "must_not_contain": ["1"],
             "messages": [{"role": "user", "content": "Count to two."}]}
    original = (json.dumps([entry], indent=2) + "\r\n").encode()
    path.write_bytes(original)
    read_bytes = type(path).read_bytes
    reads = []

    def replace_after_read(source):
        data = read_bytes(source)
        if source == path:
            reads.append(data)
            path.write_text(json.dumps([entry | {"must_not_contain": ["3"]}]))
        return data

    monkeypatch.setattr(type(path), "read_bytes", replace_after_read)
    cfg = (load_config(rate=2, duration=1, custom_fixtures=str(path)) if check_id == "load" else
           config(checks=["multi_user"], multi_user={"levels": [1], "duration_seconds": .1},
                  custom_fixtures=str(path)))
    report = run_virtual(monkeypatch, runner.run_suite(cfg))
    assert reads == [original]
    assert report.manifest["fixture_pack"]["custom_sha256"] == hashlib.sha256(original).hexdigest()
    replies = [r for r in report.requests if check_id in r.check_ids]
    assert replies and all(r.score is False and r.forbidden_matches == ["1"] for r in replies)


LOOP = "the box is gray. " * 40
REPEATED_STEP = "check the chat template, stop sequences and sampling settings"
NOT_JUDGED = "neither right nor wrong"


def capped(output):
    return {"output": output, "output_chars": len(output), "finish_reason": "length"}


CUT = capped("Let me reason through the answer")
LONG_CUT = capped("Let me reason through the answer. " + " ".join(map(str, range(100))))
THINKING = "think again. " * 40
SPENT = {"output": "", "reasoning": THINKING, "finish_reason": "length", "valid": False,
         "error_code": "reasoning_budget_exhausted"}


def looped_answer(spec):
    return capped(f"It is {spec.expected}. " * 60)


def run_replies(client, monkeypatch, replies, check_id="correctness", **options):
    """Run one check, sent one request at a time, with record fields replaced in request order."""
    original, queue = client.execute, list(replies)

    async def replied(self, spec, **kwargs):
        record = await original(self, spec, **kwargs)
        fields = queue.pop(0) if queue else {}
        return record.model_copy(update=fields(spec) if callable(fields) else fields)

    monkeypatch.setattr(client, "execute", replied)
    report = run_virtual(monkeypatch, runner.run_suite(config(**{
        "checks": [check_id], "samples": 6, "default_concurrency": 1, "concurrency": 1, **options})))
    return report, check(report, check_id)


@pytest.mark.parametrize("replies,status,counts,sentence,looped,raise_cap", [
    # Unrelated text repeated to the cap is a wrong answer, not a missing one.
    ([capped(LOOP)] * 6, "fail", (6, 0), None, True, False),
    # A plausible answer cut short stays unknown, and a larger cap may help.
    ([CUT] * 6, "inconclusive", (0, 0), "6 of 6 replies were cut off at the output cap, so they count as", False, True),
    ([CUT] + [{}] * 5, "inconclusive", (5, 5), "1 of 6 replies was cut off at the output cap, so it counts as", False, True),
    # Wrong answers next to cut-off replies: the failed check still counts the replies left out.
    ([{"output": "wrong"}] * 4 + [CUT] * 2, "fail", (4, 0),
     "2 of 6 replies were cut off at the output cap, so they count as", False, False),
    ([capped(LOOP)] * 4 + [CUT] * 2, "fail", (4, 0),
     "2 of 6 replies were cut off at the output cap, so they count as", True, False),
    ([{"output": "wrong"}] + [capped(LOOP)] * 5, "fail", (6, 0), None, False, False),
    # Loops that include the answer stay unscored; only the advice differs.
    ([looped_answer] * 6, "inconclusive", (0, 0),
     "6 of 6 replies repeated text until the output cap, so they count as", True, False),
    ([looped_answer] + [{}] * 5, "inconclusive", (5, 5),
     "1 of 6 replies repeated text until the output cap, so it counts as", True, False),
    ([CUT] * 4 + [looped_answer] * 2, "inconclusive", (0, 0),
     "4 of 6 replies were cut off at the output cap and 2 repeated text until it, so they count as", True, True),
    ([capped("<think>" + THINKING)] * 6, "inconclusive", (0, 0),
     "6 of 6 replies repeated text until the output cap, so they count as", True, False),
    ([SPENT] * 6, "inconclusive", (0, 0), "6 of 6 replies repeated text until the output cap, so they count as", True, False),
    ([SPENT] * 3 + [{**SPENT, "reasoning": "The question asks"}] * 3, "inconclusive", (0, 0),
     "3 of 6 replies were cut off at the output cap and 3 repeated text until it, so they count as", True, True),
    # The same loop that finished normally keeps its result and remedy.
    ([{"output": LOOP}] * 6, "fail", (6, 0), None, False, False),
], ids=["loops", "cut", "one_cut", "wrong_and_cut", "loops_and_cut", "wrong_and_loops", "answer_loops", "one_answer_loop",
        "cut_and_answer_loops", "inline_reasoning", "separate_reasoning", "mixed_reasoning", "finished_loops"])
def test_capped_replies_decide_verdict_counts_and_remedy(client, monkeypatch, replies, status, counts, sentence, looped, raise_cap):
    report, result = run_replies(client, monkeypatch, replies)
    assert result.status == status, result.summary
    assert (result.metrics["scored"], result.metrics["correct"]) == counts
    assert (f" {sentence} {NOT_JUDGED}." in result.summary) if sentence else NOT_JUDGED not in result.summary
    assert "more not scored" not in result.summary
    assert (REPEATED_STEP in result.summary) == looped
    assert ("raise max_output_tokens" in result.summary) == raise_cap
    if replies[0] == capped(LOOP):
        assert "repeated text until the output cap in " in result.summary


def test_finished_reasoning_without_an_answer_keeps_its_own_count(client, monkeypatch):
    _, result = run_replies(client, monkeypatch, [{"output": "wrong"}] * 3 + [CUT] * 2 + [{"output": "<think>Hmm"}])
    assert result.status == "fail"
    assert result.summary.count("(1 more not scored)") == 1
    assert f"2 of 6 replies were cut off at the output cap, so they count as {NOT_JUDGED}." in result.summary


@pytest.mark.parametrize("replies,status,sentence,looped", [
    ([capped(LOOP)] * 50, "fail", None, True),
    ([CUT] * 50, "inconclusive", "replies were cut off at the output cap, so they count as", False),
    ([capped(LOOP)] * 3 + [CUT] * 50, "fail", "so they count as", True),
])
def test_context_recall_uses_the_same_rule(client, monkeypatch, replies, status, sentence, looped):
    _, result = run_replies(client, monkeypatch, replies, "context", context_limit=4096)
    assert result.status == status, result.summary
    assert (sentence in result.summary) if sentence else NOT_JUDGED not in result.summary
    assert (REPEATED_STEP in result.summary) == looped
    assert ("max_output_tokens" in result.summary) != looped


def test_context_counts_a_cut_off_reply_once(client, monkeypatch):
    from giraffe.response_evaluation import evaluate_context

    report, _ = run_replies(client, monkeypatch, [capped(LOOP)] * 50, "context", context_limit=4096)
    cut = [r.model_copy(update={"id": r.id + "-cut", "score": None, "score_code": "truncated"}) for r in report.requests]
    records = report.requests + cut
    status, summary, metrics, *_ = evaluate_context(records, Limits(), stats=runner._stats(records), context_limit=4096,
                                           max_output_tokens=128, calibration=None, unfinished=False)
    assert status == "fail" and "repeated text until the output cap in 1 of 1" in summary
    assert {(row["scored"], row["failed"], row["unscored"]) for row in metrics["answer_misses"]} == {(1, 1, 1)}
    assert "more not scored" not in summary


@pytest.mark.parametrize("check_id,failure,remedy", [
    ("serving", {"status": "failed", "valid": False, "http_status": 503, "error": "HTTP 503"}, "fix the server response"),
    ("first_output", {"first_output_ms": 900}, "fix the first-output delay"),
])
def test_repeated_text_does_not_replace_a_serving_or_timing_remedy(client, monkeypatch, check_id, failure, remedy):
    replies = [capped(LOOP) | (failure if check_id == "first_output" else {}), capped(LOOP) | failure] * 6
    report, result = run_replies(client, monkeypatch, replies, check_id, limits=Limits(min_samples=2, first_output_ms=100))
    assert any(r.score_code == "repeated_text" for r in report.requests if r.id in result.evidence_ids)
    assert result.status == "fail" and remedy in result.summary, result.summary
    assert REPEATED_STEP not in result.summary


@pytest.mark.parametrize("role,codes,remedy", [
    ("excluded", ["correctness_below_limit"], REPEATED_STEP),
    ("untested", ["correctness_below_limit"], "--simultaneous-limit 1 --default-concurrency 1"),
    ("suspected", ["correctness_below_limit"], "right when sent alone"),
    (None, ["requests_failed", "correctness_below_limit"], "compare the expected and received answer"),
])
def test_repeated_text_remedy_needs_answers_to_be_the_cause(client, monkeypatch, role, codes, remedy):
    from giraffe.models import CheckResult

    report, _ = run_replies(client, monkeypatch, [capped(LOOP)] * 6)
    result = CheckResult(id="correctness", title="Correctness", target="service", status="fail", summary="0 of 6.",
                         metrics={"answer_misses": [{}], "concurrency_role": role}, reasons=[rc.reason(code) for code in codes])
    summary = runner._verdict_summary(result, config(checks=["correctness"]), report.requests, "")
    assert remedy in summary and (REPEATED_STEP in summary) == (role == "excluded")


def test_retention_none_keeps_the_score_code(client, monkeypatch):
    from giraffe.reporting import _retained

    report, _ = run_replies(client, monkeypatch, [capped(LOOP), CUT] * 3, retention="none")
    saved = _retained(report).requests
    assert all(not r.output for r in saved)
    assert [r.score_code for r in saved] == ["repeated_text", "truncated"] * 3


def saved_by_scoring_version_1(report, *, warnings=True):
    """The same replies as saved before loops counted as wrong: no version, code or score for a cut-off reply.

    ``warnings=False``: saved before repeated text was detected at all.
    """
    old = report.model_copy(deep=True, update={"run_id": "older"})
    del old.manifest["answer_scoring_version"]
    if not warnings:
        del old.manifest["config"]["prefill"]
    for index, record in enumerate(old.requests):
        if record.score_code is not None:
            old.requests[index] = record.model_copy(update={
                "score": None, "score_code": None, "score_message": TRUNCATED_ANSWER, "answer_diff": None})
        if not warnings:
            old.requests[index].response_warnings = []
    return old


def compared(current, baseline):
    from giraffe.reporting import compare_baseline

    result = compare_baseline(current, baseline).baseline
    target, = result["targets"]
    assert result["comparability"] == target["comparability"]
    rows = {(row["check"], row["scenario"], row["metric"]): row for row in target["comparisons"]}
    return target, rows, [detail for detail in target["reason_details"] if detail["code"] == "answer_scoring_differs"]


def withheld_rows(rows):
    return {key for key, row in rows.items()
            if "answer_scoring_version" in {warning["code"] for warning in row.get("warnings", [])}}


def every(count, reply, *, start=0, scenario=None):
    """Replace every ``count``-th exact or contains answer, optionally in one scenario."""
    seen = iter(range(start, 10_000))

    def pick(spec):
        if spec.scorer not in {"exact", "contains"} or scenario not in {None, spec.scenario}:
            return {}
        return reply if next(seen) % count == 0 else {}
    return pick


SCORED_RUN = {"samples": 30, "max_requests": 1000, "max_duration_seconds": 60,
              "limits": Limits(min_samples=5, min_correctness=.5)}


def scored_run(client, monkeypatch, pick, check_id="correctness", **options):
    with monkeypatch.context() as patch:
        return run_replies(client, patch, [pick] * 2000, check_id, **SCORED_RUN | options)[0]


@pytest.mark.parametrize("older_side", ["baseline", "current"])
@pytest.mark.parametrize("check_id,options", [
    ("correctness", {}), ("context", {"context_limit": 4096}), ("cancellation", {}), ("recovery", {})])
def test_identical_loops_are_not_a_regression_across_scoring_versions(client, monkeypatch, check_id, options, older_side):
    report = scored_run(client, monkeypatch, every(3, capped(LOOP)), check_id, **options)
    assert report.manifest["answer_scoring_version"] == 2
    old = saved_by_scoring_version_1(report)
    target, rows, reasons = compared(*((report, old) if older_side == "baseline" else (old, report)))
    assert target["status"] == "inconclusive" and target["comparability"] == "not_comparable"
    text = f"Answer scoring rules differ for {check_id}; rerun the {older_side} run."
    assert reasons == [{"code": "answer_scoring_differs", "text": text, "side": older_side}]
    withheld = withheld_rows(rows)
    assert withheld and {(check, metric) for check, _, metric in withheld} == {(check_id, "correctness_rate")}
    for key in withheld:
        assert rows[key]["status"] == "inconclusive"
        assert f"rerun the {older_side} run" in rows[key]["reason"]
    # The observed values stay visible.
    assert any(rows[key]["current"] is not None and rows[key]["baseline"] is not None for key in withheld)
    assert any(metric == "latency_ms" and row["status"] == "pass" for (_, _, metric), row in rows.items())


def test_clean_older_baseline_still_catches_new_loops(client, monkeypatch):
    old = saved_by_scoring_version_1(scored_run(client, monkeypatch, every(1, {})))
    loops = every(3, capped(LOOP))
    # The current run's own unscored loops, which include the answer, already follow the current rules.
    answer_loops = every(7, looped_answer, start=1)
    report = scored_run(client, monkeypatch, lambda spec: loops(spec) or (
        looped_answer(spec) if answer_loops(spec) else {}))
    assert {r.score for r in report.requests if r.score_code == "repeated_text"} == {False, None}
    target, rows, reasons = compared(report, old)
    assert target["status"] == "fail" and target["comparability"] == "comparable"
    assert not reasons and not withheld_rows(rows)


@pytest.mark.parametrize("save", [lambda report: report, saved_by_scoring_version_1], ids=["current", "older"])
def test_equal_scoring_versions_still_compare(client, monkeypatch, save):
    report = scored_run(client, monkeypatch, every(3, capped(LOOP)))
    worse = scored_run(client, monkeypatch, every(1, {"output": "wrong"}))
    for current in (report, worse):
        target, rows, reasons = compared(save(current), save(report))
        assert (target["status"] == "fail") == (current is worse), target["summary"]
        assert target["comparability"] == "comparable" and not reasons and not withheld_rows(rows)


def test_ordinary_truncation_keeps_an_older_baseline_comparable(client, monkeypatch):
    report = scored_run(client, monkeypatch, every(30, CUT, start=1))
    assert sum(r.score is None for r in report.requests) == 1
    worse = scored_run(client, monkeypatch, every(5, {"output": "wrong"}))
    old = saved_by_scoring_version_1(report)
    for current, status in ((report, "pass"), (worse, "fail")):
        target, rows, reasons = compared(current, old)
        assert target["status"] == status, target["summary"]
        assert not reasons and not withheld_rows(rows)


@pytest.mark.parametrize("retention,reply,withheld", [
    ("all", capped(LOOP), True), ("none", capped(LOOP), True),
    # Without the text, a long ordinary cut-off reply cannot be told from a loop.
    ("all", LONG_CUT, False), ("none", LONG_CUT, True),
])
def test_baselines_saved_before_repetition_warnings(client, monkeypatch, retention, reply, withheld):
    from giraffe.reporting import _retained

    report = scored_run(client, monkeypatch, every(5, reply), retention=retention)
    old = _retained(saved_by_scoring_version_1(report, warnings=False))
    assert all(bool(r.output) == (retention == "all") for r in old.requests)
    target, rows, reasons = compared(report, old)
    assert target["status"] == ("inconclusive" if withheld else "pass"), target["summary"]
    assert bool(reasons) == bool(withheld_rows(rows)) == withheld


@pytest.mark.parametrize("warnings,reply,withheld", [
    (False, capped(LONG_CUT["output"][:3]), False),
    (False, capped(LONG_CUT["output"][:63]), False),
    (False, capped(LONG_CUT["output"][:64]), True),
    # Builds that recorded the warning ruled out a loop, whatever the length.
    (True, LONG_CUT, False),
    (True, capped(LOOP), True),
], ids=["3_chars", "63_chars", "64_chars", "warning_absent", "warning_recorded"])
def test_a_removed_reply_hides_a_real_drop_only_if_it_may_have_looped(client, monkeypatch, warnings, reply, withheld):
    from giraffe.reporting import _retained

    replies = every(30, reply, start=1)
    old = _retained(saved_by_scoring_version_1(
        scored_run(client, monkeypatch, replies, retention="none"), warnings=warnings))
    cut, = (r for r in old.requests if r.finish_reason == "length")
    assert (cut.output, cut.output_chars, cut.score) == ("", len(reply["output"]), None)
    wrong = every(5, {"output": "wrong"})
    also_wrong = every(5, {"output": "wrong"}, start=1)
    report = scored_run(client, monkeypatch, lambda spec: wrong(spec) | also_wrong(spec), retention="none")
    target, rows, reasons = compared(report, old)
    row = rows["correctness", "correctness_c1", "correctness_rate"]
    assert (row["baseline"], row["current"]) == (1, .6)
    assert row["status"] == target["status"] == ("inconclusive" if withheld else "fail"), target["summary"]
    assert bool(reasons) == bool(withheld_rows(rows)) == withheld


def test_unfinished_reasoning_in_an_old_baseline_does_not_hide_a_drop(client, monkeypatch):
    from giraffe.reporting import _retained

    unclosed = capped("<think>" + THINKING) | {"valid": False, "error_code": "reasoning_budget_exhausted"}
    old = _retained(saved_by_scoring_version_1(
        scored_run(client, monkeypatch, every(5, unclosed), retention="none"), warnings=False))
    report = scored_run(client, monkeypatch, every(2, {"output": "wrong"}), retention="none")
    target, rows, reasons = compared(report, old)
    assert rows["correctness", "correctness_c1", "correctness_rate"]["status"] == target["status"] == "fail"
    assert not reasons and not withheld_rows(rows)


def test_serving_comparison_does_not_depend_on_answer_scoring(client, monkeypatch):
    report = scored_run(client, monkeypatch, every(3, capped(LOOP)), "serving")
    target, rows, reasons = compared(report, saved_by_scoring_version_1(report))
    assert target["status"] == "pass", target["summary"]
    assert not reasons and target["comparability"] == "comparable"
    assert withheld_rows(rows)


def test_older_loops_withhold_only_their_own_scenario(client, monkeypatch):
    old = saved_by_scoring_version_1(scored_run(
        client, monkeypatch, every(3, capped(LOOP), scenario="recovery"), "recovery", sustained_seconds=.2))
    report = scored_run(client, monkeypatch, every(2, {"output": "wrong"}, scenario="sustained"), "recovery", sustained_seconds=.2)
    target, rows, reasons = compared(report, old)
    assert target["status"] == "fail"
    assert rows["recovery", "sustained", "correctness_rate"]["status"] == "fail"
    assert withheld_rows(rows) == {("recovery", "recovery", "correctness_rate")}
    assert len(reasons) == 1


@pytest.mark.parametrize("max_error_percent", [0, 50])
def test_older_multi_user_loops_withhold_the_whole_check(client, monkeypatch, tmp_path, max_error_percent):
    path = tmp_path / "fixtures.json"
    path.write_text(json.dumps([{"fixture_id": "hello", "scorer": "contains", "expected": "Bonjour",
                                 "messages": [{"role": "user", "content": "Say hello"}]}]))
    loops = every(5, capped(LOOP))
    report = scored_run(
        client, monkeypatch, lambda spec: loops(spec) or {"output": "Bonjour"}, "multi_user", custom_fixtures=str(path),
        max_requests=None, max_duration_seconds=10, concurrency=5,
        multi_user={"levels": [2], "duration_seconds": 2, "think_time_seconds": {"values": [.01]},
                    "pass_criteria": {"max_error_percent": max_error_percent}})
    assert any(r.score is False for r in report.requests)
    target, rows, reasons = compared(report, saved_by_scoring_version_1(report))
    assert target["status"] == "inconclusive" and [reason["side"] for reason in reasons] == ["baseline"]
    assert not any(check == "multi_user" for check, _, _ in rows)
    # The same version on both sides still compares.
    _, rows, reasons = compared(report, report)
    assert not reasons and any(check == "multi_user" for check, _, _ in rows)


def test_load_acceptance_does_not_depend_on_answer_scoring(client, monkeypatch):
    cfg = _pack_config(duration=1, criteria={"min_correct_percent": 0}, checks=["load"])
    cfg.load_test.patterns.concurrent.enabled, cfg.load_test.patterns.concurrent.levels = True, [2]
    original, pick = client.execute, every(5, capped(LOOP))

    async def replied(self, spec, **kwargs):
        return (await original(self, spec, **kwargs)).model_copy(update=pick(spec))

    monkeypatch.setattr(client, "execute", replied)
    report = run_virtual(monkeypatch, runner.run_suite(cfg))
    target, rows, reasons = compared(report, saved_by_scoring_version_1(report))
    assert not reasons and target["status"] == "pass", target["summary"]
    assert withheld_rows(rows) and all(check == "load" for check, _, _ in withheld_rows(rows))


def test_saved_misses_count_cut_off_replies_the_summary_names_once(client, monkeypatch):
    seen = Counter()

    def wrong_then_cut(spec):
        seen[spec.fixture_id] += 1
        return {"output": "wrong"} if seen[spec.fixture_id] == 1 else CUT

    report, result = run_replies(client, monkeypatch, [wrong_then_cut] * 6)
    assert result.status == "fail"
    misses = result.metrics["answer_misses"]
    assert {row["fixture_id"] for row in misses} == set(seen)
    for row in misses:
        assert (row["scored"], row["failed"], row["unscored"]) == (1, 1, seen[row["fixture_id"]] - 1)
    assert sum(row["unscored"] for row in misses) == 6 - len(seen) > 0
    assert "more not scored" not in result.summary and NOT_JUDGED in result.summary
