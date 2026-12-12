"""Reassess the same First answer evidence after the real runner saves it."""

import asyncio
import json

import httpx
import pytest

from giraffe import runner
from giraffe.cli_parser import load_report
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.first_answer import REASSESSMENT_KEY, recheck_first_answer
from giraffe.reporting import write_report
from tests.test_runner import client as client, config
from tests.virtual_clock import run_virtual


@pytest.fixture
def saved_run(tmp_path, monkeypatch, client):
    """Fix transport observations while exercising actual execution and persistence."""
    async def no_async_http(*args, **kwargs):
        pytest.fail("The test attempted a real asynchronous HTTP request")

    def no_sync_http(*args, **kwargs):
        pytest.fail("The test attempted a real synchronous HTTP request")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_async_http)
    monkeypatch.setattr(httpx.Client, "send", no_sync_http)
    execute = client.execute

    def save(*, first_output=None, original_limit=500, preparation_failure=False, **options):
        async def timed(transport, spec, *, first_output_event=None, _before_send=None, **kwargs):
            ms = first_output(transport.target.name, spec.scenario) if first_output else 500.0004
            if preparation_failure and spec.scenario == "initial":
                raise OSError("local input preparation failed")
            if _before_send is not None:
                _before_send()
            record = await execute(transport, spec, first_output_event=first_output_event)
            wait_ms = 650 if ms is None else ms
            await asyncio.sleep(wait_ms / 1000)
            record.elapsed_ms = wait_ms + 4
            record.first_output_ms = ms
            record.last_output_ms = None if ms is None else ms + 2
            record.stream_end_ms = None if ms is None else record.elapsed_ms
            if ms is None:
                record.status, record.valid = "timeout", False
                record.output, record.finish_reason = "", None
            return record

        monkeypatch.setattr(client, "execute", timed)
        options = {"checks": ["first_output"], "max_duration_seconds": 15,
                   "limits": {"first_output_ms": 1000, "min_samples": 2},
                   "test_options": {"first_output": {"limits": {"first_output_ms": original_limit}}},
                   **options}
        live = run_virtual(monkeypatch, runner.run_suite(config(**options)))
        path = write_report(live, tmp_path)
        return live, load_report(tmp_path), path

    return save


def targets(*names):
    return [{"name": name, "url": "http://test.invalid", "model": "local"} for name in names]


def first_answer_check(report, target="service"):
    return next(check for check in report.checks if check.id == "first_output" and check.target == target)


def recheck(report, limit, target=None):
    return recheck_first_answer(report, target=target, first_output_ms=limit)


def assert_original(live, saved, limit, target=None):
    check = first_answer_check(live, target or "service")
    result = recheck(saved, limit, target)
    assert result["run_id"] == live.run_id
    assert result["target"] == check.target
    assert result["original"] == result["revised"]
    assert result["original"]["limit_ms"] == limit
    assert result["original"]["status"] == check.status
    assert result["original"]["reason"] == (check.finding_summary or check.summary)
    assert result["original"]["evidence_ids"] == check.evidence_ids
    assert result["original"]["p95_ms"] == check.metrics["first_output_p95_ms"]
    return result["original"]


def test_saved_mixed_target_check_uses_own_cohort_and_unrounded_limit(saved_run):
    def timing(target, scenario):
        if scenario == "initial":
            return 900
        if target == "other":
            return 250
        return 500.0004 if scenario == "generation" else 400

    live, saved, path = saved_run(
        checks=["first_output", "generation"], retention="none", first_output=timing,
        targets=targets("service", "other"),
    )
    before = saved.model_dump(mode="json")
    original_bytes = path.read_bytes()
    assert live.overall == "fail"
    assert any(record.output for record in live.requests)
    assert all(not record.output for record in saved.requests)
    with pytest.raises(ValueError):
        recheck(saved, 500)

    service = assert_original(live, saved, 500, "service")
    assert service["p95_ms"] == 500.0004
    assert service["eligible_count"] == 4
    assert {record.scenario for record in saved.requests if record.id in service["evidence_ids"]} == {
        "warm", "generation",
    }
    assert {record.target for record in saved.requests if record.id in service["evidence_ids"]} == {"service"}
    assert service["status"] == "fail"
    relaxed = recheck(saved, 500.0004, "service")["revised"]
    assert relaxed["status"] == "pass"
    assert relaxed["evidence_ids"] == service["evidence_ids"]

    other = assert_original(live, saved, 500, "other")
    assert other["status"] == "pass"
    assert other["p95_ms"] == 250
    tightened = recheck(saved, 249, "other")["revised"]
    assert tightened["status"] == "fail"
    assert tightened["evidence_ids"] == other["evidence_ids"]
    assert saved.model_dump(mode="json") == before
    assert path.read_bytes() == original_bytes
    assert saved.overall == "fail"


def test_saved_client_scheduling_delay_prevents_endpoint_attribution(saved_run, monkeypatch):
    request = runner._Run.request

    async def delayed(run, target, transport, spec, *args, **kwargs):
        record = await request(run, target, transport, spec, *args, **kwargs)
        if record is not None and spec.scenario == "warm":
            run.timing_health.windows.append({
                "start_ms": record.timing_start_ms + 1,
                "end_ms": record.timing_start_ms + 201,
                "lag_ms": 150,
            })
        return record

    monkeypatch.setattr(runner._Run, "request", delayed)
    live, saved, _ = saved_run()
    original = assert_original(live, saved, 500)
    assert original["p95_ms"] == 500.0004
    assert original["eligible_count"] == 2
    assert original["status"] == "inconclusive"
    assert "scheduling delay" in original["reason"].lower()
    revised = recheck(saved, 800)["revised"]
    assert revised["status"] == "inconclusive"
    assert "scheduling delay" in revised["reason"].lower()


def test_saved_accepted_timeout_can_establish_failure_without_first_answer(saved_run):
    live, saved, _ = saved_run(first_output=lambda _target, scenario: None if scenario == "warm" else 5)
    assert all(record.http_status == 200 and record.first_output_ms is None
               for record in saved.requests if record.scenario == "warm")
    original = assert_original(live, saved, 500)
    assert original["p95_ms"] is None
    assert original["eligible_count"] == 0
    assert original["status"] == "fail"
    assert recheck(saved, 800)["revised"]["status"] == "inconclusive"


def test_saved_request_budget_failure_cannot_be_relaxed_to_pass(saved_run):
    live, saved, _ = saved_run(samples=4, max_requests=3)
    original = assert_original(live, saved, 500)
    assert original["eligible_count"] == 2
    assert original["status"] == "fail"
    revised = recheck(saved, 800)["revised"]
    assert revised["status"] == "inconclusive"
    assert "budget" in revised["reason"].lower()


@pytest.mark.parametrize(("cause", "reason"), [
    ("memory", "memory"),
    ("endpoint", "unresponsive"),
    ("preparation", "prepared locally"),
    ("client", "client setup failed"),
])
def test_saved_finalization_blockers_survive_a_relaxed_limit(saved_run, monkeypatch, client, cause, reason):
    options = {}
    if cause == "memory":
        checks = runner._checks

        def late_memory(run, target):
            verdicts = checks(run, target)
            # An RSS sample taken while First answer was pending can arrive
            # during finalization, after timing verdicts have been computed.
            run.memory_sample(run.rss_at_start_bytes + 3 * 1024**2, {(target.name, "first_output")})
            return verdicts

        monkeypatch.setattr(runner, "_checks", late_memory)
        monkeypatch.setattr("giraffe.resources.current_rss_bytes", lambda: 1)
        options["max_memory_mb"] = 1
    elif cause == "endpoint":
        group = runner._Run.group

        async def stopped_endpoint(run, target, transport, specs, scenario, *args, **kwargs):
            records = await group(run, target, transport, specs, scenario, *args, **kwargs)
            if scenario == "warm" and target.name == "service":
                health = run.endpoint_health[target.name]
                health.update(consecutive_failures=3, last_response_seconds=-2)
                run.stop_reason(target.name)
            return records

        monkeypatch.setattr(runner._Run, "group", stopped_endpoint)
        options.update(targets=targets("service", "other"),
                       unresponsive_after_failures=3, unresponsive_for_seconds=1)
    elif cause == "preparation":
        # Opt in to the transport's admission guard so preparation can fail
        # before the request's dispatch starts.
        monkeypatch.setattr(client, "_supports_rate_limit_control", True, raising=False)
        options["preparation_failure"] = True
    else:
        async def close_with_error(*args):
            raise OSError("local client error")

        monkeypatch.setattr(client, "__aexit__", close_with_error)

    live, saved, _ = saved_run(**options)
    original = assert_original(live, saved, 500, "service")
    assert original["eligible_count"] == 2
    assert original["status"] == ("blocked" if cause == "client" else "fail")
    if cause == "preparation":
        [failed] = [record for record in saved.requests if record.not_dispatched]
        assert failed.scenario == "initial"
        assert failed.id not in original["evidence_ids"]
    revised = recheck(saved, 800, "service")["revised"]
    assert revised["status"] == ("blocked" if cause == "client" else "inconclusive")
    assert reason in revised["reason"].lower()
    if cause == "endpoint":
        assert recheck(saved, 800, "other")["revised"]["status"] == "pass"


@pytest.mark.parametrize(("missing", "message"), [
    ("request", "evidence membership"),
    ("completion", "completion facts"),
    ("timing_health", "timing reliability"),
])
def test_recheck_rejects_a_report_missing_required_facts(saved_run, tmp_path, missing, message):
    live, _, path = saved_run()
    edited = json.loads(path.read_text())
    if missing == "request":
        identifier = first_answer_check(live).evidence_ids[0]
        edited["requests"] = [record for record in edited["requests"] if record["id"] != identifier]
    elif missing == "completion":
        [check] = [check for check in edited["checks"] if check["id"] == "first_output"]
        del check["metrics"][REASSESSMENT_KEY]
    else:
        del edited["observations"]["client_timing_health"]
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match=message):
        recheck(load_report(incomplete), 800)


def test_recheck_rejects_reports_recovered_from_the_journal(saved_run, tmp_path):
    live, _, _ = saved_run()
    directory = tmp_path / "recovered"
    directory.mkdir()
    writer = EvidenceWriter(directory, live.manifest, run_id=live.run_id)
    try:
        for record in live.requests:
            writer.record_finished(record)
    finally:
        writer.close()
    recovered = recover_evidence(directory, {})
    assert recovered is not None and len(recovered.requests) == len(live.requests)
    path = write_report(recovered, directory, preserve_evidence=True)
    with pytest.raises(ValueError, match="(?i)recover|interrupted|final"):
        recheck(load_report(path), 800)


@pytest.mark.parametrize("finished_at", ["", " \t"])
def test_first_answer_requires_a_finish_time(saved_run, finished_at):
    _, _, path = saved_run()
    data = json.loads(path.read_text())
    data["finished_at"] = finished_at
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="finalized First answer result"):
        recheck(load_report(path), 800)


@pytest.mark.parametrize("field", ["timing_measurement_version", "outcome_counting_version", "reassessment"])
def test_first_answer_requires_integer_versions(saved_run, field):
    _, _, path = saved_run()
    data = json.loads(path.read_text())
    if field == "reassessment":
        [check] = [row for row in data["checks"] if row["id"] == "first_output"]
        versions, field = check["metrics"][REASSESSMENT_KEY], "version"
    else:
        versions = data["manifest"]
    versions[field] = float(versions[field])
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="semantics|compatible First answer completion facts"):
        recheck(load_report(path), 800)


def test_first_answer_evidence_is_bound_to_its_target(saved_run):
    _, saved, path = saved_run(targets=targets("slow", "fast"),
                              first_output=lambda target, _: 700 if target == "slow" else 200)
    assert recheck(saved, 500, "slow")["revised"]["status"] == "fail"
    assert recheck(saved, 500, "fast")["revised"]["status"] == "pass"
    data = json.loads(path.read_text())
    swapped = {"slow": "fast", "fast": "slow"}
    for row in data["checks"] + data["requests"]:
        if row.get("id") == "first_output" or row.get("scenario") in {"generation", "warm"}:
            row["target"] = swapped[row["target"]]
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="evaluation inputs are missing or incompatible"):
        recheck(load_report(path), 500, "slow")


@pytest.mark.parametrize("change", ["run_id", "version", "remove_version"])
def test_first_answer_rejects_changed_run_or_digest_version(saved_run, change):
    _, _, path = saved_run()
    data = json.loads(path.read_text())
    [check] = [row for row in data["checks"] if row["id"] == "first_output"]
    reassessment = check["metrics"][REASSESSMENT_KEY]
    if change == "run_id":
        data["run_id"] += "-another"
    elif change == "version":
        reassessment["version"] = 1
    else:
        del reassessment["version"]
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="compatible First answer completion facts|evaluation inputs"):
        recheck(load_report(path), 800)


def test_revised_first_answer_reason_preserves_the_deciding_precision(saved_run):
    _, saved, _ = saved_run()
    result = recheck(saved, 500.0005)

    assert result["original"]["status"] == "fail"
    assert result["revised"]["status"] == "pass"
    assert "500.0004 ms ≤ 500.0005 ms" in result["revised"]["reason"]


@pytest.mark.parametrize("legacy_version", [None, 1, 2])
def test_user_stop_keeps_final_explanation_at_both_limits(saved_run, monkeypatch, legacy_version):
    request = runner._Run.request

    async def stop_after_initial(run, target, transport, spec, *args, **kwargs):
        record = await request(run, target, transport, spec, *args, **kwargs)
        if spec.scenario == "initial":
            run.stop.set()
        return record

    monkeypatch.setattr(runner._Run, "request", stop_after_initial)
    if legacy_version:
        # Older reports hashed the finding captured before the stop wording was applied.
        monkeypatch.setattr("giraffe.check_finalization.REASSESSMENT_VERSION", legacy_version)
        checks = runner._checks

        def early_finding(run, target):
            results = checks(run, target)
            selected = next(c for c in results if c.id == "first_output")
            selected.finding_summary = "No applicable requests completed within the run budget."
            return results

        monkeypatch.setattr(runner, "_checks", early_finding)
    _, saved, _ = saved_run(samples=4, original_limit=800)
    check = first_answer_check(saved)
    assert check.summary == "Stopped by you after 1 of 5 planned requests."
    if not legacy_version:
        assert check.finding_summary == check.summary
    result = recheck(saved, 900)
    for side in ("original", "revised"):
        assert result[side]["status"] == "inconclusive"
        assert result[side]["reason"] == check.summary

    check.summary += " Expected: PRIVATE_PROMPT"
    with pytest.raises(ValueError, match="stop explanation"):
        recheck(saved, 900)


@pytest.mark.parametrize("target", ["service", "other"])
def test_first_answer_rejects_duplicate_id_outside_timing_cohort(saved_run, target):
    _, saved, _ = saved_run(original_limit=800, targets=targets("service", "other"))
    initial = next(r for r in saved.requests if r.scenario == "initial" and r.target == target)
    initial.id = first_answer_check(saved).evidence_ids[0]
    with pytest.raises(ValueError, match="evidence membership"):
        recheck(saved, 900, "service")


@pytest.mark.parametrize(("field", "value"), [
    ("first_output_ms", True), ("elapsed_ms", "5.0"), ("valid", 1), ("http_status", "200"),
    ("intentional", 0), ("not_dispatched", "false"), ("scheduled_ms", None),
])
def test_first_answer_rejects_coerced_or_missing_source_fields(saved_run, field, value):
    _, _, path = saved_run(first_output=lambda *_: 1.0)
    raw = json.loads(path.read_bytes())
    row = next(r for r in raw["requests"] if r["scenario"] == "warm")
    if value is None:
        assert row.pop(field) is None
    else:
        row[field] = value
    path.write_text(json.dumps(raw))
    saved = load_report(path)
    with pytest.raises(ValueError, match="measurements"):
        recheck(saved, 500)


@pytest.mark.parametrize(("field", "value"), [
    ("first_output_p95_ms", True), ("completed", 2.0), ("affected_requests", False),
    ("phase_affected", 0), ("raw_samples_retained", 1),
])
def test_first_answer_rejects_wrong_metric_types(saved_run, field, value):
    _, _, path = saved_run(first_output=lambda *_: 1.0)
    raw = json.loads(path.read_bytes())
    metrics = next(c["metrics"] for c in raw["checks"] if c["id"] == "first_output")
    container = metrics if field in metrics else metrics["timing_quality"]
    assert container[field] == value and type(container[field]) is not type(value)
    container[field] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="does not reproduce"):
        recheck(load_report(path), 500)


def test_first_answer_source_checks_are_scoped_and_keep_zero_timings(saved_run):
    from giraffe.answer_evaluation import recheck_correctness

    _, saved, path = saved_run(first_output=lambda *_: 0, checks=["first_output", "correctness"],
                              targets=targets("service", "other"), concurrency=1)
    assert recheck(saved, 500, "service")["original"]["p95_ms"] == 0
    raw = json.loads(path.read_bytes())
    row = next(r for r in raw["requests"] if r["scenario"] == "warm" and r["target"] == "service")
    check = next(c for c in raw["checks"] if c["id"] == "first_output" and c["target"] == "other")
    check["metrics"]["first_output_p95_ms"] = 0
    row["elapsed_ms"] = str(row["elapsed_ms"])
    path.write_text(json.dumps(raw))
    saved = load_report(path)
    with pytest.raises(ValueError, match="measurements"):
        recheck(saved, 500, "service")
    assert recheck(saved, 500, "other")["revised"]["status"] == "pass"
    assert recheck_correctness(saved, target="service", min_correctness=0)["revised"]["status"] == "pass"


def test_first_answer_requires_raw_preparation_flag_outside_timing_cohort(saved_run):
    _, _, path = saved_run()
    raw = json.loads(path.read_bytes())
    initial = next(r for r in raw["requests"] if r["scenario"] == "initial")
    assert "first_output" in initial["check_ids"]
    initial["not_dispatched"] = 0
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="measurements"):
        recheck(load_report(path), 500)
