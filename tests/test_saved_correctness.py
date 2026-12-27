"""Reassess the same built-in answers after writing and reading a report."""

import json

import httpx
import pytest

from giraffe import answer_evaluation, runner
from giraffe.answer_evaluation import CORRECTNESS_REASSESSMENT_KEY, recheck_correctness
from giraffe.cli_parser import load_report
from giraffe.measurement_text import recheck_lines
from giraffe.reporting import write_report
from tests.test_runner import check, client as client, config, pack_config
from tests.virtual_clock import run_virtual


@pytest.fixture
def saved_run(tmp_path, monkeypatch, client):
    def no_http(*args, **kwargs):
        pytest.fail("The test attempted a real HTTP request")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_http)
    monkeypatch.setattr(httpx.Client, "send", no_http)
    execute = client.execute

    def save(*, wrong=1, unscored=0, storage=0, original_min=1, configuration=None, **options):
        arithmetic = {}

        async def scored(transport, spec, **kwargs):
            record = await execute(transport, spec, first_output_event=kwargs.get("first_output_event"))
            if before := kwargs.get("_before_send"):
                before()
            if spec.fixture_id == "correctness.arithmetic.v1":
                name = transport.target.name
                index = arithmetic.get(name, 0)
                arithmetic[name] = index + 1
                if name == "service" and index < wrong + unscored:
                    record.output = "25 cards"
                    record.output_chars = len(record.output)
                    if index >= wrong:
                        record.finish_reason = "length"
            return record

        monkeypatch.setattr(client, "execute", scored)
        options = {"checks": ["correctness"], "samples": 10,
                   "limits": {"min_correctness": original_min, "min_samples": 2}, **options}
        live = run_virtual(monkeypatch, runner.run_suite(configuration or config(**options)))
        path = write_report(live, tmp_path, max_run_storage=storage)
        return live, load_report(tmp_path), path

    return save


def recheck(report, minimum, target=None):
    return recheck_correctness(report, target=target, min_correctness=minimum)


def targets(*names):
    return [{"name": name, "url": "http://test.invalid", "model": "local"} for name in names]


@pytest.mark.parametrize("retention, storage", [("none", 0), ("all", 1)])
@pytest.mark.parametrize("original, revised", [(1, .9), (.9, 1)])
def test_saved_correctness_after_answer_text_removal(saved_run, retention, storage, original, revised):
    live, saved, path = saved_run(retention=retention, storage=storage, original_min=original,
                                 test_options={"correctness": {"concurrency": 1}})
    evidence = [r for r in saved.requests if r.score is False]
    assert evidence and all(not r.output and "25 cards" not in r.score_message for r in evidence)
    assert any(r.output == "25 cards" for r in live.requests)
    original_bytes = path.read_bytes()
    before = saved.model_dump(mode="json")
    result = recheck(saved, revised)
    assert result["run_id"] == live.run_id
    assert result["target"] == "service"
    assert result["check_id"] == "correctness"
    assert result["original"]["min_correctness"] == original
    assert result["revised"]["min_correctness"] == revised
    assert result["original"]["status"] == ("fail" if original == 1 else "pass")
    assert result["revised"]["status"] == ("fail" if revised == 1 else "pass")
    for verdict in (result["original"], result["revised"]):
        assert (verdict["attempted"], verdict["completed"], verdict["scored"], verdict["correct"]) == (10, 10, 10, 9)
        assert verdict["evidence_ids"] == check(saved, "correctness").evidence_ids
    assert "25 cards" not in result["revised"]["reason"]
    assert "cards" not in json.dumps(check(saved, "correctness").metrics[CORRECTNESS_REASSESSMENT_KEY])
    same = recheck(saved, original)
    assert same["original"] == same["revised"]
    assert same["original"]["reason"] == (check(saved, "correctness").finding_summary or check(saved, "correctness").summary)
    assert path.read_bytes() == original_bytes
    assert saved.model_dump(mode="json") == before


def test_saved_correctness_uses_unscored_completion_at_best_case_bound(saved_run):
    _, saved, _ = saved_run(unscored=1, original_min=.95)
    result = recheck(saved, .9)
    assert result["original"]["status"] == "fail"
    assert result["revised"]["status"] == "inconclusive"
    assert (result["original"]["completed"], result["original"]["scored"], result["original"]["correct"]) == (10, 9, 8)


def test_saved_correctness_reproduces_a_result_with_capped_replies(saved_run):
    _, saved, _ = saved_run(unscored=1, wrong=0, retention="none")
    published = check(saved, "correctness").finding_summary
    assert "1 of 10 replies was cut off at the output cap" in published
    same, relaxed = recheck(saved, 1), recheck(saved, .5)
    assert same["original"] == same["revised"] and same["original"]["reason"] == published
    assert same["original"]["status"] == relaxed["revised"]["status"] == "inconclusive"


@pytest.mark.parametrize("explicit", [True, False])
def test_saved_correctness_respects_parallelism_intent(saved_run, explicit):
    _, saved, _ = saved_run(stream=False, test_options={"correctness": {"concurrency": 2}} if explicit else {})
    result = recheck(saved, .9)
    assert result["original"]["status"] == "fail"
    assert result["revised"]["status"] == ("inconclusive" if explicit else "pass")
    if explicit:
        assert "streamed output timing" in result["revised"]["reason"]


def test_saved_correctness_binds_evidence_outside_correctness_cohort(saved_run, monkeypatch):
    group = runner._Run.group

    async def windows(run, target, transport, specs, scenario, *args, **kwargs):
        rows = await group(run, target, transport, specs, scenario, *args, **kwargs)
        if scenario.startswith("correctness_c"):
            warm = [r for r in run.records if r.target == target.name and r.scenario == "warm"]
            warm[0].timing_start_ms, warm[0].first_output_ms, warm[0].stream_end_ms = 0, 1, 4
            run.timing_health.overflow = {"start_ms": 1, "end_ms": 2, "lag_ms": 100}
            for i, row in enumerate(rows):
                row.timing_start_ms, row.first_output_ms, row.stream_end_ms = i * 10, 1, 4
        return rows

    monkeypatch.setattr(runner._Run, "group", windows)
    _, saved, _ = saved_run(
        checks=["serving", "correctness"], targets=targets("service", "other"),
        test_options={"correctness": {"concurrency": 2}},
    )
    with pytest.raises(ValueError, match="Select a target"):
        recheck(saved, .9)
    assert recheck(saved, .9, "service")["revised"]["status"] == "pass"
    assert recheck(saved, .9, "other")["revised"]["status"] == "pass"
    outside = next(r for r in saved.requests if r.target == "service" and r.scenario == "warm")
    outside.stream_end_ms = 2.5
    with pytest.raises(ValueError, match="evaluation inputs"):
        recheck(saved, .9, "service")
    assert recheck(saved, .9, "other")["revised"]["status"] == "pass"


def test_saved_correctness_does_not_relax_an_unfinished_check_to_pass(saved_run):
    _, saved, _ = saved_run(max_requests=3, test_options={"correctness": {"concurrency": 1}})
    result = recheck(saved, 0)
    assert result["original"]["status"] == "fail"
    assert result["revised"]["status"] == "inconclusive"
    assert "budget" in result["revised"]["reason"].lower()


@pytest.mark.parametrize("tamper", ["score", "membership", "published_reason", "saved_reason", "status", "version", "unfinished", "old_schema", "journal"])
def test_saved_correctness_rejects_incompatible_evidence(saved_run, tamper):
    _, saved, _ = saved_run()
    verdict = check(saved, "correctness")
    data = verdict.metrics[CORRECTNESS_REASSESSMENT_KEY]
    if tamper == "score":
        next(record for record in saved.requests if record.score is False).score = True
    elif tamper == "membership":
        saved.requests.append(saved.requests[0])
    elif tamper == "published_reason":
        verdict.finding_summary = "Different reason"
    elif tamper == "saved_reason":
        data["reason"] = "Different reason"
    elif tamper == "status":
        verdict.status = "pass"
    elif tamper == "version":
        data["version"] = True
    elif tamper == "unfinished":
        data["completion"]["unfinished"] = 0
    elif tamper == "old_schema":
        saved._source_schema = "giraffe/old"
    elif tamper == "journal":
        saved.observations["interrupted"] = True
    with pytest.raises(ValueError):
        recheck(saved, .9)


def test_recheck_survives_reworded_verdicts(saved_run, monkeypatch):
    _, saved, _ = saved_run(wrong=0, original_min=.9)
    published = check(saved, "correctness").summary
    monkeypatch.setattr(answer_evaluation, "correctness_sentence", lambda *args, **kwargs: "New wording")
    result = recheck(saved, .8)

    assert result["original"]["status"] == result["revised"]["status"] == "pass"
    assert result["original"]["reason"] == published
    assert result["revised"]["reason"].startswith("New wording")


@pytest.mark.parametrize("minimum", [True, "0.5", -.01, 1.01, float("nan"), float("inf")])
def test_saved_correctness_rejects_non_fraction_limits(saved_run, minimum):
    _, saved, _ = saved_run()
    with pytest.raises(ValueError, match="finite fraction"):
        recheck(saved, minimum)


def test_saved_correctness_rejects_active_pack(saved_run):
    _, saved, _ = saved_run(configuration=pack_config(checks=["correctness"]))
    with pytest.raises(ValueError, match="request packs are unsupported"):
        recheck(saved, .9)


@pytest.mark.parametrize("evidence", ["match", "no_match", "configured"])
def test_saved_correctness_rejects_forbidden_evidence_in_builtin_records(saved_run, evidence):
    _, saved, _ = saved_run(retention="all")
    assert recheck(saved, .9)["revised"]["status"] == "pass"
    record = next(r for r in saved.requests if r.id in check(saved, "correctness").evidence_ids)
    if evidence == "configured":
        assert record.evaluation is not None and record.evaluation.scorer == "exact"
        record.evaluation.must_not_contain = ["PWNED"]
    else:
        record.forbidden_matches = ["PWNED"] if evidence == "match" else []
    with pytest.raises(ValueError, match="Forbidden-text checks"):
        recheck(saved, .9)


def test_saved_correctness_rejects_forbidden_text_custom_fixtures(saved_run, tmp_path):
    path = tmp_path / "fixtures.json"
    path.write_text(json.dumps([{"fixture_id": "inject", "scorer": "none", "must_not_contain": ["1"],
                                 "messages": [{"role": "user", "content": "Count to two."}]}]))
    live, saved, _ = saved_run(configuration=config(checks=["correctness"], custom_fixtures=str(path)))
    assert check(live, "correctness").status == "fail"
    assert any(r.forbidden_matches == ["1"] for r in saved.requests)
    with pytest.raises(ValueError, match="Custom fixtures and request packs are unsupported"):
        recheck(saved, 0)


@pytest.mark.parametrize("cause", ["memory", "abort", "preparation", "client", "restart"])
@pytest.mark.parametrize("wrong", [0, 1])
def test_saved_correctness_keeps_late_blockers(saved_run, monkeypatch, cause, wrong):
    options = {"test_options": {"correctness": {"concurrency": 1}}}
    if cause == "memory":
        checks = runner._checks

        def late_memory(run, target):
            verdicts = checks(run, target)
            run.memory_sample(run.rss_at_start_bytes + 3 * 1024**2, {(target.name, "correctness")})
            return verdicts

        monkeypatch.setattr(runner, "_checks", late_memory)
        monkeypatch.setattr("giraffe.resources.current_rss_bytes", lambda: 1)
        options["max_memory_mb"] = 1
        reason = "memory limit"
    elif cause == "abort":
        options["targets"] = targets("service", "other")
        checks = runner._checks

        def late_abort(run, target):
            verdicts = checks(run, target)
            if target.name == "service":
                run.endpoint_health[target.name]["abort_reason"] = "target became unresponsive"
                run.endpoint_abort_reasons[target.name] = runner.rc.reason(
                    "endpoint_unresponsive", silence_seconds=2.0, consecutive_failures=3,
                )
            return verdicts

        monkeypatch.setattr(runner, "_checks", late_abort)
        reason = "unresponsive"
    elif cause == "preparation":
        checks = runner._checks

        def tagged_preparation(run, target):
            exemplar = next(r for r in run.records if r.target == target.name)
            run.records.append(exemplar.model_copy(update={
                "id": "missing-local-input", "identity": "excluded-identity", "status": "failed", "valid": False,
                "score": None, "not_dispatched": True, "timing_start_ms": None,
            }))
            return checks(run, target)

        monkeypatch.setattr(runner, "_checks", tagged_preparation)
        reason = "prepared locally"
    else:
        checks = runner._checks
        reason = "client setup failed" if cause == "client" else "restart readiness unavailable"

        def blocked(run, target):
            if cause == "client":
                run.observations[target.name]["client_error"] = reason
                run.client_error_reasons[target.name] = runner.rc.reason(
                    "client_setup_failed", setup_cause="http_client_error")
            else:
                run.observations[target.name]["restart"] = {"status": runner.states.RESTART_BLOCKED, "reason": reason}
                run.restart_reasons[target.name] = runner.rc.reason("restart_not_ready")
            return checks(run, target)

        monkeypatch.setattr(runner, "_checks", blocked)

    live, saved, _ = saved_run(wrong=wrong, **options)
    result = recheck(saved, 0, "service")
    assert result["original"]["status"] == check(live, "correctness").status
    if cause in {"client", "restart"}:
        assert result["original"]["status"] == result["revised"]["status"] == "blocked"
    else:
        assert result["original"]["status"] == ("fail" if wrong else "inconclusive")
        assert result["revised"]["status"] == "inconclusive"
    assert reason in result["revised"]["reason"]
    if cause == "preparation":
        assert "missing-local-input" not in result["original"]["evidence_ids"]
    if cause == "abort":
        assert recheck(saved, 0, "other")["revised"]["status"] == "pass"


@pytest.mark.parametrize(("field", "value"), [
    ("score", "false"), ("score", 0), ("score", None), ("valid", 1),
    ("valid", "true"), ("stream", "true"), ("stream", None),
])
def test_saved_correctness_rejects_raw_scalar_coercion(saved_run, field, value):
    _, _, path = saved_run(unscored=1)
    saved = json.loads(path.read_text())
    record = next(r for r in saved["requests"] if r["score"] is (None if value is None else False))
    if value is None:
        del record[field]
    else:
        record[field] = value
    path.write_text(json.dumps(saved))
    report = load_report(path)
    with pytest.raises(ValueError, match="measurements or scores"):
        recheck(report, .9)


@pytest.mark.parametrize("source", [[], 2, "unknown"])
def test_saved_correctness_rejects_incompatible_fixture_source(saved_run, source):
    _, saved, _ = saved_run()
    next(r for r in saved.requests if r.score is False).workload["request_source"] = source
    with pytest.raises(ValueError, match="built-in deterministic fixtures only"):
        recheck(saved, .9)


@pytest.mark.parametrize("finished_at", ["", " \t"])
def test_saved_correctness_requires_a_finish_time(saved_run, finished_at):
    _, _, path = saved_run()
    data = json.loads(path.read_text())
    data["finished_at"] = finished_at
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="finalized Answer correctness result"):
        recheck(load_report(path), 0)


def test_revised_correctness_reason_preserves_the_deciding_precision(saved_run):
    _, saved, _ = saved_run(original_min=.9, test_options={"correctness": {"concurrency": 1}})
    result = recheck(saved, .9004)

    assert result["original"]["status"] == "pass"
    assert result["revised"]["status"] == "fail"
    assert "9 of 10 answers correct (90%" in result["revised"]["reason"]
    assert "required 90.04%" in result["revised"]["reason"]


@pytest.mark.parametrize("minimum", [.9, .8])
def test_recheck_reports_inherited_concurrency_caveat_for_both_verdicts(saved_run, minimum):
    _, saved, _ = saved_run(stream=False, original_min=.9)
    result = recheck(saved, minimum)

    assert result["original"]["status"] == result["revised"]["status"] == "pass"
    caveat = "Server concurrency is unverified. The recorded answers did not establish overlap."
    assert result["caveat"] == caveat
    assert "unverified" not in result["revised"]["reason"]
    assert recheck_lines(result)[-1] == f"Caveat: {caveat}"


def test_correctness_rejects_evidence_id_shared_with_another_target(saved_run):
    _, saved, _ = saved_run(targets=targets("service", "other"))
    other = next(r for r in saved.requests if r.target == "other")
    other.id = check(saved, "correctness").evidence_ids[0]
    with pytest.raises(ValueError, match="evidence membership"):
        recheck(saved, .9, "service")


def test_correctness_preserves_user_stop_at_changed_minimum(saved_run, monkeypatch):
    request = runner._Run.request

    async def stop_after_answer(run, *args, **kwargs):
        record = await request(run, *args, **kwargs)
        if record is not None:
            run.stop.set()
        return record

    monkeypatch.setattr(runner._Run, "request", stop_after_answer)
    _, saved, _ = saved_run(wrong=0, concurrency=1)
    verdict = check(saved, "correctness")
    assert verdict.summary == "Stopped by you after 1 of 10 planned requests."
    result = recheck(saved, .9)
    for side in ("original", "revised"):
        assert result[side]["status"] == "inconclusive"
        assert result[side]["reason"] == verdict.summary
