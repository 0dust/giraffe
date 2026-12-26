"""Contracts for provenance, observations, estimates, and judging evidence."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from giraffe import context_workload, deployment, judging, local_tokenizer, planning, runner, states
from giraffe.fixtures import builtin_fixtures
from tests.strict_helpers import take_violations
from tests.test_judging import configuration, fixture, record, transport
from tests.test_local_tokenizer import _context_run, run_and_target
from tests.test_model_residency import config as residency_config
from tests.test_model_residency import inventory
from tests.test_planning import load_config
from tests.virtual_clock import run_virtual

VOCABULARIES = {
    "tokenizer_sources": (
        "target_model", "remembered_mapping", "server_model_root", "hub_resolution",
        "builtin_fallback", "configured", "builtin",
    ),
    "tokenizer_calibration_statuses": ("calibrated", "unavailable"),
    "tokenizer_calibration_reasons": (
        "tokenizer_unavailable", "minimum_prompt_length", "input_sizing_unavailable", "context_window_exceeded",
    ),
    "residency_states": ("unknown", "resident", "not_resident"),
    "residency_phases": ("before_preparation", "after_preparation"),
    "plan_confidence": ("low", "medium", "high"),
    "judging_stop_reasons": ("cancelled", "phase_deadline"),
    "judge_vote_error_reasons": (
        "cancelled", "phase_deadline", "not_evaluated", "timeout", "http_error", "request_failed",
        "truncated_response", "invalid_completion", "invalid_verdict", "client_initialization",
    ),
}


@pytest.mark.parametrize("key,values", VOCABULARIES.items(), ids=tuple(VOCABULARIES))
def test_description_exposes_declared_values(key, values):
    assert getattr(states, key.upper()) == values
    assert states.describe()[key] == list(values)


@pytest.mark.parametrize(("guard", "args", "message"), [
    ("check_tokenizer_source", ("new",), "Undeclared tokenizer source: 'new'"),
    ("check_tokenizer_calibration", ("new", None), "Undeclared tokenizer calibration: 'new' / None"),
    ("check_tokenizer_calibration", ("calibrated", "new"), "Undeclared tokenizer calibration: 'calibrated' / 'new'"),
    ("check_residency_state", ("new",), "Undeclared residency state: 'new'"),
    ("check_plan_confidence", ("new",), "Undeclared plan confidence: 'new'"),
    ("check_judging_stop_reason", ("new",), "Undeclared judging stop reason: 'new'"),
    ("check_judge_vote_error_reason", ("new",), "Undeclared judge vote error reason: 'new'"),
])
@pytest.mark.parametrize("strict", [False, True])
def test_guards_warn_and_record_only_in_strict_mode(guard, args, message, strict, monkeypatch, caplog):
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", strict)
    getattr(states, guard)(*args)
    assert take_violations() == ([message] if strict else [])
    assert caplog.record_tuples == [("giraffe.states", logging.WARNING, message)]


def test_declared_values_warn_and_record_nothing(caplog):
    for value in VOCABULARIES["tokenizer_sources"]:
        states.check_tokenizer_source(value)
    for status in VOCABULARIES["tokenizer_calibration_statuses"]:
        for reason in (None, *VOCABULARIES["tokenizer_calibration_reasons"]):
            states.check_tokenizer_calibration(status, reason)
    for value in VOCABULARIES["residency_states"]:
        states.check_residency_state(value)
    for value in VOCABULARIES["plan_confidence"]:
        states.check_plan_confidence(value)
    for value in (None, *VOCABULARIES["judging_stop_reasons"]):
        states.check_judging_stop_reason(value)
    for value in VOCABULARIES["judge_vote_error_reasons"]:
        states.check_judge_vote_error_reason(value)
    assert take_violations() == []
    assert caplog.records == []


def test_automatic_tokenizer_fallback_records_undeclared_source(monkeypatch):
    cfg = residency_config()
    cfg.checks = ["context"]
    target = cfg.targets[0]

    async def verify(name, *, allow_download=True):
        if name != local_tokenizer.BUILTIN:
            raise local_tokenizer.TokenizerUnavailable("No local tokenizer")
        return {"chat_template": False}

    async def no_hub_match(name):
        assert name == target.model
        return None

    monkeypatch.setattr(local_tokenizer, "_remembered_alias", lambda _: None)
    monkeypatch.setattr(local_tokenizer, "_verify_tokenizer", verify)
    monkeypatch.setattr(local_tokenizer, "resolve_hub_name", no_hub_match)

    run_virtual(monkeypatch, local_tokenizer.ensure_tokenizers(cfg, include_server_metadata=False))
    assert target._tokenizer_setup["tokenizer"] == "builtin"
    assert target._tokenizer_setup["source"] == "builtin_fallback"
    assert take_violations() == []

    target._tokenizer_setup = {}
    monkeypatch.setattr(states, "TOKENIZER_SOURCE_BUILTIN_FALLBACK", "new_source")
    run_virtual(monkeypatch, local_tokenizer.ensure_tokenizers(cfg, include_server_metadata=False))
    assert target._tokenizer_setup["source"] == "new_source"
    assert take_violations() == ["Undeclared tokenizer source: 'new_source'"]


async def test_calibration_records_undeclared_saved_source():
    run, target, _ = run_and_target()
    target._tokenizer_setup = {"source": "new_source"}
    run._tokenizer_unavailable = {target.tokenizer: "Cached failure"}

    result = await local_tokenizer.prepare_messages(run, target, "load", lambda n: [], 100)

    assert result["tokenizer_source"] == "new_source"
    assert take_violations() == ["Undeclared tokenizer source: 'new_source'"]


@pytest.mark.parametrize("failure", ["cached", "budget", "worker"])
def test_unavailable_calibration_records_undeclared_reason(monkeypatch, failure):
    run, target, _ = run_and_target()
    if failure == "cached":
        run._tokenizer_unavailable = {target.tokenizer: "Cached failure"}
    elif failure == "budget":
        run._tokenizer_preparation_seconds = {target.name: local_tokenizer.TARGET_PREPARATION_TIMEOUT_SECONDS}
    else:
        async def fail(*args, **kwargs):
            raise OSError("Worker unavailable")

        monkeypatch.setattr(local_tokenizer, "_start_worker", fail)

    monkeypatch.setattr(states, "TOKENIZER_CALIBRATION_REASON_TOKENIZER_UNAVAILABLE", "new_reason")
    result = run_virtual(monkeypatch, local_tokenizer.prepare_messages(run, target, "load", lambda n: [], 100))

    assert result["status"] == "unavailable"
    assert result["reason_code"] == "new_reason"
    assert result["reason"]
    assert result["request_ids"] == []
    assert take_violations() == ["Undeclared tokenizer calibration: 'unavailable' / 'new_reason'"]


@pytest.mark.parametrize("reason,violations", [
    ("context_window_exceeded", []),
    ("new_reason", ["Undeclared tokenizer calibration: 'unavailable' / 'new_reason'"]),
])
async def test_context_window_override_records_its_final_reason(monkeypatch, reason, violations):
    cfg, run = _context_run(2048, 409)
    target = cfg.targets[0]
    available = cfg.context_limit - cfg.max_output_tokens

    async def minimum_exceeds_window(*args, **kwargs):
        return dict(status="unavailable", reason="Input sizing failed", reason_code="input_sizing_unavailable",
                    input_tokens=available + 1, filler_chars=0)

    monkeypatch.setattr(local_tokenizer, "prepare_messages", minimum_exceeds_window)
    monkeypatch.setattr(states, "TOKENIZER_CALIBRATION_REASON_CONTEXT_WINDOW_EXCEEDED", reason)
    assert await context_workload.prepare_context_fixtures(run, target, cfg, builtin_fixtures(cfg)["context"]) == []
    calibration = run.observations[target.name]["context_calibration"]
    preparation, = calibration["preparations"]
    assert preparation["status"] == calibration["status"] == "unavailable"
    assert preparation["reason_code"] == reason
    assert take_violations() == violations


def test_residency_records_undeclared_states(monkeypatch):
    cfg = residency_config()
    target = cfg.targets[0]
    calls = inventory(monkeypatch, {"models": [{"model": "tiny"}]})

    with monkeypatch.context() as patch:
        patch.setattr(states, "RESIDENCY_UNKNOWN", "new_state")
        assert deployment.unknown_residency(target, "Not observed")["state"] == "new_state"
        assert take_violations() == ["Undeclared residency state: 'new_state'"]

    monkeypatch.setattr(states, "RESIDENCY_RESIDENT", "new_state")
    result = run_virtual(monkeypatch, deployment.model_residency(target, cfg))

    assert result["state"] == "new_state"
    assert result["collected_at"]
    assert [request.url.path for request in calls] == ["/api/ps"]
    assert take_violations() == ["Undeclared residency state: 'new_state'"]


@pytest.mark.parametrize("finish,confidence", [(1, "high"), (5, "medium"), (30, "low")])
def test_plan_confidence_demotes_wide_range(finish, confidence):
    result = planning.request_plan(load_config(duration=10, finish=finish))
    assert result["confidence"] == confidence
    span = result["estimated_high_seconds"] - result["estimated_low_seconds"]
    assert (span > result["estimated_seconds"]) == (confidence == "low")
    if confidence == "low":
        assert result["confidence_details"]["insufficient_observations"] == [
            "The combined duration range is too wide for medium confidence."
        ]


def test_plan_records_undeclared_confidence(monkeypatch):
    monkeypatch.setattr(states, "PLAN_CONFIDENCE_LOW", "new_confidence")
    result = planning.request_plan(load_config(duration=10, finish=30))
    assert not result["unknown_time_components"]
    assert result["confidence"] == "new_confidence"
    assert take_violations() == ["Undeclared plan confidence: 'new_confidence'"]


@pytest.mark.parametrize("cancel,expected", [(True, "cancelled"), (False, "phase_deadline")])
def test_judging_preserves_stop_reason_in_summary_progress_and_vote(monkeypatch, cancel, expected):
    stop = asyncio.Event()
    started = asyncio.Event()

    async def handler(_request):
        started.set()
        if cancel:
            stop.set()
        await asyncio.Event().wait()

    clients = transport(monkeypatch, handler)
    item, events = record(), []
    summary = run_virtual(monkeypatch, judging.judge_records(
        configuration(max_duration_seconds=.02), [item], [fixture()],
        stop_event=stop, progress=events.append,
    ))

    assert summary["stop_reason"] == events[-1]["stop_reason"] == expected
    assert events[-1]["event"] == "judging_finished"
    assert [vote.error_category for vote in item.judgement.votes] == [expected]
    assert item.judgement.status == "inconclusive"
    assert started.is_set()
    client, = clients
    assert client.is_closed


async def test_judging_summary_records_undeclared_stop_reason(monkeypatch):
    stop = asyncio.Event()
    stop.set()
    monkeypatch.setattr(states, "JUDGING_STOP_CANCELLED", "new_reason")
    # The same reason also populates unfinished votes. Exercise the summary guard on its own.
    monkeypatch.setattr(states, "JUDGE_VOTE_ERROR_REASONS", (*states.JUDGE_VOTE_ERROR_REASONS, "new_reason"))
    summary = await judging.judge_records(configuration(), [record()], [fixture()], stop_event=stop)
    assert summary["stop_reason"] == "new_reason"
    assert take_violations() == ["Undeclared judging stop reason: 'new_reason'"]


def test_runner_cancellation_fallback_records_undeclared_stop_reason(monkeypatch):
    async def cancel_evaluator():
        evaluation = asyncio.create_task(asyncio.Event().wait())
        evaluation.cancel()
        await asyncio.gather(evaluation, return_exceptions=True)
        return await runner._stop_judging(evaluation, run)

    run = SimpleNamespace(stop=asyncio.Event(), pack_specs=[fixture()], records=[record()], config=configuration())
    monkeypatch.setattr(states, "JUDGING_STOP_CANCELLED", "new_reason")
    summary = run_virtual(monkeypatch, cancel_evaluator())
    assert run.stop.is_set()
    assert summary["stop_reason"] == "new_reason"
    assert take_violations() == ["Undeclared judging stop reason: 'new_reason'"]
