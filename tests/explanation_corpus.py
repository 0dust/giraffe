"""Replay the same requests against main and the candidate without importing new reason codes."""

import pytest

from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.models import Target
from giraffe.performance import build_performance
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_concurrent_load import configuration
from tests.test_multi_user import settings
from tests.test_multi_user_scenarios import PROFILE
from tests.test_workloads import config
from tests.virtual_clock import run_virtual


def load(endpoint):
    return configuration(targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}], load={
        "combinations": {"selected": ["short_short", "short_long"]},
        "patterns": {"concurrent": {"levels": [1, 2]}, "constant": {"enabled": True}, "rates": [2, 4]},
    })


def arrivals(endpoint, *, bursts=False, **limits):
    plan = {"requests_per_second": 20, "activations": {"user-02": .1}}
    if bursts:
        plan["bursts"] = [{"user_id": "user-01", "at_seconds": .05, "requests": 3}]
    users = settings(levels=[2], scenarios=["arrivals"], duration_seconds=.2, profile=PROFILE, arrivals=plan)
    return users.model_copy(update={"targets": [Target(name="service", model="fake-model", url=endpoint.url)],
                                    "concurrency": 8, **limits})


def sessions(endpoint):
    turns = [f"Copy exactly, with no extra text:\nword{i}" for i in range(4)]
    return config(endpoint, checks=["sessions"], sessions={
        "profile": "performance", "modes": ["live"], "sessions": 2, "concurrency": 2, "max_tokens": 32,
        "workloads": [{"name": "copy", "turns": turns}],
    })


def simulate(workload, *, delay=.15, cap=None, omit_usage=False, **options):
    async def run():
        with SimEndpoint(first_token_delay=delay, chunk_delay=.005, omit_usage=omit_usage) as endpoint:
            return await run_suite(workload(endpoint, **options))

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("GIRAFFE_SCHEDULE_SEED", raising=False)
        patch.delenv("GIRAFFE_SIM_JITTER_SEED", raising=False)
        if cap is not None:
            patch.setattr("giraffe.client._MAX_CONTENT_READS", cap)
        return run_virtual(patch, run())


def recovered(report, directory):
    directory.mkdir()
    writer = EvidenceWriter(directory, {"config": report.manifest["config"]}, run_id="pending")
    try:
        for request in report.requests:
            writer.record_finished(request)
    finally:
        writer.close()
    result = recover_evidence(directory, {"run_id": "pending"})
    assert len(result.requests) == len(report.requests)
    return result


def scenarios(tmp_path):
    stages = simulate(load, delay=.31)
    windows = stages.performance["targets"][0]["windows"]
    assert len({w["cohort_id"] for w in windows if w["kind"] == "stage"}) == 2
    assert len([w for w in windows if w["kind"] == "stage"]) == 8
    yield "load", stages
    yield "recovered-load", recovered(stages, tmp_path / "load")
    for bursts in (False, True):
        users = simulate(arrivals, bursts=bursts)
        schedule = users.observations["targets"]["service"]["schedule_transitions"]
        assert [s["intended_rate_rps"] for s in schedule if s["kind"] == "arrival_rate"] == [20, 40]
        yield "bursts" if bursts else "staggered", users
    yield "no-usage", simulate(arrivals, omit_usage=True)
    yield "non-streamed", simulate(arrivals, stream=False)
    timeout = simulate(arrivals, request_timeout_seconds=.12)
    assert any(r.status == "timeout" for r in timeout.requests)
    yield "timeout", timeout
    for limit, value in (("max_duration_seconds", .29), ("max_requests", 3)):
        stopped = simulate(arrivals, **{limit: value})
        assert limit in stopped.limits_reached
        yield limit, stopped

    yield "sessions", simulate(sessions)
    # Lower the real client limit. Each first turn has a single token. The
    # subsequent answers reach the cap and have no first-to-last interval.
    mixed = simulate(sessions, cap=1)
    turns = [r for r in mixed.requests if "sessions" in r.check_ids]
    assert any(r.output_tokens == 1 and not r.read_timestamps_truncated for r in turns)
    assert any(r.output_tokens > 1 and r.read_timestamps_truncated for r in turns)
    yield "mixed", mixed
    yield "recovered-mixed", recovered(mixed, tmp_path / "sessions")
    capped = simulate(sessions, cap=0)
    assert all(r.read_timestamps_truncated for r in capped.requests)
    yield "all-capped", capped


def explanation(row):
    return [row["state"], row.get("cause"), row.get("full_reason") or row.get("reason"),
            row.get("full_action") or row.get("action")]


def snapshot(tmp_path):
    rows = {}
    for name, report in scenarios(tmp_path):
        for entry in report.performance["available_targets"]:
            target = entry["target"]
            windows = build_performance(report, target=target)["targets"][0]["windows"]
            for window in windows:
                key = window["id"]
                result = build_performance(report, target=target, window=key)["targets"][0]["summaries"][key]
                for metric, row in result["metrics"].items():
                    if row["value"] is None:
                        rows[f"{name}|{target}|{key}|{metric}"] = explanation(row)
                # The same row is also shown in sections and distributions.
                for metric, row in result["distributions"].items():
                    if row["value"] is None:
                        assert explanation(row) == explanation(result["metrics"][metric])
    return rows
