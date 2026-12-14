"""Per-request prompt timing is diagnostic even when the baseline is scored."""

import json

import pytest

from giraffe.caps import MAX_SANITIZE_STRING_CHARS
from giraffe.cli import load_report
from giraffe.models import PrefillEvidence
from giraffe.report_html import WRITTEN, write_report_html
from giraffe.reporting import compare_baseline, write_report
from giraffe.run_wire import api_report
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_host_memory import GIB, _record as host_memory_record
from tests.test_load_observations import record_request_counts
from tests.test_report_export import page_payload
from tests.test_reporting import make_report
from tests.test_workloads import config
from tests.virtual_clock import run_virtual


def timed_report(name, *, latency=100, count=1):
    report = make_report(name, latency=latency, count=count)
    for index, record in enumerate(report.requests):
        record.request_hash = f"{index:064x}"
        record.input_tokens = 60
        record.cached_prompt_tokens = 15
        record.sent = True
        record.dispatch_ms = index * 1000 + 100
        record.completed_ms = record.dispatch_ms + latency
        record.prefill = PrefillEvidence(source="llamacpp.timings", scope="per_request", duration_ms=2.5,
                                         processed_tokens=45, cached_tokens=15)
    record_request_counts(report)
    return report


@pytest.mark.parametrize("latency, verdict", [(80, "pass"), (300, "fail")])
def test_only_diagnostics_change_when_prefill_gets_slower(latency, verdict):
    before = timed_report("before", count=8)
    after = timed_report("after", latency=latency, count=8)
    after.requests[0].prefill.duration_ms = 8.25
    before.requests.reverse()
    measured = compare_baseline(after, before)
    rows = measured.baseline["targets"][0].pop("request_timings")
    # One sample even though both Serving and Correctness share this request.
    assert len(rows) == 8
    assert rows[0] == {
        "request_id": "after-0", "baseline_request_id": "before-0",
        "scenario": "warm", "fixture_id": "arithmetic-v1",
        "prefill_ms": {"baseline": 2.5, "current": 8.25, "delta": 5.75},
        "first_output_ms": {"baseline": 50, "current": latency / 2, "delta": latency / 2 - 50},
    }
    for record in before.requests + after.requests:
        record.prefill = None
    control = compare_baseline(after, before)
    assert measured.baseline == control.baseline
    assert measured.baseline["status"] == verdict
    assert measured.overall == control.overall
    assert measured.checks == control.checks


@pytest.mark.parametrize("changes,timing", [
    ({"prefill": None}, {}),
    ({"request_hash": None}, {}),
    ({"request_hash": "a" * 64}, {}),
    ({"status": "failed"}, {}),
    ({"stream": False}, {}),
    ({"scenario": "initial"}, {}),
    ({"traffic_rate_rps": 10}, {}),
    ({"workload": {"case_id": "different"}}, {}),
    ({"input_tokens": 99}, {}),
    ({"cached_prompt_tokens": 10}, {}),
    ({}, {"source": None}),
    ({}, {"duration_ms": None}),
    ({}, {"duration_ms": 0}),
    ({}, {"cached_tokens": None}),
    ({}, {"processed_tokens": None}),
    ({"input_tokens": 99}, {"processed_tokens": 99}),
    ({"cached_prompt_tokens": 16}, {"processed_tokens": 44, "cached_tokens": 16}),
])
def test_missing_or_incompatible_sample_is_not_compared(changes, timing):
    before, after = timed_report("before"), timed_report("after")
    record = before.requests[0]
    record.prefill = record.prefill.model_copy(update=timing)
    before.requests[0] = record.model_copy(update=changes)
    assert "request_timings" not in compare_baseline(after, before).baseline["targets"][0]


@pytest.mark.parametrize("change", ["timing_method", "target", "dedicated"])
def test_timings_require_matching_run_definitions_and_ordinary_requests(change):
    before, after = timed_report("before"), timed_report("after")
    if change == "timing_method":
        before.manifest["timing_measurement_version"] = 99
    elif change == "target":
        before.manifest["config"]["targets"][0]["model"] = "other"
    else:
        for run in (before, after):
            run.requests[0].check_ids = ["prefill"]
    assert "request_timings" not in compare_baseline(after, before).baseline["targets"][0]


def test_ambiguous_repeat_is_not_matched_by_completion_order_or_missing_timing():
    before, after = timed_report("before"), timed_report("after")
    before.requests.append(before.requests[0].model_copy(update={"id": "repeat", "prefill": None}))
    record_request_counts(before)
    assert "request_timings" not in compare_baseline(after, before).baseline["targets"][0]


def test_client_timing_can_be_unavailable_independently_of_prefill():
    before, after = timed_report("before"), timed_report("after")
    before.requests[0].first_output_ms = None
    after.requests[0].input_tokens = after.requests[0].cached_prompt_tokens = None
    row, = compare_baseline(after, before).baseline["targets"][0]["request_timings"]
    assert row["prefill_ms"]["delta"] == 0
    assert row["first_output_ms"] is None


async def replay_pair(*, concurrency=2):
    async def replay(ms_per_token, parallelism):
        with SimEndpoint(omit_usage=True, completion_metadata={"system_fingerprint": "b123-abc",
                         "timings": {"prompt_ms": ms_per_token * 45, "prompt_n": 45, "cache_n": 15}}) as endpoint:
            return await run_suite(config(
                endpoint, checks=["correctness"], request_source="request_pack", retention="none",
                concurrency=4, default_concurrency=parallelism,
                request_pack={"version": 1, "cases": [{
                    "fixture_id": "one", "messages": [{"role": "user", "content": "Copy exactly: OK"}],
                    "scorer": "exact", "expected": "OK"}]}))

    return await replay(.25, 2), await replay(.50, concurrency)


def test_changed_parallelism_excludes_repeated_pass_but_keeps_serial_control(monkeypatch):
    before, after = run_virtual(monkeypatch, replay_pair(concurrency=4))
    assert [sum(r.scenario == "pack_loaded" for r in run.requests) for run in (before, after)] == [2, 4]
    rows = compare_baseline(after, before).baseline["targets"][0]["request_timings"]
    assert [row["scenario"] for row in rows] == ["pack_control"]


def test_saved_question_replays_match_by_planned_position(monkeypatch, tmp_path):
    before, after = run_virtual(monkeypatch, replay_pair())
    before = load_report(write_report(before, tmp_path / "before"))
    before.requests.reverse()
    compared = load_report(write_report(compare_baseline(after, before), tmp_path / "after"))
    rows = compared.baseline["targets"][0]["request_timings"]
    assert sorted(row["scenario"] for row in rows) == ["pack_control", "pack_loaded", "pack_loaded"]
    old = {r.id: r for r in before.requests}
    new = {r.id: r for r in after.requests}
    for row in rows:
        record, previous = new[row["request_id"]], old[row["baseline_request_id"]]
        assert record.fixture_id == previous.fixture_id == "pack:one"
        if record.scenario == "pack_loaded":
            assert record.workload["request_index"] == previous.workload["request_index"]
        assert row["prefill_ms"]["delta"] == .25 * record.prefill.processed_tokens
    before.manifest["request_pack"]["sha256"] = "0" * 64
    assert "request_timings" not in compare_baseline(after, before).baseline["targets"][0]


@pytest.mark.parametrize(("change", "matched"), [
    ("header-case", True), ("empty-key", True), ("ignored-key", True), ("header", False), ("proxy", False),
])
def test_recorded_routing_bindings_are_compared_privately(change, matched):
    before, after = timed_report("before"), timed_report("after")
    left, right = (run.manifest["config"]["targets"][0] for run in (before, after))
    if change == "header-case":
        left["headers_env"] = {"X-Upstream": "PRIVATE_REFERENCE"}
        right["headers_env"] = {"x-upstream": "PRIVATE_REFERENCE"}
    elif change == "empty-key":
        right["api_key_env"] = ""
    elif change == "ignored-key":
        left["headers_env"] = right["headers_env"] = {"Authorization": "PRIVATE_REFERENCE"}
        left["api_key_env"], right["api_key_env"] = "IGNORED_BEFORE", "IGNORED_AFTER"
    elif change == "header":
        left["headers_env"] = {"X-Upstream": "PRIVATE_BEFORE"}
        right["headers_env"] = {"x-upstream": "PRIVATE_AFTER"}
    else:
        after.manifest["config"]["proxy"] = "http://private-proxy.example:8080"
    target, = compare_baseline(after, before).baseline["targets"]
    assert bool(target.get("request_timings")) is matched
    if not matched:
        assert target["request_timing_exclusions"] == {"endpoint_traffic_differs": 1}
    assert "PRIVATE_" not in str(target)
    assert "private-proxy" not in str(target)


@pytest.mark.parametrize(("change", "matched"), [
    ("later-idle", True), ("later-work", True), ("other-origin", True),
    ("overlaps-changed", False), ("changed-peer-payload", False), ("earlier-work", False),
    ("later-preflight", False), ("unknown-counts", False),
])
def test_only_relevant_recorded_endpoint_traffic_qualifies(change, matched):
    before, after = timed_report("before"), timed_report("after")
    for run in (before, after):
        targets = run.manifest["config"]["targets"]
        if change != "later-idle" or run is after:
            targets.append(dict(targets[0], name="peer", url=(
                "http://other.example/v1" if change == "other-origin" else "http://localhost:8000/peer")))
        if change in {"overlaps-changed", "changed-peer-payload"} or (
                run is after and change in {"later-work", "earlier-work", "other-origin"}):
            start = 150
            if (change == "later-work" or change == "overlaps-changed" and run is before):
                start = 201
            elif change == "earlier-work":
                start = 10
            run.requests.append(run.requests[0].model_copy(update={
                "id": f"{run.run_id}-peer", "target": "peer", "prefill": None,
                "request_hash": "a" * 64 if change == "changed-peer-payload" and run is after else "b" * 64,
                "dispatch_ms": start, "completed_ms": start + 20,
            }))
        record_request_counts(run)
    if change == "later-preflight":
        counts = after.observations["request_counts"]
        for row in (counts, counts["targets"]["peer"]):
            row.update(sent=row["sent"] + 1, budget_exempt=1, budget_exempt_by_reason={"preflight": 1})
    elif change == "unknown-counts":
        before.observations.pop("request_counts")
    target = compare_baseline(after, before).baseline["targets"][0]
    assert bool(target.get("request_timings")) is matched
    if not matched:
        assert target["request_timing_exclusions"] == {
            "endpoint_traffic_unavailable" if change == "unknown-counts" else "endpoint_traffic_differs": 1,
        }


@pytest.mark.parametrize("overlap", [False, True])
def test_prior_work_order_only_uses_established_serial_relationships(overlap):
    before, after = timed_report("before"), timed_report("after")
    for run in (before, after):
        for index, prompt in enumerate(("a", "b") if run is before else ("b", "a")):
            start = index * 20
            run.requests.append(run.requests[0].model_copy(update={
                "id": f"{run.run_id}-{prompt}", "prefill": None, "request_hash": prompt * 64,
                "dispatch_ms": start, "completed_ms": start + (30 if overlap else 10),
            }))
        record_request_counts(run)
    target, = compare_baseline(after, before).baseline["targets"]
    assert bool(target.get("request_timings")) is overlap


@pytest.mark.parametrize(("start", "finish", "unexpected_reason"), [
    (150, 170, "endpoint_traffic_differs"),
    (10, 25, "endpoint_traffic_differs"),
    (510, None, None),
    (150, None, "endpoint_traffic_unavailable"),
])
def test_peer_failures_and_incomplete_intervals_are_scoped(start, finish, unexpected_reason):
    before, after = timed_report("before"), timed_report("after")
    for run in (before, after):
        run.requests.append(run.requests[0].model_copy(update={
            "id": f"{run.run_id}-peer", "scenario": "warmup", "prefill": None,
            "dispatch_ms": start, "completed_ms": finish if run is after else start + 20,
            "http_status": 429 if run is after else 200,
            "status": "failed" if run is after else "completed",
        }))
        record_request_counts(run)
    target, = compare_baseline(after, before).baseline["targets"]
    assert bool(target.get("request_timings")) is (unexpected_reason is None)
    if unexpected_reason:
        assert target["request_timing_exclusions"] == {unexpected_reason: 1}


def test_changed_overlap_between_earlier_requests_prevents_match():
    before, after = timed_report("before"), timed_report("after")
    for run in (before, after):
        for index, prompt in enumerate(("a", "b")):
            start = 10 + index * 20
            run.requests.append(run.requests[0].model_copy(update={
                "id": f"{run.run_id}-{prompt}", "prefill": None, "request_hash": prompt * 64,
                "dispatch_ms": start,
                "completed_ms": 35 if run is after and index == 0 else start + 10,
            }))
        record_request_counts(run)
    target, = compare_baseline(after, before).baseline["targets"]
    assert "request_timings" not in target
    assert target["request_timing_exclusions"] == {"endpoint_traffic_differs": 1}


def test_evaluation_error_does_not_prevent_timing_match():
    before, after = timed_report("before"), timed_report("after")
    after.requests[0].evaluation_error = "Could not score the answer"
    target, = compare_baseline(after, before).baseline["targets"]
    assert target["request_timings"][0]["prefill_ms"]["delta"] == 0


def test_client_timing_must_fit_within_the_request():
    before, after = timed_report("before"), timed_report("after")
    after.requests[0].first_output_ms = 999
    target, = compare_baseline(after, before).baseline["targets"]
    assert target["request_timings"][0]["prefill_ms"]["delta"] == 0
    assert target["request_timings"][0]["first_output_ms"] is None


@pytest.mark.parametrize("changed_plan", [False, True])
def test_measurement_clock_is_independent_of_run_relative_readiness(changed_plan):
    before, after = timed_report("before"), timed_report("after", latency=80)
    before.requests[0].workload = {"request_sequence": 7, "ready_ms": 10}
    after.requests[0].workload = {"request_sequence": 8 if changed_plan else 7, "ready_ms": 11}

    target, = compare_baseline(after, before).baseline["targets"]
    if changed_plan:
        assert "request_timings" not in target
        assert target["request_timing_exclusions"] == {"request_work_differs": 1}
    else:
        row, = target["request_timings"]
        # The raw client first-answer timer remains independent of user wait.
        assert row["first_output_ms"] == {"baseline": 50, "current": 40, "delta": -10}


@pytest.mark.parametrize(("latency", "verdict"), [(80, "pass"), (300, "fail")])
def test_request_timings_and_host_memory_keep_independent_baseline_evidence(latency, verdict):
    before = timed_report("before", count=8)
    after = timed_report("after", latency=latency, count=8)
    for report, ram in ((before, 21 * GIB), (after, 18 * GIB)):
        report.observations["targets"] = {"local": {"host_memory": host_memory_record(ram, 2 * GIB)}}

    record = after.requests[0]
    record.prefill.duration_ms = 8.25
    measured = compare_baseline(after, before)
    saved_target, = measured.baseline["targets"]
    public_target, = api_report(measured)["baseline"]["targets"]
    assert public_target["request_timings"] == saved_target["request_timings"]
    assert public_target["request_timings"][0]["prefill_ms"] == {"baseline": 2.5, "current": 8.25, "delta": 5.75}
    assert public_target["host_memory"]["metrics"]["ram"]["difference_bytes"] == -3 * GIB
    assert "workload" not in public_target["host_memory"]["current"]["window"]

    record.prefill.processed_tokens = 44
    record.prefill.cached_tokens = record.cached_prompt_tokens = 16
    changed = compare_baseline(after, before)
    changed_target, = changed.baseline["targets"]
    assert changed_target["request_timings"] == saved_target["request_timings"][1:]
    assert changed_target["request_timing_exclusions"] == {"prefill_evidence_unavailable": 1}
    diagnostic_keys = {"request_timings", "request_timing_exclusions"}
    assert ({key: value for key, value in changed_target.items() if key not in diagnostic_keys}
            == {key: value for key, value in saved_target.items() if key not in diagnostic_keys})
    assert changed.baseline["status"] == measured.baseline["status"] == verdict
    assert changed.checks == measured.checks
    assert changed.overall == measured.overall


def test_public_timings_project_saved_fields_before_api_and_html(tmp_path):
    before, after = timed_report("before", count=8), timed_report("after", count=8, latency=80)
    after.requests[0].prefill.duration_ms = 8.25
    path = write_report(compare_baseline(after, before), tmp_path)
    raw = json.loads(path.read_text())
    target, = raw["baseline"]["targets"]
    rows = target["request_timings"]
    rows[7]["first_output_ms"] = {"baseline": 0, "current": 0.3, "delta": 0.30000000000004}
    rows[7]["prefill_ms"] = {"baseline": 0.00004, "current": 0.00014, "delta": 0.00010}
    expected = [rows[0].copy(), {**rows[2], "first_output_ms": None}, rows[7].copy()]
    rows[0] = {**rows[0], "request_hash": "private-fingerprint", "prompt": "private-prompt",
               "prefill_ms": {**rows[0]["prefill_ms"], "private": "private-metric-context"}}
    rows[1]["prefill_ms"]["baseline"] = float("inf")
    rows[2]["first_output_ms"]["delta"] = True
    rows[3]["fixture_id"] = {"text": "private-fixture"}
    rows[4]["scenario"] = "x" * (MAX_SANITIZE_STRING_CHARS + 1)
    rows[5]["prefill_ms"] = {**rows[7]["prefill_ms"], "delta": -0.00010}
    rows[6]["prefill_ms"] = {"baseline": 0, "current": 2.5, "delta": 2.5}
    rows.append({"prompt": "private-malformed-row"})
    target["request_timing_exclusions"] = {
        "prefill_evidence_unavailable": 2, "endpoint_traffic_unavailable": 2**53,
        "endpoint_traffic_differs": {"private": "private-exclusion"},
        "comparison_settings_differ": False, "unknown_reason": "private-unknown-reason",
    }
    path.write_text(json.dumps(raw))

    saved = load_report(path)
    wire = api_report(saved)
    projected, = wire["baseline"]["targets"]
    assert projected["request_timings"] == expected
    assert projected["request_timing_exclusions"] == {"prefill_evidence_unavailable": 2}
    assert write_report_html(tmp_path).status == WRITTEN
    html = page_payload((tmp_path / "report.html").read_text())
    assert html["detail"]["report"]["baseline"]["targets"] == wire["baseline"]["targets"]


@pytest.mark.parametrize("forbidden", [False, True], ids=["expected_choice", "forbidden_text"])
def test_saved_choice_and_exact_pack_keep_timing_until_the_scoring_plan_changes(monkeypatch, tmp_path, forbidden):
    choice_prompt = "Which is prime? A. 4 B. 5 C. 6"
    answer = "B, because PWNED" if forbidden else "A, because B is wrong"
    scoring = {"expected": "B"}
    if forbidden:
        scoring["must_not_contain"] = ["PWNED"]
    changed_scoring = (scoring | {"must_not_contain": ["OTHER"]}) if forbidden else {"expected": "A"}

    async def run_pack(duration, scoring):
        with SimEndpoint(omit_usage=True, completion_metadata={"system_fingerprint": "b123-abc",
                         "timings": {"prompt_ms": duration, "prompt_n": 45, "cache_n": 15}}) as endpoint:
            normal_answer = endpoint._answer
            with monkeypatch.context() as patch:
                patch.setattr(endpoint, "_answer", lambda prompt: answer if choice_prompt in prompt else normal_answer(prompt))
                report = await run_suite(config(
                    endpoint, checks=["correctness"], default_concurrency=1, retention="none",
                    limits={"min_correctness": 1}, request_source="request_pack",
                    request_pack={"version": 1, "cases": [
                        {"fixture_id": "prime", "messages": [{"role": "user", "content": choice_prompt}],
                         "scorer": "choice", **scoring},
                        {"fixture_id": "exact", "messages": [{"role": "user", "content": "Copy exactly: OK"}],
                         "scorer": "exact", "expected": "OK"},
                    ]},
                ))
            return report, endpoint.requests

    async def replay():
        return await run_pack(2.5, scoring), await run_pack(8.25, scoring), await run_pack(8.25, changed_scoring)

    (before, old_payloads), (after, new_payloads), (regraded, regraded_payloads) = run_virtual(monkeypatch, replay())
    assert old_payloads == new_payloads == regraded_payloads
    before = load_report(write_report(before, tmp_path / "before"))
    matched = load_report(write_report(compare_baseline(after, before), tmp_path / "matched"))
    rows = {row["request_id"]: row for row in matched.baseline["targets"][0]["request_timings"]}
    pack_requests = [record for record in matched.requests if record.scenario in {"pack_control", "pack_loaded"}]
    assert set(rows) == {record.id for record in pack_requests}
    assert len(pack_requests) == 4
    for record in pack_requests:
        assert record.valid and record.output == ""
        assert (record.prefill.processed_tokens, record.prefill.cached_tokens) == (45, 15)
        choice = record.fixture_id == "pack:prime"
        assert record.score is (not choice)
        assert record.choice_diagnostic == ("wrong_option" if choice and not forbidden else None)
        assert record.forbidden_matches == (["PWNED"] if choice and forbidden else None)
        assert rows[record.id]["prefill_ms"] == {"baseline": 2.5, "current": 8.25, "delta": 5.75}

    regraded = load_report(write_report(regraded, tmp_path / "regraded"))
    regraded_pack = [record for record in regraded.requests if record.scenario in {"pack_control", "pack_loaded"}]
    assert [record.score for record in regraded_pack] == [True] * 4
    for record in regraded_pack:
        choice = record.fixture_id == "pack:prime"
        assert record.choice_diagnostic is None
        assert record.forbidden_matches == ([] if choice and forbidden else None)
    target, = compare_baseline(regraded, before).baseline["targets"]
    assert "request_timings" not in target
    assert target["request_timing_exclusions"] == {"comparison_settings_differ": 4}
