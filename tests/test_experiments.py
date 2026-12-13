"""Deterministic paired analysis against saved Load reports."""

import json
import random

import pytest

from giraffe.experiments import compare_pairs
from giraffe.reporting import compare_baseline
from giraffe.states import OUTCOME_COUNTING_VERSION
from giraffe.telemetry import derive_server_metrics
from tests.test_load_observations import make_report, record_request_counts


def _report(run_id, minute, **values):
    report = make_report(run_id=run_id, **values)
    report.started_at = f"2026-12-12T10:{minute:02}:00+00:00"
    report.finished_at = f"2026-12-12T10:{minute:02}:05+00:00"
    report.manifest.update(
        outcome_counting_version=OUTCOME_COUNTING_VERSION,
        fixture_pack={"version": "fixture", "workload_fixture_sha256": "a" * 64},
        run_location={"hostname": "fixture"}, load_shape={},
    )
    return report


def _save(tmp_path, report):
    path = tmp_path / f"{report.run_id}.json"
    path.write_text(report.model_dump_json())
    return str(path)


def _compare(*pairs):
    return compare_pairs(list(pairs), target="local", point_id="point")


def test_identical_repeated_runs_and_reversed_pair(tmp_path):
    paths = [_save(tmp_path, _report(str(i), i)) for i in range(4)]
    result = _compare(("AB", paths[0], paths[1]), ("BA", paths[3], paths[2]))
    assert result["summary"]["matched"] == 2
    assert result["summary"]["orders"] == {
        order: {"attempted": 1, "matched": 1, "invalid": 0} for order in ("AB", "BA")
    }
    for pair in result["pairs"]:
        assert pair["status"] == "matched", pair["reasons"]
        assert pair["baseline"]["point"]["baseline_acceptance"] == "pass"
        changes = pair["deltas"]
        assert changes["completed_requests_per_second"] == changes["completion_p95_ms"] == 0
        assert changes["correct_work_per_second"] == 0
        assert pair["group_deltas"]["short_short"]["correct_work_per_second"] == 0
    assert result["pairs"][1]["a"]["run_id"] == "3"
    assert result["pairs"][1]["b"]["run_id"] == "2"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("pattern", ["constant", "bursts"])
@pytest.mark.parametrize("changed_schedule", [False, True])
def test_burst_schedule_is_part_of_load_point_identity(tmp_path, pattern, changed_schedule):
    a, b = (_report(name, minute, pattern=pattern) for minute, name in enumerate("ab"))
    a_point, b_point = (run.checks[0].metrics["points"][0] for run in (a, b))
    a_point["bursts"] = {"enabled": True, "size": 2, "first_seconds": 0.0, "gap_seconds": 1.0}
    b_point["bursts"] = dict(reversed(list(a_point["bursts"].items())))
    if changed_schedule:
        b_point["bursts"]["gap_seconds"] = 2.0

    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    if changed_schedule:
        assert pair["status"] == "invalid"
        assert pair["deltas"] is None
        assert "The selected Load conditions differ." in pair["reasons"]
    else:
        assert pair["status"] == "matched", pair["reasons"]
        assert pair["deltas"]["completed_requests_per_second"] == 0

    target, = compare_baseline(b, a).baseline["targets"]
    points = target["load_test"]["points"]
    assert len(points) == (2 if changed_schedule else 1)
    assert sum(row["baseline"] is not None and row["current"] is not None for row in points) == (
        0 if changed_schedule else 1
    )


@pytest.mark.parametrize(("malformed", "reason"), [
    ("finished_at", "The saved report does not record a finished run"),
    ("status", "Saved Load observations are invalid."),
])
def test_invalid_saved_side_keeps_later_pairs(tmp_path, malformed, reason):
    a, b, c, d = [_report(name, minute) for minute, name in enumerate("abcd")]
    if malformed == "finished_at":
        b.finished_at = " "
    else:
        b.checks[0].metrics["points"][0]["status"] = {}

    result = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)),
                      ("AB", _save(tmp_path, c), _save(tmp_path, d)))
    broken, healthy = result["pairs"]
    assert broken["status"] == "invalid"
    assert broken["a"]["observation"] is not None
    assert broken["b"]["observation"] is None
    assert broken["deltas"] is None
    assert f"B: {reason}" in broken["reasons"]
    assert healthy["status"] == "matched", healthy["reasons"]


def test_nonempty_unparseable_timestamps_warn_without_invalidating_pair(tmp_path):
    a, b = _report("a", 0), _report("b", 1)
    a.finished_at = "legacy timestamp"
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert "Saved timestamps do not verify the declared order." in pair["warnings"]


def test_unfinished_report_still_identifies_a_reused_run(tmp_path):
    a, b, c = [_report(name, minute) for minute, name in enumerate("abc")]
    b_path = _save(tmp_path, b)
    b.finished_at = ""
    copy = tmp_path / "unfinished-copy.json"
    copy.write_text(b.model_dump_json())
    pairs = _compare(("AB", _save(tmp_path, a), b_path),
                     ("AB", str(copy), _save(tmp_path, c)))["pairs"]
    assert [pair["status"] for pair in pairs] == ["invalid", "invalid"]
    assert pairs[1]["a"]["run_id"] == "b"
    assert all(any("appears more than once" in reason for reason in pair["reasons"]) for pair in pairs)


@pytest.mark.parametrize(("peer_timing", "peer_origin", "changed", "matched"), [
    ("overlapping", "same", "added", False),
    ("preceding", "same", "added", False),
    ("subsequent", "same", "added", True),
    ("preceding", "different", "added", True),
    ("overlapping", "same", "fixture", False),
    ("overlapping", "same", "headers", False),
    ("preceding", "same", "headers", False),
    ("subsequent", "same", "headers", True),
    ("subsequent", "same", "ambiguous", True),
    ("overlapping", "same", "ambiguous", False),
    ("overlapping", "different", "headers", True),
    ("overlapping", "same", "schedule", False),
    ("preceding", "same", "timeout", False),
    ("preceding", "same", "cross-window", False),
    ("overlapping", "same", None, True),
])
def test_peer_traffic_before_or_during_the_selected_window(
    tmp_path, peer_timing, peer_origin, changed, matched
):
    a, b = _report("a", 0), _report("b", 1)
    start = {"preceding": 100, "overlapping": 600, "subsequent": 1600}[peer_timing]
    for run in (a, b):
        config = run.manifest["config"]
        config["overlap_models"] = peer_timing == "overlapping"
        point, = run.checks[0].metrics["points"]
        point.update(sending_start_ms=500, sending_end_ms=1500)
        for row in run.requests:
            row.dispatch_ms += 500
            row.completed_ms += 500
        if run is a and changed == "added":
            continue
        target, = config["targets"]
        peer_url = "http://other.test/v1" if peer_origin == "different" else target["url"]
        config["targets"].append({**target, "name": "peer", "url": peer_url})
        if run is b and changed == "headers":
            config["targets"][-1]["headers_env"] = {"X-Route": "ROUTE_B"}
        if changed == "ambiguous":
            config["targets"][-1]["headers_env"] = {"X-Tier": "TIER", "x-tier": "OTHER"}
        peer = run.requests[0]
        run.requests.append(peer.model_copy(update={
            "id": "peer-request", "target": "peer", "dispatch_ms": start,
            "completed_ms": 550 if run is b and changed == "cross-window" else start + 20,
            "fixture_id": "changed fixture" if run is b and changed == "fixture" else peer.fixture_id,
            "request_timeout_seconds": 29.99 if run is b and changed == "timeout" else 30,
            "load_point": {**peer.load_point, "pattern": "constant",
                           "rate": 4 if run is b and changed == "schedule" else 2},
        }))
        record_request_counts(run)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    if matched:
        assert pair["status"] == "matched", pair["reasons"]
    else:
        assert pair["status"] == "invalid"
        assert pair["deltas"] is None
        if changed == "ambiguous":
            assert any("could not be established" in reason for reason in pair["reasons"])
        else:
            assert "Traffic at the selected endpoint differs before or during the Load window." in pair["reasons"]


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_tolerated_slower_b_stays_a_negative_difference(tmp_path, order):
    a_minute, b_minute = (0, 1) if order == "AB" else (1, 0)
    a = _report("a", a_minute, work=[{"elapsed_ms": 20}] * 8)
    b = _report("b", b_minute, work=[{"elapsed_ms": 22}] * 8, drain=0.25)
    pair, = _compare((order, _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["baseline"]["status"] == "pass"
    assert pair["deltas"]["completed_requests_per_second"] == pytest.approx(-1.6)
    assert pair["deltas"]["completion_p50_ms"] == -2
    assert pair["repeatability"]["window"]["drain_seconds"] == 0.25


def test_batching_and_unknown_launch_are_reported_with_observations(tmp_path):
    def deployment(batch):
        # The launch operand is redacted in real reports too.
        return {
            "fields": {
                "serving.max_num_seqs": {"reported": {"value": batch, "scope": "server"}},
                "serving.launch_arguments": {"declared": {"value": ["vllm", "serve", "[redacted]"]}},
            },
            "unknown_fields": ["model.revision"],
            "intended_change": "serving.launch_arguments.--speculative-config",
        }

    a, b = _report("a", 0), _report("b", 1)
    for value, batch in ((a, 8), (b, 16)):
        value.observations["targets"] = {"local": {"deployment": deployment(batch)}}
    b.observations["targets"]["local"]["serving_telemetry"] = {
        "derived": {**derive_server_metrics({}),
                    "spec_decode_acceptance_ratio": {"value": 0.8, "state": "measured"}}
    }
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    diff = pair["deployment_differences"]
    assert diff["confounded"]
    assert diff["unknown_fields"] == ["model.revision"]
    assert diff["launch_comparison"]["status"] == "unverified"
    changed, = [row for row in diff["fields"] if row["change"] == "changed"]
    assert changed["field"] == "serving.max_num_seqs"
    assert changed["baseline"]["reported"]["value"] == 8
    assert changed["current"]["reported"]["value"] == 16
    telemetry = pair["b"]["serving_telemetry"]
    assert telemetry["scope"] == "server-wide"
    assert telemetry["metrics"]["spec_decode_acceptance_ratio"]["value"] == 0.8


def test_missing_scores_preserve_delivery_and_unavailable_deltas(tmp_path):
    a = _report("a", 0)
    b = _report("b", 1, work=[{"score": None}] * 2)
    result = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))
    pair, = result["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["deltas"]["completed_requests_per_second"] == 0
    assert pair["deltas"]["correct_work_per_second"] is None
    assert pair["deltas"]["correct_fraction"] is None
    assert pair["b"]["observation"]["goodput"]["state"] == "unavailable"
    assert result["summary"]["metrics"]["correct_work_per_second"]["pairs"] == 0


def test_saved_timing_health_withholds_goodput_delta(tmp_path):
    work = [{"elapsed_ms": 400, "completed_ms": 400}]
    a, b = _report("a", 0, work=work), _report("b", 1, work=work)
    b.observations["client_timing_health"] = {
        "schema_version": 1,
        "windows": [{"start_ms": 150, "end_ms": 350, "lag_ms": 150}],
    }
    result = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))
    pair, = result["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["deltas"]["completed_requests_per_second"] == 0
    assert pair["deltas"]["correct_work_per_second"] is None
    assert pair["group_deltas"]["short_short"]["correct_work_per_second"] is None
    assert result["summary"]["metrics"]["correct_work_per_second"]["pairs"] == 0


def test_failed_acceptance_can_still_have_matched_delivery(tmp_path):
    a = _report("a", 0)
    b = _report("b", 1, work=[{"elapsed_ms": 1100, "completed_ms": 1100}] * 2, drain=0.2)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["b"]["observation"]["status"] == "fail"
    assert pair["baseline"]["point"]["acceptance_change"] == "lost"
    assert pair["deltas"]["correct_work_per_second"] == -2


def test_delivery_interruption_and_wrong_order_keep_all_attempts(tmp_path):
    a = [_save(tmp_path, _report(f"a{i}", i * 2, pattern="constant")) for i in range(3)]
    short = _report("short", 1, pattern="constant", scheduled=3)
    interrupted = _report("interrupted", 3, pattern="constant")
    interrupted.observations["interrupted"] = True
    healthy = _report("healthy", 5, pattern="constant")
    result = _compare(("AB", a[0], _save(tmp_path, short)),
                      ("AB", a[1], _save(tmp_path, interrupted)),
                      ("BA", a[2], _save(tmp_path, healthy)))
    assert result["summary"]["invalid"] == 3
    delivery, stopped, order = result["pairs"]
    assert any("not fully delivered" in reason for reason in delivery["reasons"])
    assert any("interrupted" in reason for reason in stopped["reasons"])
    assert any("declared order" in reason for reason in order["reasons"])
    assert all(pair["deltas"] is None for pair in result["pairs"])


def test_copied_report_or_reused_side_invalidates_all_uses(tmp_path):
    paths = [_save(tmp_path, _report(str(i), i)) for i in range(6)]
    copy = tmp_path / "copied.json"
    copy.write_bytes((tmp_path / "1.json").read_bytes())
    result = _compare(("AB", paths[0], paths[1]), ("AB", str(copy), paths[2]),
                      ("AB", paths[3], paths[3]), ("AB", paths[4], paths[5]))
    assert result["summary"]["invalid"] == 3
    assert [pair["status"] for pair in result["pairs"]] == ["invalid", "invalid", "invalid", "matched"]
    for pair, sides in zip(result["pairs"][:3], [("B",), ("A",), ("A", "B")], strict=True):
        assert pair["deltas"] is pair["group_deltas"] is pair["repeatability"] is None
        for side in sides:
            assert any(reason.startswith(side) and "appears more than once" in reason for reason in pair["reasons"])


def test_unreadable_or_unmatched_report_keeps_the_other_side(tmp_path):
    a = _save(tmp_path, _report("a", 0))
    b = _save(tmp_path, _report("b", 1, point_id="different"))
    c = _save(tmp_path, _report("c", 2))
    result = _compare(("AB", a, b), ("AB", c, str(tmp_path / "missing.json")))
    missing_point, missing_report = result["pairs"]
    assert [pair["status"] for pair in result["pairs"]] == ["invalid", "invalid"]
    assert missing_point["b"]["run_id"] == "b"
    assert missing_report["b"]["run_id"] is None
    assert all(pair["a"]["observation"] for pair in result["pairs"])


def test_changed_timing_definition_blocks_an_otherwise_identical_pair(tmp_path):
    a, b = _report("a", 0), _report("b", 1)
    b.manifest["timing_measurement_version"] += 1
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is None
    assert any("timing measurement" in reason for reason in pair["reasons"])


def test_malformed_metadata_cannot_hide_a_later_pair(tmp_path):
    a, b, c, d = [_report(str(i), i) for i in range(4)]
    b.manifest["config"] = "invalid saved configuration"
    result = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)),
                      ("AB", _save(tmp_path, c), _save(tmp_path, d)))
    broken, healthy = result["pairs"]
    assert broken["status"] == "invalid"
    assert broken["reasons"]
    assert healthy["status"] == "matched", healthy["reasons"]


@pytest.mark.parametrize("change,reason", [
    ("fixtures", "Requested work differs"),
    ("criteria", "acceptance criteria differ"),
])
def test_same_point_id_is_insufficient_when_actual_work_or_criteria_change(tmp_path, change, reason):
    a, b = _report("a", 0), _report("b", 1)
    if change == "fixtures":
        b.requests[0].fixture_id = "different task"
    else:
        b.checks[0].metrics["effective_settings"]["pass_criteria"]["max_completion_ms"] = 900
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is None
    assert any(reason in item for item in pair["reasons"])


def test_unqualified_generation_is_visible_without_a_delta(tmp_path):
    paced = {"stream": True, "answer_reads": 2, "last_output_ms": 10,
             "first_read_output_tokens": 1, "last_read_output_tokens": 10}
    a, b = _report("a", 0, work=[paced] * 2), _report("b", 1, work=[paced] * 2)
    group, = b.checks[0].metrics["points"][0]["groups"]
    group["timing_quality"]["status"] = "client_delayed"
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["b"]["observation"]["generation"]["count"] == 2
    assert pair["deltas"]["generation_p50_tokens_per_second"] is None
    assert pair["deltas"]["completed_requests_per_second"] == 0


@pytest.mark.parametrize(("overlap", "reversed_dispatch", "matched"), [
    ("neither", True, False),
    ("neither", False, True),
    ("both", True, True),
    ("only-b", False, True),
    ("only-b", True, False),
    ("long-peer", True, False),
    ("long-peer", False, True),
    ("simultaneous", True, True),
])
def test_earlier_work_on_selected_target_uses_dispatch_order(tmp_path, overlap, reversed_dispatch, matched):
    a, b = _report("a", 0), _report("b", 1)
    for run in (a, b):
        point, = run.checks[0].metrics["points"]
        point.update(sending_start_ms=500, sending_end_ms=1500)
        for row in run.requests:
            row.dispatch_ms += 500
            row.completed_ms += 500
        prior = []
        for index, name in enumerate(("alpha", "beta")):
            slot = 1 - index if reversed_dispatch and run is b else index
            start = 100 + slot * 100
            # A slow reply can cross the next scheduled dispatch in one arm.
            duration = 120 if overlap == "both" or (overlap == "only-b" and run is b) else 20
            if overlap == "simultaneous":
                start, duration = 100, 0
            prior.append(run.requests[0].model_copy(update={
                "id": name, "scenario": name, "fixture_id": name,
                "load_point": {"point_id": name, "shape": "short_short"},
                "dispatch_ms": start, "completed_ms": start + duration,
            }))
        if overlap == "long-peer":
            config = run.manifest["config"]
            config["overlap_models"] = True
            config["targets"].append(dict(config["targets"][0], name="peer"))
            prior.append(run.requests[0].model_copy(update={
                "id": "gamma", "target": "peer", "scenario": "gamma", "fixture_id": "gamma",
                "load_point": None, "dispatch_ms": 50, "completed_ms": 400,
            }))
        # Persistence order alone says nothing about dispatch order.
        run.requests[:0] = prior if run is a else reversed(prior)
        record_request_counts(run)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == ("matched" if matched else "invalid"), pair["reasons"]
    assert (pair["deltas"] is not None) == matched


def _with_preflights(run, *, peer_url, peer_first=False):
    targets = run.manifest["config"]["targets"]
    targets.insert(0 if peer_first else 1, dict(targets[0], name="peer", url=peer_url))
    probe = dict(sent=1, budget_counted=0, budget_counted_unsent=0, saved_observations=0,
                 budget_exempt=1, budget_exempt_by_reason={"preflight": 1})
    local = dict(probe, sent=3, budget_counted=2, saved_observations=2)
    run.observations["request_counts"] = dict(
        local, available=True, complete=True, targets={"local": local, "peer": probe},
        sent=4, budget_exempt=2, budget_exempt_by_reason={"preflight": 2},
    )


@pytest.mark.parametrize(("origin", "peer_first", "query", "status"), [
    ("elsewhere", True, "?api-version=2024-02-01", "matched"),
    ("unused", True, "", "invalid"),
    ("unused", False, "?api-version=2024-02-01", "invalid"),
    ("unused", False, "?token=PRIVATE_SECRET", "invalid"),
])
def test_preflights_use_configured_order_and_validated_endpoint(tmp_path, origin, peer_first, query, status):
    a, b = _report("a", 0), _report("b", 1)
    url = f"http://{origin}.test/v1"
    _with_preflights(a, peer_url=url)
    _with_preflights(b, peer_url=url + query, peer_first=peer_first)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == status, pair["reasons"]
    assert "PRIVATE_SECRET" not in json.dumps(pair)
    if status == "invalid":
        assert pair["deltas"] is None
        assert any("traffic" in reason.lower() for reason in pair["reasons"])


@pytest.mark.parametrize("missing", ["counts", "both_counts", "complete", "preflight", "requests"])
def test_unverifiable_preparation_has_no_delta(tmp_path, missing):
    a, b = _report("a", 0), _report("b", 1)
    for run in (a, b):
        _with_preflights(run, peer_url=run.manifest["config"]["targets"][0]["url"])
    counts = b.observations["request_counts"]
    if missing in {"counts", "both_counts"}:
        del b.observations["request_counts"]
        if missing == "both_counts":
            del a.observations["request_counts"]
    elif missing == "complete":
        counts["complete"] = False
    elif missing == "preflight":
        counts["budget_exempt_by_reason"].clear()
    else:
        counts["targets"]["peer"].update(sent=2, budget_counted=1)
        counts.update(sent=5, budget_counted=3)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is None
    assert pair["group_deltas"] is pair["repeatability"] is None
    assert any("could not be established" in reason for reason in pair["reasons"])


def test_saved_experiment_preserves_input_work_warning_alongside_deltas(tmp_path):
    from giraffe.analysis_wire import public_experiment
    from giraffe.measurement_text import experiment_lines

    a, b = (
        _report(name, minute, sending=2, work=[
            dict(input_tokens=tokens, elapsed_ms=ms, first_output_ms=.7 * ms,
                 dispatch_ms=i * ms, completed_ms=(i + 1) * ms)
            for i in range(2000 // ms)
        ])
        for minute, (name, ms, tokens) in enumerate((("a", 100, 128), ("b", 50, 200)))
    )
    result = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))
    pair, = result["pairs"]
    assert pair["status"] == "matched"
    assert pair["baseline"]["point"]["status"] == "pass"
    assert pair["deltas"]["first_answer_p95_ms"] == 35
    assert pair["deltas"]["completion_p95_ms"] == 50
    assert pair["deltas"]["correct_work_per_second"] == 10
    warning, = [item for item in pair["warnings"] if "Observed input work" in item]
    assert "first answer p95" in warning and "completion p95" in warning
    assert "\n".join(experiment_lines(result)).count(warning) == 1
    assert public_experiment(result).pairs[0].warnings.count(warning) == 1


def test_work_warning_scopes_to_the_affected_load_group_and_metrics(tmp_path):
    a, b = (_report(name, i, mixed=True, work=[{}, dict(output_tokens=10 + 10 * i)])
            for i, name in enumerate("ab"))
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched"
    warning, = [item for item in pair["warnings"] if "output lengths" in item]
    assert "Medium input" in warning and "Short input" not in warning
    assert "completion" in warning and "first answer" not in warning
    assert not any("sample" in item.lower() for item in pair["warnings"])


def test_work_warning_from_later_load_point_does_not_affect_selected_pair(tmp_path):
    a, b = _report("a", 0), _report("b", 1)
    for i, run in enumerate((a, b)):
        other = _report("other", i, point_id="later", level=2)
        point, = other.checks[0].metrics["points"]
        point.update(sending_start_ms=1200, sending_end_ms=2200)
        for row in other.requests:
            row.dispatch_ms += 1200
            row.completed_ms += 1200
            row.input_tokens = 200 if i else 128
        run.checks[0].metrics["points"].append(point)
        run.requests.extend(other.requests)
        record_request_counts(run)
    target, = compare_baseline(b, a).baseline["targets"]
    assert any(w["code"] == "input_work_changed" for row in target["comparisons"]
               if row["load_point"]["point_id"] == "later" for w in row["warnings"])
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched"
    assert not any("input work" in item for item in pair["warnings"])


def test_overflowing_baseline_limit_does_not_hide_later_pairs(tmp_path):
    a, b, c, d = [_report(name, i) for i, name in enumerate("abcd")]
    b.manifest["config"]["limits"]["min_samples"] = "overflow"
    bad = tmp_path / "bad.json"
    bad.write_text(b.model_dump_json().replace('"overflow"', '1e999'))
    broken, healthy = _compare(("AB", _save(tmp_path, a), str(bad)),
                               ("AB", _save(tmp_path, c), _save(tmp_path, d)))["pairs"]
    assert broken["status"] == "invalid" and broken["deltas"] is None
    assert "B: Saved comparison metadata contains a non-finite number." in broken["reasons"]
    assert healthy["status"] == "matched"


@pytest.mark.parametrize("change", ["remaining", "configured", "fields"])
def test_probe_retries_compare_requested_options_and_shared_timeout_policy(tmp_path, change):
    a, b = _report("a", 0), _report("b", 1)
    for run in (a, b):
        point, = run.checks[0].metrics["points"]
        point.update(sending_start_ms=500, sending_end_ms=1500)
        for row in run.requests:
            row.dispatch_ms += 500
            row.completed_ms += 500
        if run is b and change == "configured":
            run.manifest["config"]["request_timeout_seconds"] = 301
        retry = ["stream_options"] if run is b and change == "fields" else ["logprobs"]
        for i, fields in enumerate((["logprobs", "stream_options"], retry)):
            run.requests.append(run.requests[0].model_copy(update={
                "id": f"probe-{i}", "scenario": "performance_evidence_probe", "load_point": None,
                "fixture_id": "performance-evidence", "workload": {"evidence_fields": fields},
                "dispatch_ms": 100 * i, "completed_ms": 100 * i + 50,
                "request_timeout_seconds": 299.8 if i and run is b and change == "remaining" else 299.9,
            }))
        record_request_counts(run)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    if change == "remaining":
        assert pair["status"] == "matched", pair["reasons"]
    else:
        assert pair["status"] == "invalid"
        assert "Traffic at the selected endpoint differs before or during the Load window." in pair["reasons"]


def test_preparation_order_matches_pairwise_serial_constraints():
    from giraffe.experiments import _traffic_matches

    def reference(rows):
        # Pair repeated requests by occurrence, independently of persistence order.
        return {(work, i): interval for work in set(row[2] for row in rows)
                for i, interval in enumerate(sorted((start, end) for start, end, key in rows if key == work))}

    def preserves_order(a, b):
        return all(b[x][0] <= b[y][0] for x, (start, end) in a.items() for y, (later, _) in a.items()
                   if start < later and end <= later)

    rng = random.Random(358)
    for _ in range(500):
        work = rng.choices("abcd", k=rng.randrange(12))
        runs = []
        for _ in range(2):
            rows = []
            for key in work:
                start = rng.randrange(10)
                rows.append((start, start + rng.randrange(6), key))
            runs.append(rows)
        a, b = map(reference, runs)
        expected = preserves_order(a, b) and preserves_order(b, a)
        assert _traffic_matches((runs[0], {}), (runs[1], {})) == expected, runs


@pytest.mark.parametrize(("change", "matched"), [
    ("case-and-order", True), ("header-name", False), ("key-ref", False),
    ("metrics-only", True), ("duplicate", False), ("peer-preflight", False),
    ("empty-key", True), ("ambiguous-preflight", False),
    ("ambiguous-authorization", False), ("ambiguous-accept", False),
])
def test_inference_bindings_are_scoped_to_participating_targets(tmp_path, change, matched):
    a, b = _report("a", 0), _report("b", 1)
    for run in (a, b):
        _with_preflights(run, peer_url="http://unused.test/v1")
    left, right = (run.manifest["config"]["targets"][0] for run in (a, b))
    left["headers_env"] = {"X-Tier": "PRIVATE_TIER", "X-Route": "PRIVATE_ROUTE"}
    right["headers_env"] = {"x-route": "PRIVATE_ROUTE", "X-TIER": "PRIVATE_TIER"}
    if change == "header-name":
        right["headers_env"]["X-Backend"] = right["headers_env"].pop("x-route")
    elif change == "key-ref":
        right["api_key_env"] = "PRIVATE_KEY"
    elif change in ("ambiguous-authorization", "ambiguous-accept"):
        # Without canonical overrides the saved settings could have sent two headers.
        header = change.removeprefix("ambiguous-")
        left["api_key_env"] = right["api_key_env"] = "PRIVATE_KEY"
        left["headers_env"] = {header.title(): "PRIVATE_OVERRIDE"}
        right["headers_env"] = {header: "PRIVATE_OVERRIDE"}
    elif change == "empty-key":
        right["api_key_env"] = ""
    elif change == "ambiguous-preflight":
        for run in (a, b):
            run.manifest["config"]["targets"][1]["headers_env"] = {"X-Tier": "TIER", "x-tier": "OTHER"}
    elif change == "metrics-only":
        right["metrics_headers_env"] = {"X-Tier": "PRIVATE_METRICS"}
    elif change == "duplicate":
        right["headers_env"]["X-Tier"] = "PRIVATE_SECOND"
    elif change == "peer-preflight":
        b.manifest["config"]["targets"][1]["headers_env"] = {"X-Tier": "PRIVATE_OTHER"}
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert (pair["status"] == "matched") is matched, pair["reasons"]
    assert (pair["deltas"] is not None) is matched
    assert "PRIVATE_" not in json.dumps(pair)


@pytest.mark.parametrize(("dispatch", "matched"), [(1199.99, False), (1199.999999, True), (1200, True)])
def test_traffic_boundary_includes_drain_and_tolerates_only_roundoff(tmp_path, dispatch, matched):
    a, b = _report("a", 0, drain=.2), _report("b", 1, drain=.2)
    b.requests.append(b.requests[0].model_copy(update={
        "id": "other", "scenario": "other", "load_point": None,
        "dispatch_ms": dispatch, "completed_ms": dispatch + 20,
    }))
    record_request_counts(b)
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert (pair["status"] == "matched") is matched, pair["reasons"]
    assert (pair["deltas"] is not None) is matched


@pytest.mark.parametrize(("first", "second", "matched"), [
    ((20, 80), (20, 380), False),       # before both requests versus competing with both
    ((20, 100), (150, 300), True),      # touching a boundary does not count as overlap
    ((20, 110), (20, 380), False),      # one versus two
    ((20, 110), (80, 150), True),       # different timestamps, same competing traffic
    ((20, 110), (20, None), False),     # missing end cannot establish overlap
])
def test_competing_traffic_uses_measured_request_intervals(tmp_path, first, second, matched):
    paths = []
    for minute, interval in enumerate((first, second)):
        elapsed = 20 + 30 * minute
        rows = [dict(dispatch_ms=start, completed_ms=start + elapsed, elapsed_ms=elapsed,
                     scheduled_offset_ms=start, dispatch_lag_ms=0,
                     arrival_elapsed_ms=elapsed, arrival_first_output_ms=2) for start in (100, 300)]
        run = _report("ab"[minute], minute, pattern="constant", work=rows)
        config = run.manifest["config"]
        config["overlap_models"] = True
        config["targets"].append(dict(config["targets"][0], name="peer"))
        start, end = interval
        run.requests.append(run.requests[0].model_copy(update={
            "id": "peer", "target": "peer", "scenario": "peer", "load_point": None,
            "dispatch_ms": start, "completed_ms": end, "elapsed_ms": end - start if end else 20,
        }))
        record_request_counts(run)
        paths.append(_save(tmp_path, run))

    pair, = _compare(("AB", *paths))["pairs"]
    assert (pair["status"] == "matched") is matched, pair["reasons"]
    if matched:
        assert pair["deltas"]["completion_p95_ms"] == -30
    else:
        assert pair["deltas"] is pair["group_deltas"] is pair["repeatability"] is None
        assert any("overlap" in reason or "could not be established" in reason for reason in pair["reasons"])


@pytest.mark.parametrize("same", [True, False])
def test_valid_work_controls_timing_and_correctness_without_hiding_delivery(tmp_path, same):
    paths = []
    for minute, name in enumerate("ab"):
        # Both arms try the same work. One fixture fails on each arm.
        failed = 0 if same else minute
        rows = []
        for index in range(2):
            item = dict(fixture_id=f"case-{index}", score=bool(minute))
            if index == failed:
                item.update(status="failed", valid=False, score=None, output_tokens=None)
            rows.extend([item, {"fixture_id": "unaffected"}])
        paths.append(_save(tmp_path, _report(name, minute, work=rows, mixed=True)))
    result = _compare(("AB", *paths))
    pair, = result["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["group_deltas"]["medium_short"]["completion_p95_ms"] == 0
    for changes in (pair["deltas"], pair["group_deltas"]["short_short"]):
        assert changes["completed_requests_per_second"] == changes["error_rate"] == 0
        assert (changes["correct_fraction"] is not None) is same
        assert (changes["first_answer_p95_ms"] is not None) is same
        assert (changes["completion_p50_ms"] is not None) is same
    assert result["summary"]["metrics"]["correct_fraction"]["pairs"] == int(same)
    if not same:
        assert any("valid responses" in warning for warning in pair["warnings"])
        assert pair["repeatability"]["output_tokens"]["mean"] is None


def test_incomplete_token_counts_hide_length_changes_but_keep_sample_counts(tmp_path):
    a = _report("a", 0, work=[{"output_tokens": 1}, {"output_tokens": None}])
    b = _report("b", 1, work=[{"output_tokens": None}, {"output_tokens": 23}])
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched"
    assert pair["repeatability"]["output_tokens"] == {"count": 0, "mean": None, "p50": None, "p95": None}
    assert any("token counts" in warning for warning in pair["warnings"])
    assert pair["deltas"]["completion_p95_ms"] == 0


@pytest.mark.parametrize("pattern", ["constant", "poisson", "bursts"])
def test_rate_load_reports_observed_work_changes(tmp_path, pattern):
    a, b = (_report(name, i, pattern=pattern, work=[
        {"traffic_rate_rps": 5, "input_tokens": 128 * (i + 1), "output_tokens": 10 * (i + 1)}
    ] * 2) for i, name in enumerate("ab"))
    pair, = _compare(("AB", _save(tmp_path, a), _save(tmp_path, b)))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["deltas"]["completion_p50_ms"] == 0
    assert sum("Observed input work" in warning for warning in pair["warnings"]) == 1
    assert sum("output lengths" in warning for warning in pair["warnings"]) == 1
    assert pair["repeatability"]["output_tokens"]["mean"] == 10


def test_full_overlap_still_matches_when_closed_loop_completes_more_requests(tmp_path):
    paths = []
    for minute, count in enumerate((2, 4)):
        work = [{"dispatch_ms": start, "completed_ms": start + 20} for start in range(100, 100 + 100 * count, 100)]
        run = _report("ab"[minute], minute, work=work)
        config = run.manifest["config"]
        config["overlap_models"] = True
        config["targets"].append(dict(config["targets"][0], name="peer"))
        run.requests.append(run.requests[0].model_copy(update={
            "id": "peer", "target": "peer", "scenario": "peer", "load_point": None,
            "dispatch_ms": 10, "completed_ms": 550, "elapsed_ms": 540,
        }))
        record_request_counts(run)
        paths.append(_save(tmp_path, run))
    pair, = _compare(("AB", *paths))["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["deltas"]["completed_requests_per_second"] == 2
