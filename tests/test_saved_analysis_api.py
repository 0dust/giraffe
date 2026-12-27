"""Read-only saved analysis uses the same calculations as the CLI."""

import json
import shutil

import httpx
import pytest
from fastapi.testclient import TestClient

from giraffe import web
from giraffe.cli import main
from giraffe.first_answer import recheck_first_answer
from tests.test_experiments import _report as load_report_fixture
from tests.test_runner import client as client
from tests.test_saved_first_answer import saved_run as saved_run


_HTTP_SEND = httpx.Client.send


def _browser(root, *, token="analysis-token", authorized=True):
    return TestClient(
        web.create_app(root, token=token), base_url="http://localhost:8787",
        headers={"X-Giraffe-Token": token} if authorized else {},
    )


def _snapshot(root):
    return {file.relative_to(root): file.read_bytes() for file in root.rglob("*") if file.is_file()}


def _saved_load(root, identifier, minute, **options):
    report = load_report_fixture(identifier, minute, **options)
    folder = root / identifier
    folder.mkdir()
    path = folder / "report.json"
    path.write_text(report.model_dump_json())
    return report, path


def _pair(a, b, order="AB"):
    return {"a_id": a, "b_id": b, "order": order}


def _experiment(browser, *pairs):
    return browser.post("/api/experiments", json={"target": "local", "point_id": "point", "pairs": pairs})


@pytest.fixture
def no_endpoint(monkeypatch):
    def no_async_http(*args, **kwargs):
        pytest.fail("Saved analysis attempted an inference call")

    def asgi_only(instance, *args, **kwargs):
        assert isinstance(instance, TestClient), "Saved analysis attempted an inference call"
        return _HTTP_SEND(instance, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", no_async_http)
    return lambda: monkeypatch.setattr(httpx.Client, "send", asgi_only)


@pytest.mark.parametrize(("limit", "options", "expected"), [
    (500, {}, "pass"),
    (None, {}, "pass"),
    (500, {"max_requests": 3, "samples": 4}, "inconclusive"),
])
def test_first_answer_roundtrip_matches_cli_without_writing(saved_run, no_endpoint, tmp_path,
                                                              capsys, limit, options, expected):
    _, saved, path = saved_run(original_limit=limit, retention="none", **options)
    folder = tmp_path / "history"
    folder.mkdir()
    path.rename(folder / "report.json")
    for artifact in ("report.html", "baseline.json", "junit.xml", "summary.md"):
        (folder / artifact).write_text("original artifact")
    before = _snapshot(tmp_path)
    no_endpoint()
    browser = _browser(tmp_path)
    route = "/api/runs/history/recheck"
    response = browser.post(route, json={"target": "service", "first_output_ms": 500.0004})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["run_id"] == saved.run_id
    assert result["check_id"] == "first_output"
    assert "caveat" not in result
    assert result["original"]["limit_ms"] == limit
    assert result["revised"]["status"] == expected
    assert result["revised"]["p95_ms"] == 500.0004
    library = recheck_first_answer(saved, target="service", first_output_ms=500.0004)
    assert main(["recheck", str(folder), "--first-output-ms", "500.0004", "--target", "service", "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    for verdict in ("original", "revised"):
        assert cli[verdict] == library[verdict]
        assert result[verdict] == {k: v for k, v in library[verdict].items() if k != "evidence_ids"}
    assert browser.post(route, json={"target": "wrong", "first_output_ms": 100}).status_code == 422
    assert _snapshot(tmp_path) == before


def test_experiments_use_ba_order_and_keep_unavailable_goodput(tmp_path, no_endpoint, capsys):
    _, b = _saved_load(tmp_path, "b", 0, work=[{"score": None}] * 8)
    _, a = _saved_load(tmp_path, "a", 1)
    no_endpoint()
    before = _snapshot(tmp_path)
    response = _experiment(_browser(tmp_path), _pair("a", "b", "BA"))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["summary"]["matched"] == result["summary"]["orders"]["BA"]["matched"] == 1
    assert main(["experiment", "--target", "local", "--point", "point", "--pair", "BA", str(a), str(b), "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    [pair], [reference] = result["pairs"], cli["pairs"]
    assert pair["order"] == reference["order"] == "BA"
    assert pair["baseline"]["point"]["status"] == reference["baseline"]["point"]["status"]
    for key in ("deltas", "group_deltas", "reasons", "warnings", "repeatability"):
        assert pair[key] == reference[key]
    assert pair["deltas"]["correct_work_per_second"] is None
    for side in ("a", "b"):
        assert pair[side]["run_id"] == reference[side]["run_id"]
        for item in ("counts", "rates", "coverage", "timing", "goodput"):
            assert pair[side]["observation"][item] == reference[side]["observation"][item]
        assert "path" not in pair[side]
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("failure", ["bad-delivery", "bad-status", "bad-telemetry", "short", "missing", "foreign",
                                     "interrupted", "unfinished", "symlink", "folder-symlink"])
def test_experiment_invalid_sides_keep_later_pairs(tmp_path, failure):
    for name, minute in (("a", 0), ("c", 2), ("d", 3)):
        _saved_load(tmp_path, name, minute)
    bad, path = _saved_load(tmp_path, "b", 1)
    point = bad.checks[0].metrics["points"][0]
    if failure == "bad-delivery":
        point["schedule_overflow"] = "unknown"
    elif failure == "bad-status":
        point["status"] = {}
    elif failure == "bad-telemetry":
        bad.observations["targets"] = {"local": {"serving_telemetry": {
            "derived": {"spec_decode_acceptance_ratio": 0.6}}}}
    elif failure == "short":
        point.update(cut_short=True, window_reason=(
            'Stopped. Expected: "PROMPT_QUOTE"; received: "ANSWER_QUOTE". API_KEY=TEST_SENTINEL'))
    elif failure == "interrupted":
        bad.observations["interrupted"] = True
    raw = bad.model_dump(mode="json")
    if failure == "foreign":
        raw["schema_version"] = "7"
    if failure == "unfinished":
        raw["finished_at"] = " "
    path.write_text(json.dumps(raw))
    if failure == "missing":
        path.unlink()
    elif failure == "symlink":
        path.unlink()
        path.symlink_to(tmp_path / "a" / "report.json")
    elif failure == "folder-symlink":
        shutil.rmtree(path.parent)
        path.parent.symlink_to(tmp_path / "a", target_is_directory=True)
    browser = _browser(tmp_path)
    response = _experiment(browser, _pair("a", "b"), _pair("c", "d"))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["summary"]["attempted"] == 2
    assert result["summary"]["matched"] == result["summary"]["invalid"] == 1
    first, second = result["pairs"]
    assert first["status"] == "invalid" and second["status"] == "matched"
    assert first["a"]["run_id"] == "a"
    assert first["deltas"] is None and first["reasons"]
    if failure == "unfinished":
        assert first["b"]["run_id"] == "b"
        recheck = browser.post("/api/runs/b/recheck", json={"target": "local", "first_output_ms": 500})
        assert recheck.status_code == 422
        assert "finished" in recheck.json()["detail"]
    assert all(secret not in response.text for secret in ("PROMPT_QUOTE", "ANSWER_QUOTE", "TEST_SENTINEL", str(tmp_path)))


@pytest.mark.parametrize("section", ["criteria", "delivery", "deployment", "derived-rate"])
def test_nonfinite_experiment_side_keeps_later_pairs_in_cli_and_browser(tmp_path, capsys, section):
    paths = []
    for index, name in enumerate("abcd"):
        report, path = _saved_load(tmp_path, name, index)
        paths.append(str(path))
        if name != "b":
            continue
        metrics = report.checks[0].metrics
        point = metrics["points"][0]
        if section == "criteria":
            metrics["effective_settings"]["pass_criteria"]["max_completion_ms"] = "overflow"
        elif section == "delivery":
            point["client_mean_inflight"] = "overflow"
        elif section == "deployment":
            report.observations["targets"] = {"local": {"deployment": {"fields": {
                "serving.max_num_seqs": {"reported": {"value": "overflow", "scope": "PRIVATE_SCOPE"}},
            }}}}
        else:
            # Finite inputs can still overflow when calculating a rate.
            point.update(sending_end_ms=0, delivered_window_seconds=1e-308, observation_seconds=1e-308)
            for row in report.requests:
                row.completed_ms = row.dispatch_ms = row.elapsed_ms = 0
        path.write_text(report.model_dump_json().replace('"overflow"', '1e999'))

    args = ["experiment", "--target", "local", "--point", "point",
            "--pair", "AB", *paths[:2], "--pair", "AB", *paths[2:]]
    assert main([*args, "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert main(args) == 0
    assert "Pairs: 2 attempted, 1 matched, 1 invalid" in capsys.readouterr().out
    response = _experiment(_browser(tmp_path), _pair("a", "b"), _pair("c", "d"))
    assert response.status_code == 200, response.text
    assert "PRIVATE_SCOPE" not in response.text
    for result in (cli, response.json()):
        broken, intact = result["pairs"]
        assert broken["status"] == "invalid" and broken["deltas"] is None
        assert broken["b"]["run_id"] == "b" and broken["b"]["observation"] is None
        assert broken["a"]["observation"] and broken["reasons"]
        assert intact["status"] == "matched"
        json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure", ["object", "list", "bad-status", "excerpt"])
def test_cut_short_load_validates_issues_before_labeling_the_side(tmp_path, failure):
    for index, name in enumerate("abcd"):
        report, path = _saved_load(tmp_path, name, index)
        if name != "b":
            continue
        point = report.checks[0].metrics["points"][0]
        private = {"prompt": "PRIVATE_PROMPT", "answer": "PRIVATE_ANSWER", "evidence_ids": ["r-47"]}
        point.update(cut_short=True, window_reason=private)
        if failure == "list":
            point["window_reason"] = [private]
        elif failure == "bad-status":
            point.update(status={}, window_reason="PRIVATE_REASON")
        elif failure == "excerpt":
            point["window_reason"] = "Expected: PRIVATE_PROMPT\nReceived: PRIVATE_ANSWER\nRun stopped."
        path.write_text(report.model_dump_json())

    response = _experiment(_browser(tmp_path), _pair("a", "b"), _pair("c", "d"))
    assert response.status_code == 200, response.text
    broken, intact = response.json()["pairs"]
    assert broken["status"] == "invalid" and broken["deltas"] is None
    assert intact["status"] == "matched"
    assert "PRIVATE_" not in response.text and "r-47" not in response.text
    if failure == "excerpt":
        assert broken["reasons"] == ["B: Run stopped."]
        assert broken["b"]["observation"]["delivery"]["reason"] == "Run stopped."
        assert "issues" not in broken["b"]["observation"]
    else:
        assert broken["reasons"] == ["B: Saved Load observations are invalid."]
        assert broken["b"]["observation"] is None


@pytest.mark.parametrize("metadata", [{"state": {}}, {"state": "completed", "events": [None]}])
def test_malformed_lifecycle_keeps_later_pairs_and_returns_recheck_unavailable(tmp_path, metadata):
    for index, name in enumerate("abcd"):
        _saved_load(tmp_path, name, index)
    (tmp_path / "b" / ".web.json").write_text(json.dumps(metadata))
    browser = _browser(tmp_path)
    before = _snapshot(tmp_path)
    response = browser.post("/api/runs/b/recheck", json={"target": "local", "first_output_ms": 500})
    assert response.status_code == 404, response.text
    response = _experiment(browser, _pair("a", "b"), _pair("c", "d"))
    assert response.status_code == 200, response.text
    broken, healthy = response.json()["pairs"]
    assert broken["status"] == "invalid" and healthy["status"] == "matched"
    assert broken["a"]["run_id"] == "a" and broken["b"]["run_id"] is None
    assert any("Refresh History" in reason for reason in broken["reasons"])
    assert _snapshot(tmp_path) == before


def test_saved_analysis_skips_live_report_even_if_a_file_exists(tmp_path):
    for index, name in enumerate("abcd"):
        _saved_load(tmp_path, name, index)
    (tmp_path / "b" / ".web.json").write_text('{"state":"running"}')
    browser = _browser(tmp_path)
    response = browser.post("/api/runs/b/recheck", json={"target": "local", "first_output_ms": 500})
    assert response.status_code == 409, response.text
    response = _experiment(browser, _pair("a", "b"), _pair("c", "d"))
    assert response.status_code == 200, response.text
    blocked, intact = response.json()["pairs"]
    assert blocked["status"] == "invalid" and intact["status"] == "matched"
    assert any("finish" in reason for reason in blocked["reasons"])


@pytest.mark.parametrize(("code", "kind", "detail"), [
    ([], "duration", "Inconclusive"),
    ({}, "duration", "Inconclusive"),
    ("time_limited", ["duration"], "Not finished (time limit reached)"),
    ("time_limited", "duration", "Not finished (time limit reached)"),
])
def test_stopped_run_detail_uses_only_known_reason_codes(tmp_path, code, kind, detail):
    report, path = _saved_load(tmp_path, "a", 0)
    report.abort_reason = "maximum run duration reached"
    report.observations["stop_cause"] = {"kind": kind, "text": report.abort_reason}
    report.checks[0].status = "inconclusive"
    report.checks[0].metrics["reason_code"] = code
    path.write_text(report.model_dump_json())

    response = _browser(tmp_path).get("/api/runs/a")
    assert response.status_code == 200, response.text
    saved = response.json()["report"]
    assert saved["finding"]["headline"] == "Run stopped with partial results"
    assert saved["finding"]["detail"].startswith(detail)
    assert saved["checks"][0]["metrics"]["reason_code"] == code


def test_experiment_preserves_public_deployment_values_only(tmp_path, capsys):
    paths = []
    for minute, (name, count) in enumerate((("a", 8), ("b", 16))):
        report, path = _saved_load(tmp_path, name, minute)
        paths.append(str(path))
        arguments = ["vllm", "serve", "model", "--max-num-seqs", str(count),
                     "--max-model-len", str(4096 * (minute + 1)), "--pipeline-parallel-size", str(minute + 1),
                     "--num-gpu-blocks-override", f"PRIVATE_BLOCKS_{name}",
                     "--revision", str(12345 + minute),
                     "--config", f"/Users/PRIVATE_CONFIG/{name}", "--host", f"PRIVATE_HOST_{name}"]
        if minute:
            arguments.extend(["--speculative-config", '{"method":"eagle3","num_speculative_tokens":3}'])
        report.observations["targets"] = {"local": {"deployment": {
            "intended_change": "serving.launch_arguments.--speculative-config",
            "fields": {
                "serving.launch_arguments": {"configured": {"value": arguments}},
                "serving.max_num_seqs": {
                    "reported": {"value": count, "scope": "PRIVATE_SCOPE", "status": "PRIVATE_STATUS"},
                    "PRIVATE_SOURCE": {"value": count},
                },
                "serving.prefix_caching": {"configured": {"value": bool(minute)}},
                "serving.context_limit": {"reported": {"value": f"PRIVATE_TEXT_{name}"}},
                "serving.configuration": {"configured": {"value": {"prompt": f"PRIVATE_PROMPT_{name}"}}},
            },
        }}}
        path.write_text(report.model_dump_json())

    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    assert response.status_code == 200, response.text
    pair, = response.json()["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    diff = pair["deployment_differences"]
    changes = {row["flag"]: row for row in diff["launch_comparison"]["settings"]}
    assert main(["experiment", "--target", "local", "--point", "point", "--pair", "AB", *paths, "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)["pairs"][0]["deployment_differences"]
    for row in cli["launch_comparison"]["settings"]:
        if row["flag"] in {"--max-num-seqs", "--speculative-config", "--max-model-len", "--pipeline-parallel-size"}:
            assert changes[row["flag"]] == row
    assert changes["--max-model-len"]["baseline"] == "4096"
    assert changes["--max-model-len"]["current"] == "8192"
    assert changes["--pipeline-parallel-size"]["baseline"] == "1"
    assert changes["--pipeline-parallel-size"]["current"] == "2"
    assert changes["--revision"]["baseline"] == "[redacted]"
    assert changes["--max-num-seqs"]["baseline"] == 8
    assert changes["--max-num-seqs"]["current"] == 16
    assert changes["--speculative-config"]["current"] == {"method": "eagle3", "num_speculative_tokens": 3}
    fields = {row["field"]: row for row in diff["fields"]}
    assert fields["serving.max_num_seqs"]["baseline"] == {"reported": {"value": 8, "status": None}}
    assert fields["serving.max_num_seqs"]["current"] == {"reported": {"value": 16, "status": None}}
    assert fields["serving.prefix_caching"]["baseline"]["configured"]["value"] is False
    assert "PRIVATE_" not in response.text
    assert "vllm" not in response.text


def test_saved_run_detail_omits_invalid_correct_count_from_failed_headline(tmp_path):
    report, path = _saved_load(tmp_path, "a", 0)
    report.checks[0].status = "fail"
    report.checks[0].metrics.update(correct=3, scored="8")
    path.write_text(report.model_dump_json())
    response = _browser(tmp_path).get("/api/runs/a")
    assert response.status_code == 200, response.text
    assert response.json()["report"]["finding"]["headline"].endswith("failed")


@pytest.mark.parametrize("drafts", [None, 0, 5])
def test_matched_work_does_not_verify_speculation(tmp_path, capsys, drafts):
    from tests.test_spec_decode_telemetry import body, snapshot

    a, path_a = _saved_load(tmp_path, "a", 0)
    b, path_b = _saved_load(tmp_path, "b", 1)
    browser = _browser(tmp_path)
    control, = _experiment(browser, _pair("a", "b")).json()["pairs"]
    assert not any("speculation" in warning for warning in control["warnings"])

    a.observations["targets"] = {"local": {"deployment": {
        "intended_change": ["extension.requested_speculative_config", "serving.launch_arguments"],
    }}}
    path_a.write_text(a.model_dump_json())
    if drafts is not None:
        b.observations["targets"] = {"local": {"serving_telemetry": {"snapshots": [
            snapshot(body(0, 0, 0), 0), snapshot(body(drafts, 3 * drafts, drafts), 1),
        ]}}}
        path_b.write_text(b.model_dump_json())
    pair, = _experiment(browser, _pair("a", "b")).json()["pairs"]
    assert pair["status"] == control["status"] == "matched"
    assert pair["deltas"] == control["deltas"]
    warning, = [line for line in pair["warnings"] if "Matching workloads" in line]
    assert "speculation ran" in warning and "missing or zero" in warning.lower()
    unavailable = "A and B" if drafts is None else "A"
    assert f"Speculation counter and gauge values are unavailable for {unavailable}." in warning
    assert main(["experiment", "--target", "local", "--point", "point",
                 "--pair", "AB", str(path_a), str(path_b)]) == 0
    assert warning in " ".join(capsys.readouterr().out.split())


def test_one_token_reply_withholds_pace_delta_for_matched_pair(tmp_path):
    paced = {"stream": True, "answer_reads": 2, "last_output_ms": 10,
             "first_read_output_tokens": 1, "last_read_output_tokens": 10}
    short = dict(paced, answer_reads=1, completion_tokens=1, output_tokens=1,
                 last_output_ms=2, last_read_output_tokens=1)
    for minute, name in enumerate("ab"):
        _saved_load(tmp_path, name, minute, work=[paced, short])
    pair, = _experiment(_browser(tmp_path), _pair("a", "b")).json()["pairs"]
    assert pair["status"] == "matched"
    assert pair["b"]["observation"]["generation"]["count"] == 1
    assert pair["deltas"]["generation_p50_tokens_per_second"] is None
    assert pair["deltas"]["completion_p50_ms"] == 0


def test_partial_speculation_coverage_cannot_replace_missing_scores(tmp_path, capsys):
    from tests.test_spec_decode_telemetry import body, snapshot

    _, a = _saved_load(tmp_path, "a", 0)
    report, b = _saved_load(tmp_path, "b", 1, work=[{"score": None, "first_output_ms": None}, {"score": None}])
    report.observations["targets"] = {"local": {"serving_telemetry": {"snapshots": [
        snapshot(body(10, 30, 20), 0), snapshot(body(20, 60, 47), 1), snapshot("", 2),
    ]}}}
    b.write_text(report.model_dump_json())

    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    assert response.status_code == 200, response.text
    pair, = response.json()["pairs"]
    assert pair["status"] == "matched"
    assert pair["deltas"]["completion_p95_ms"] == 0
    assert pair["deltas"]["first_answer_p95_ms"] is None
    assert pair["deltas"]["correct_fraction"] is pair["deltas"]["correct_work_per_second"] is None
    telemetry = pair["b"]["serving_telemetry"]
    assert telemetry["metrics"]["spec_decode_acceptance_ratio"]["value"] == pytest.approx(27 / 30)
    note = telemetry["attribution"]
    assert "1/2 telemetry intervals" in note and "partial coverage" in note
    assert "other traffic" in note and "neither request attribution nor speedup" in note

    args = ["experiment", "--target", "local", "--point", "point", "--pair", "AB", str(a), str(b)]
    assert main([*args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    exported = result["pairs"][0]
    assert exported["b"]["serving_telemetry"]["attribution"] == note
    assert exported["deltas"] == pair["deltas"]
    assert main(args) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert note in text and result["interpretation"] in text
    assert "first answer 1/2, completion 2/2" in text


@pytest.mark.parametrize("invalid", [
    {"observed_intervals": True}, {"excluded_intervals": 1}, {"partial_coverage": "PRIVATE_VALUE"},
])
def test_inconsistent_counter_coverage_stays_unknown_without_losing_zero(tmp_path, invalid):
    from tests.test_spec_decode_telemetry import body, derive, snapshot

    _saved_load(tmp_path, "a", 0)
    report, b = _saved_load(tmp_path, "b", 1)
    rows = derive(snapshot(body(10, 30, 20), 0), snapshot(body(10, 30, 20), 1))
    rows["spec_decode_drafts"]["details"].update(invalid)
    report.observations["targets"] = {"local": {"serving_telemetry": {"derived": rows}}}
    b.write_text(report.model_dump_json())
    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    pair, = response.json()["pairs"]
    assert pair["status"] == "matched"
    telemetry = pair["b"]["serving_telemetry"]
    assert telemetry["metrics"]["spec_decode_drafts"]["value"] == 0
    assert telemetry["metrics"]["spec_decode_acceptance_ratio"]["value"] is None
    assert "counter coverage is unknown" in telemetry["attribution"]
    assert "PRIVATE_VALUE" not in response.text


@pytest.mark.parametrize("multi", [False, True])
def test_sglang_scheduler_gauges_preserve_rank_values_without_private_labels(tmp_path, multi):
    from tests.test_sglang_spec_decode import LENGTH, RATE, derived, scrape

    control, a = _saved_load(tmp_path, "a", 0)
    stale = scrape(elapsed=2)
    for sample in stale["samples"]:
        sample["stale"] = True
    control.observations["targets"] = {"local": {"serving_telemetry": {"snapshots": [scrape(), stale]}}}
    a.write_text(control.model_dump_json())
    report, b = _saved_load(tmp_path, "b", 1)
    snapshot = scrape()
    if multi:
        snapshot["samples"] += scrape(1, 0, rank="1")["samples"]
    for sample in snapshot["samples"]:
        sample["labels"].update(model_name="PRIVATE_MODEL", engine="PRIVATE_ENGINE", pp_rank="PRIVATE_RANK")
    report.observations["targets"] = {"local": {"serving_telemetry": {
        "derived": derived(snapshot), "snapshots": [snapshot],
    }}}
    b.write_text(report.model_dump_json())
    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    assert response.status_code == 200, response.text
    pair, = response.json()["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["deltas"]["correct_work_per_second"] == 0
    assert pair["a"]["serving_telemetry"]["metrics"][RATE]["value"] is None
    telemetry = pair["b"]["serving_telemetry"]
    assert telemetry["scope"] == "server-wide"
    assert "latest SGLang scheduler gauges" in telemetry["attribution"]
    assert "earlier interval" in telemetry["attribution"]
    assert "counter" not in telemetry["attribution"]
    values = telemetry["metrics"]
    if multi:
        assert values[RATE]["value"] == [
            {"labels": {"tp_rank": "0"}, "acceptance_ratio": .75},
            {"labels": {"tp_rank": "1"}, "acceptance_ratio": 0.0},
        ]
        assert values[LENGTH]["value"] == [
            {"labels": {"tp_rank": "0"}, "acceptance_length": 2.5},
            {"labels": {"tp_rank": "1"}, "acceptance_length": 1.0},
        ]
    else:
        assert values[RATE]["value"] == .75
        assert values[LENGTH]["value"] == 2.5
    assert "PRIVATE_" not in response.text


@pytest.mark.parametrize("failure", ["wrong-series", "counter-series", "boolean-scalar", "boolean-series"])
def test_invalid_gauge_types_keep_later_pairs(tmp_path, failure):
    from tests.test_sglang_spec_decode import LENGTH, RATE, derived, scrape

    for index, name in enumerate("acd"):
        _saved_load(tmp_path, name, index)
    report, path = _saved_load(tmp_path, "b", 1)
    snapshot = scrape()
    snapshot["samples"] += scrape(1, 0, rank="1")["samples"]
    stats = derived(snapshot)
    if failure == "wrong-series":
        stats[RATE]["value"] = stats[LENGTH]["value"]
    elif failure == "counter-series":
        stats["spec_decode_drafts"].update(value=stats[LENGTH]["value"], state="measured")
    elif failure == "boolean-scalar":
        stats[RATE]["value"] = True
    else:
        stats[RATE]["value"][0]["acceptance_ratio"] = True
    report.observations["targets"] = {"local": {"serving_telemetry": {
        "derived": stats, "snapshots": [snapshot],
    }}}
    path.write_text(report.model_dump_json())
    response = _experiment(_browser(tmp_path), _pair("a", "b"), _pair("c", "d"))
    assert response.status_code == 200, response.text
    broken, intact = response.json()["pairs"]
    assert broken["status"] == "invalid", broken
    assert "B: Saved serving telemetry is invalid." in broken["reasons"]
    assert broken["b"]["observation"] and broken["b"]["serving_telemetry"] is None
    assert intact["status"] == "matched"


def test_experiment_suppresses_paths_and_excerpts_at_start_of_reason(tmp_path):
    _saved_load(tmp_path, "a", 0)
    report, path = _saved_load(tmp_path, "b", 1)
    point = report.checks[0].metrics["points"][0]
    point["reason"] = "Input unavailable at /Users/PRIVATE_PATH/.cache/my-model.\nCheck the recorded counts."
    point["groups"][0]["reason"] = 'Expected: "PRIVATE_A"; received: "PRIVATE_B".\nScore coverage was incomplete.'
    path.write_text(report.model_dump_json())
    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    assert response.status_code == 200, response.text
    pair, = response.json()["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert "Check the recorded counts." in pair["b"]["observation"]["reason"]
    assert "Score coverage was incomplete." in pair["b"]["observation"]["groups"][0]["reason"]
    assert "PRIVATE_" not in response.text


def test_experiment_includes_sanitized_point_and_group_reasons(tmp_path):
    _saved_load(tmp_path, "a", 0)
    report, b = _saved_load(tmp_path, "b", 1)
    point = report.checks[0].metrics["points"][0]
    point["reason"] = 'Point reason. Expected: "PRIVATE_EXPECTED"; received: "PRIVATE_ANSWER".'
    point["groups"][0]["reason"] = 'Group reason. Expected: "PRIVATE_GROUP"; received: "PRIVATE_RESPONSE".'
    b.write_text(report.model_dump_json())
    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    assert response.status_code == 200, response.text
    pair, = response.json()["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["b"]["observation"]["reason"].startswith("Point reason.")
    assert pair["b"]["observation"]["groups"][0]["reason"].startswith("Group reason.")
    assert "PRIVATE_" not in response.text


def test_experiment_rejects_all_uses_of_copied_embedded_id(tmp_path):
    for index, name in enumerate(("a", "b", "c")):
        _saved_load(tmp_path, name, index)
    shutil.copytree(tmp_path / "a", tmp_path / "copy-a")
    response = _experiment(_browser(tmp_path), _pair("a", "b"), _pair("copy-a", "c"))
    assert response.status_code == 200
    assert response.json()["summary"]["invalid"] == 2
    for pair in response.json()["pairs"]:
        assert pair["a"]["run_id"] == "a"
        assert any("appears more than once" in reason for reason in pair["reasons"])


def test_concurrent_report_replacement_excludes_its_side(tmp_path, monkeypatch):
    for index, name in enumerate(("a", "b", "c", "d")):
        _saved_load(tmp_path, name, index)
    real_read = web._report

    def interrupted_read(path):
        report = real_read(path)
        if path.parent.name == "b":
            path.unlink()
        return report

    monkeypatch.setattr(web, "_report", interrupted_read)
    response = _experiment(_browser(tmp_path), _pair("a", "b"), _pair("c", "d"))
    assert response.status_code == 200, response.text
    raced, intact = response.json()["pairs"]
    assert raced["status"] == "invalid"
    assert raced["b"]["run_id"] is None
    assert any("Refresh History" in reason for reason in raced["reasons"])
    assert intact["status"] == "matched"


@pytest.fixture
def web_auto_auth():
    return False


@pytest.mark.parametrize(("route", "body"), [
    ("/api/runs/missing/recheck", {"target": "local", "first_output_ms": 500}),
    ("/api/experiments", {"target": "local", "point_id": "point", "pairs": [_pair("a", "b")]}),
])
def test_saved_analysis_routes_reuse_local_auth_origin_and_json(tmp_path, route, body):
    anonymous = _browser(tmp_path, authorized=False)
    assert anonymous.post(route, json=body).status_code == 401
    browser = _browser(tmp_path)
    assert browser.post(route, json=body, headers={"Origin": "http://foreign.invalid"}).status_code == 403
    assert browser.post(route, content="{}", headers={"Content-Type": "text/plain"}).status_code == 415


def test_saved_analysis_checks_request_shapes_and_reader_status(tmp_path):
    browser = _browser(tmp_path)
    route = "/api/runs/missing/recheck"
    for body in ({}, {"target": "local"}, {"target": "local", "first_output_ms": None},
                 {"target": "local", "first_output_ms": "1"}, {"target": "local", "first_output_ms": True},
                 {"target": "local", "first_output_ms": 0}, {"target": "local", "min_correctness": 1.1},
                 {"target": "local", "first_output_ms": 1, "min_correctness": None},
                 {"target": "local", "min_correctness": 1, "extra": 1}):
        assert browser.post(route, json=body).status_code == 422, body
    assert browser.post(route, json={"target": "local", "min_correctness": 0}).status_code == 404
    for rows in ([], [_pair("../a", "b")], [_pair("/a", "b")], [_pair("a", "b", "CD")],
                 [{**_pair("a", "b"), "extra": "forbidden"}]):
        assert _experiment(browser, *rows).status_code == 422, rows
    folder = tmp_path / "foreign"
    folder.mkdir()
    (folder / "report.json").write_text('{"schema_version":"7"}')
    assert browser.post("/api/runs/foreign/recheck", json={"target": "local", "first_output_ms": 1}).status_code == 410


def test_experiment_preserves_changed_measurement_status_with_same_value(tmp_path):
    for minute, name in enumerate(("a", "b")):
        report, path = _saved_load(tmp_path, name, minute)
        report.observations["targets"] = {"local": {"deployment": {"fields": {
            "serving.context_limit": {"configured": {
                "value": 4096, "status": "stale" if minute else "unverified",
                "scope": "PRIVATE_SCOPE", "provenance": "PRIVATE_PROVENANCE",
            }},
        }}}}
        path.write_text(report.model_dump_json())

    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    assert response.status_code == 200
    field, = response.json()["pairs"][0]["deployment_differences"]["fields"]
    assert field["change"] == "changed"
    assert field["baseline"]["configured"] == {"value": 4096, "status": "unverified"}
    assert field["current"]["configured"] == {"value": 4096, "status": "stale"}
    assert "PRIVATE_" not in response.text


@pytest.mark.parametrize(("before", "after", "matched"), [
    (None, "http://PRIVATE_PROXY:8888", False),
    ("http://PRIVATE_PROXY:8888", "http://PRIVATE_PROXY:9999", False),
    ("http://PRIVATE_PROXY:8888", "http://PRIVATE_PROXY:8888", True),
])
def test_experiment_checks_proxy_privately_in_cli_and_browser(tmp_path, capsys, before, after, matched):
    paths = []
    for minute, (name, proxy) in enumerate((("a", before), ("b", after))):
        report, path = _saved_load(tmp_path, name, minute)
        report.manifest["config"]["proxy"] = proxy
        path.write_text(report.model_dump_json())
        paths.append(str(path))

    assert main(["experiment", "--target", "local", "--point", "point", "--pair", "AB", *paths, "--json"]) == 0
    response = _experiment(_browser(tmp_path), _pair("a", "b"))
    assert response.status_code == 200
    for output in (capsys.readouterr().out, response.text):
        assert "PRIVATE_PROXY" not in output
        pair, = json.loads(output)["pairs"]
        assert (pair["status"] == "matched") is matched, pair["reasons"]
        if not matched:
            assert any("proxy" in reason.lower() for reason in pair["reasons"])
            assert pair["deltas"] is pair["group_deltas"] is pair["repeatability"] is None
