"""The correctness API only publishes aggregate results from retained evidence."""

import json

import pytest

from giraffe.answer_evaluation import correctness_reason_text, recheck_correctness
from giraffe.cli import main
from tests.test_runner import client as client
from tests.test_saved_analysis_api import _browser, _snapshot, no_endpoint as no_endpoint
from tests.test_saved_correctness import saved_run as saved_run


def test_correctness_api_uses_same_saved_verdict_as_cli(saved_run, no_endpoint, tmp_path, capsys):
    _, saved, path = saved_run(retention="all", unscored=1, original_min=.95)
    assert any(row.output == "25 cards" for row in saved.requests)
    folder = tmp_path / "history"
    folder.mkdir()
    path.rename(folder / "report.json")
    before = _snapshot(tmp_path)
    no_endpoint()
    http = _browser(tmp_path)
    route = "/api/runs/history/recheck"
    response = http.post(route, json={"target": "service", "min_correctness": .9})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["run_id"] == saved.run_id
    assert result["check_id"] == "correctness"
    assert "caveat" not in result
    assert result["original"]["status"] == "fail"
    assert result["revised"]["status"] == "inconclusive"
    assert result["revised"]["accuracy"] == 8 / 9
    assert (result["revised"]["attempted"], result["revised"]["completed"], result["revised"]["scored"],
            result["revised"]["correct"]) == (10, 10, 9, 8)
    library = recheck_correctness(saved, target="service", min_correctness=.9)
    assert main(["recheck", str(folder), "--min-correctness", ".9", "--target", "service", "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    for verdict in ("original", "revised"):
        assert cli[verdict] == library[verdict]
        public = {key: value for key, value in library[verdict].items() if key not in {"evidence_ids", "reason"}}
        assert result[verdict] == {**public, "accuracy": 8 / 9,
                                   "reason": correctness_reason_text(library[verdict]["reason"], "none")}
    assert "25 cards" not in response.text
    assert http.post(route, json={"target": "service", "min_correctness": 0}).status_code == 200
    assert _snapshot(tmp_path) == before


def test_correctness_api_keeps_unverified_concurrency_caveat(saved_run, no_endpoint, tmp_path):
    _, saved, path = saved_run(stream=False, wrong=0)
    folder = tmp_path / "history"
    folder.mkdir()
    path.rename(folder / "report.json")
    before = _snapshot(tmp_path)
    no_endpoint()
    browser = _browser(tmp_path)
    for limit in (1, .9):
        response = browser.post("/api/runs/history/recheck", json={"target": "service", "min_correctness": limit})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["original"]["status"] == result["revised"]["status"] == "pass"
        assert "concurrency" in result["caveat"].lower()
        assert result["caveat"] == recheck_correctness(saved, target="service", min_correctness=limit)["caveat"]
    assert _snapshot(tmp_path) == before


@pytest.mark.realtime(reason="Run web worker through finalization and GC measurement on its own event loop")
async def test_web_created_run_supports_both_rechecks(tmp_path, client, capsys):
    from tests.test_web import browser, config, finished, start

    values = config(checks=["first_output", "correctness"], samples=2, concurrency=1,
                    limits={"first_output_ms": 800, "min_samples": 2, "min_correctness": 1},
                    retention="none")
    async with browser(tmp_path) as http:
        identifier = await start(http, values)
        assert (await finished(http, identifier))["state"] == "completed"
    # report.html is written after the run finishes. Stopping the server settles the folder.
    async with browser(tmp_path) as http:
        folder = tmp_path / identifier
        before = _snapshot(folder)
        path = folder / "report.json"
        report = json.loads(path.read_bytes())
        health = report["observations"]["client_timing_health"]
        assert {"gc_pause_count", "gc_pause_total_ms", "gc_pause_max_ms"} <= health.keys()
        criteria = (("first_output_ms", 900), ("min_correctness", .9))
        for field, limit in criteria:
            response = await http.post(f"/api/runs/{identifier}/recheck", json={"target": "local", field: limit})
            assert response.status_code == 200, response.text
            option = "--" + field.replace("_", "-")
            assert main(["recheck", str(folder), option, str(limit), "--json"]) == 0
            cli = json.loads(capsys.readouterr().out)
            for side in ("original", "revised"):
                assert response.json()[side]["status"] == cli[side]["status"] == "pass"
        assert _snapshot(folder) == before

        # Even a non-overlapping delay is part of the original scheduling evidence.
        health["overflow_window"] = {"start_ms": 100000, "end_ms": 100200, "lag_ms": 150}
        path.write_text(json.dumps(report))
        for field, limit in criteria:
            response = await http.post(f"/api/runs/{identifier}/recheck", json={"target": "local", field: limit})
            assert response.status_code == 422
            assert "evaluation inputs" in response.text


@pytest.mark.parametrize(("check_id", "field", "limit"), [
    ("first_output", "first_output_ms", 500), ("correctness", "min_correctness", .9),
])
@pytest.mark.parametrize("damage", ["missing_required", "coerced_required", "not_selected"])
def test_recheck_requires_explicit_saved_selection(saved_run, no_endpoint, tmp_path,
                                                   check_id, field, limit, damage):
    _, _, path = saved_run(checks=["first_output", "correctness"])
    report = json.loads(path.read_bytes())
    selected = next(c for c in report["checks"] if c["id"] == check_id)
    if damage == "missing_required":
        del selected["required"]
    elif damage == "coerced_required":
        selected["required"] = 1
    else:
        report["manifest"]["config"]["checks"].remove(check_id)
    folder = tmp_path / "history"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps(report))
    no_endpoint()
    http = _browser(tmp_path)
    assert http.get("/api/runs/history").status_code == 200
    response = http.post("/api/runs/history/recheck", json={"target": "service", field: limit})
    assert response.status_code == 422, response.text
    assert main(["recheck", str(folder), "--" + field.replace("_", "-"), str(limit)]) == 4
