"""The correctness API only publishes aggregate results from retained evidence."""

import json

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
