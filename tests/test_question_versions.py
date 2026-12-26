"""Question version and grading contracts through saved-report comparison."""

import json

import pytest

from giraffe.cli_parser import load_report
from giraffe.reporting import compare_baseline, write_report
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_answer_change_conditions import saved_pair
from tests.test_answer_changes import answer, five_of_six, question_spec, recorded, versioned_report
from tests.test_report_export import page_payload
from tests.test_web import browser
from tests.test_workloads import config
from tests.virtual_clock import run_virtual


def _comparison(current, baseline):
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    pairs = sum(changes["counts"].values())
    for side in ("baseline", "current"):
        assert changes["scorable"][side] == pairs + changes["unmatched"][side]
    return changes


def test_edited_question_and_reused_text_under_a_different_id_stay_unmatched(tmp_path):
    baseline = five_of_six("baseline", 0)
    current = five_of_six("current", 1)
    current.requests[1] = answer(
        "current", 1, False, fixture_id="arithmetic-v2",
        question="Edited question 1", expected="Private expected 1",
    )
    current.requests[0].fixture_id = "renamed"
    baseline = load_report(write_report(baseline, tmp_path / "baseline"))
    current = load_report(write_report(current, tmp_path / "current"))
    changes = _comparison(current, baseline)
    assert changes["counts"]["unchanged_correct"] == sum(changes["counts"].values()) == 4
    assert changes["unmatched"]["reasons"]["question_changed"] == {"baseline": 1, "current": 1}
    assert changes["unmatched"]["reasons"]["only_in_one_run"] == {"baseline": 1, "current": 1}
    assert changes["changes"] == {"correct_to_incorrect": [], "incorrect_to_correct": []}


@pytest.mark.parametrize("scorer, before, equivalent, changed", [
    ("exact", {"expected": "River Bend"}, {"expected": " River   Bend "}, {"expected": "River Bank"}),
    ("contains", {"expected": "River Bend"}, {"expected": " River\nBend "}, {"expected": "River Bank"}),
    ("none", {"must_not_contain": ["foo", "wrong"]}, {"must_not_contain": ["wrong", "foo"]},
     {"must_not_contain": ["bar", "wrong"]}),
])
def test_saved_assertion_equivalence_allows_real_grade_change(tmp_path, scorer, before, equivalent, changed):
    def save(run_id, options, reply):
        report = versioned_report(run_id)
        report.requests = [recorded(run_id, 0, question_spec(scorer=scorer, **options), reply)]
        return load_report(write_report(report, tmp_path / run_id))

    baseline = save("baseline", before, "River Bend")
    assert baseline.requests[0].score is True
    for name, options in (("equivalent", equivalent), ("changed", changed)):
        current = save(name, options, "wrong")
        assert current.requests[0].score is False
        changes = _comparison(current, baseline)
        assert changes["counts"]["correct_to_incorrect"] == (name == "equivalent")
        assert changes["unmatched"]["reasons"]["question_changed"] == dict.fromkeys(
            ("baseline", "current"), int(name == "changed"),
        )


@pytest.mark.parametrize("change", ["irrelevant", "choice", "missing_choice", "missing_manifest"])
def test_saved_choice_grading_revision_only_affects_relevant_observations(tmp_path, change):
    def saved(run_id, correct):
        report = versioned_report(run_id)
        choice = question_spec("A) One\nB) Two", "B", fixture_id="choice", scorer="choice")
        report.requests = [
            recorded(run_id, 0, choice, "B) Two"),
            answer(run_id, 1, correct, fixture_id="exact"),
        ]
        if run_id == "baseline" and change == "choice":
            report.manifest["grading_versions"]["choice"] = 1
            report.requests[0].score = False
        if run_id == "current":
            if change == "irrelevant":
                report.manifest["grading_versions"]["json"] += 1
            elif change == "missing_choice":
                del report.manifest["grading_versions"]["choice"]
            elif change == "missing_manifest":
                del report.manifest["grading_versions"]
        return load_report(write_report(report, tmp_path / run_id))

    baseline, current = saved("baseline", True), saved("current", False)
    assert baseline.requests[0].score is (change != "choice")
    assert current.requests[0].score is True
    changes = _comparison(current, baseline)
    assert changes["counts"]["correct_to_incorrect"] == (change != "missing_manifest")
    assert changes["counts"]["unchanged_correct"] == (change == "irrelevant")
    reasons = changes["unmatched"]["reasons"]
    assert changes["scorable"] == {"baseline": 2, "current": 2}
    assert changes["coverage"] == {"baseline": "known", "current": "known"}
    recapture = change == "missing_manifest"
    revised = int(change in {"choice", "missing_choice"})
    assert reasons["grading_changed"] == {"baseline": revised, "current": revised}
    assert reasons["missing_identity"] == {"baseline": 0, "current": 2 * recapture}
    assert reasons["only_in_one_run"] == {"baseline": 2 * recapture, "current": 0}


@pytest.mark.parametrize("repeat", [False, True])
def test_missing_evaluation_preserves_coverage_and_blocks_only_the_possible_match(tmp_path, repeat):
    current, baseline = five_of_six("current", 1), five_of_six("baseline", 0)
    if repeat:
        old = baseline.requests[1]
        baseline.requests.append(old.model_copy(update={"id": "baseline-repeat", "score": False}))
    damaged = baseline.requests[-1] if repeat else baseline.requests[1]
    damaged.score = None
    damaged.evaluation = None
    damaged.question_version = None

    baseline = load_report(write_report(baseline, tmp_path / "baseline"))
    current = load_report(write_report(current, tmp_path / "current"))
    result = _comparison(current, baseline)
    assert result["scorable"] == {"baseline": 6 + repeat, "current": 6}
    assert result["counts"]["unchanged_correct"] == 4
    assert result["counts"]["incorrect_to_correct"] == 1
    assert result["counts"]["correct_to_incorrect"] == 0
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1 + repeat, "current": 1}


@pytest.mark.realtime(reason="Runs the in-process browser app lifecycle and report export")
async def test_explicit_json_null_can_pair_but_missing_reference_stays_unmatched_after_rewrites(tmp_path):
    def save(run_id, expected, output, *, provided=True):
        report = versioned_report(run_id)
        spec = question_spec(
            scorer="json", expected=expected, expected_provided=provided, schema={"type": ["null", "integer"]},
        )
        report.requests = [recorded(run_id, 0, spec, output)]
        report.manifest["config"]["retention"] = "none"
        return write_report(report, tmp_path / run_id)

    current_path = save("current", 1, "1")
    original = json.loads(current_path.read_text())
    request, = original["requests"]
    assert request["evaluation"].pop("expected") == 1
    current_path.write_text(json.dumps(original))
    baseline = load_report(save("baseline", None, "null"))
    null_current = load_report(save("null-control", None, "1"))
    schema_only = load_report(save("schema-only", None, "null", provided=False))
    assert _comparison(null_current, baseline)["counts"]["correct_to_incorrect"] == 1
    assert _comparison(schema_only, baseline)["unmatched"]["reasons"]["question_changed"] == {
        "baseline": 1, "current": 1,
    }

    async with browser(tmp_path) as client:
        snapshots = []
        for name in ("baseline", "null-control"):
            response = await client.post("/api/baselines", json={"run_id": name, "name": name})
            assert response.status_code == 201, response.text
            snapshots.append(response.json())
        files = {path: path.read_bytes() for path in (tmp_path / ".baselines").rglob("*.json")}

        for snapshot in (*snapshots, snapshots[0]):
            response = await client.post("/api/runs/current/compare", json={"baseline_id": snapshot["id"]})
            assert response.status_code == 200, response.text
            saved = load_report(current_path)
            assert saved.baseline["run_id"] == snapshot["run_id"]
            changes = saved.baseline["targets"][0]["answer_changes"]
            assert changes["scorable"] == {"baseline": 1, "current": 1}
            assert sum(changes["counts"].values()) == 0
            assert changes["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}
            assert json.loads(current_path.read_text())["requests"] == original["requests"]
            page = page_payload((current_path.parent / "report.html").read_text())
            assert page["detail"]["baseline_id"] == snapshot["id"]
            assert page["detail"]["report"]["baseline"]["targets"][0]["answer_changes"]["counts"] == changes["counts"]
            assert all(path.read_bytes() == content for path, content in files.items())

    async with browser(tmp_path) as client:
        detail = (await client.get("/api/runs/current")).json()
        assert detail["baseline_id"] == snapshots[0]["id"]
        assert detail["report"]["baseline"]["targets"][0]["answer_changes"]["scorable"] == {"baseline": 1, "current": 1}


def test_failed_forbidden_only_candidate_with_missing_identity_and_ungraded_failure(tmp_path):
    def saved(run_id, failed):
        report = versioned_report(run_id)
        checked = question_spec(
            fixture_id="forbidden", scorer="none", expected=None, must_not_contain=["Private forbidden"],
        )
        unchecked = question_spec(fixture_id="ungraded", scorer="none", expected=None)
        watched = recorded(run_id, 0, checked, "Clean output")
        ungraded = recorded(run_id, 1, unchecked, "Clean output")
        if failed:
            details = {"status": "failed", "valid": False, "score": None, "evaluation": None, "question_version": None}
            watched = watched.model_copy(update=details)
            ungraded = ungraded.model_copy(update=details)
        report.requests = [watched, ungraded, answer(run_id, 2, not failed, fixture_id="sibling")]
        return load_report(write_report(report, tmp_path / run_id))

    result = _comparison(saved("current", True), saved("baseline", False))
    assert result["scorable"] == {"baseline": 2, "current": 2}
    assert result["counts"]["correct_to_incorrect"] == 1
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 1}


def test_unknown_legacy_intent_does_not_invent_a_candidate_or_a_pair(tmp_path):
    baseline = five_of_six("baseline", 0)
    current = five_of_six("current", 1)
    current.requests[1] = current.requests[1].model_copy(update={
        "status": "failed", "valid": False, "answer_checked": None, "score": None,
        "evaluation": None, "question_version": None,
    })
    current = load_report(write_report(current, tmp_path / "current"))
    result = _comparison(current, baseline)
    assert result["coverage"] == {"baseline": "known", "current": "unavailable"}
    assert result["scorable"] == {"baseline": 6, "current": 5}
    assert result["unmatched"]["reasons"]["unidentified"] == {"baseline": 1, "current": 0}
    assert result["counts"]["incorrect_to_correct"] == 1
    assert result["counts"]["unchanged_correct"] == 4
    assert result["counts"]["correct_to_incorrect"] == 0


def test_counts_survive_reordered_records_and_regenerated_request_ids():
    baseline = five_of_six("baseline", 0)
    current = five_of_six("current", 1)
    original = _comparison(current, baseline)
    for report in (baseline, current):
        report.requests.reverse()
        for index, request in enumerate(report.requests):
            request.id = f"{report.run_id}-regenerated-{index}"
    regenerated = _comparison(current, baseline)
    assert regenerated["counts"] == original["counts"]
    assert regenerated["unmatched"] == original["unmatched"]
    changed, = regenerated["changes"]["correct_to_incorrect"]
    assert changed["fixture_id"] == "arithmetic-v2"
    assert changed["baseline_id"] == "baseline-regenerated-4"
    assert changed["current_id"] == "current-regenerated-4"


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize(("metadata", "condition_id"), [
    ({}, None),
    ({"profile": "conversation:default"}, None),
    ({"scenario": "repeated_conversations"}, None),
    ({"mode": "live", "session_id": "authored", "conversation_sequence": 1}, None),
    ({"profile": "conversation:default"}, "multi_user_1_measurement"),
    ({"scenario": "repeated_conversations"}, "warm"),
    ({"profile": "conversation:default", "window_id": "multi_user_1_measurement"}, "custom-label"),
])
def test_restrictive_retention_preserves_authored_shared_history(tmp_path, monkeypatch, metadata, condition_id):
    messages = [
        {"role": "user", "content": "What is six times seven?"},
        {"role": "assistant", "content": "Forty two!"},
        {"role": "user", "content": "Return 42"},
    ]
    fixtures = tmp_path / "custom.json"
    fixtures.write_text(json.dumps([{
        "fixture_id": "authored", "check_ids": ["correctness", "multi_user"], "condition_id": condition_id,
        "workload": metadata, "messages": messages, "scorer": "exact", "expected": "42",
    }]))
    settings = {
        "checks": ["correctness", "multi_user"], "custom_fixtures": str(fixtures),
        "concurrency": 1, "samples": 4,
        "multi_user": {"levels": [1], "duration_seconds": .2, "warmup_seconds": 0},
    }
    baseline, current = saved_pair(
        tmp_path, monkeypatch, fault_contains="Return 42", baseline=settings, current=settings,
    )
    for report, grade in ((baseline, True), (current, False)):
        item, = [record for record in report.requests
                 if record.fixture_id == "authored" and record.scenario == "correctness_c1"]
        assert "multi_user" in item.check_ids
        assert item.condition_id == (condition_id or "correctness_c1")
        assert item.evaluation.messages == messages
        assert item.score is grade
    changes = _comparison(current, baseline)
    assert any(
        item["fixture_id"] == "authored" and item["scenario"] == "correctness_c1"
        for item in changes["changes"]["correct_to_incorrect"]
    )


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("retention", ["none", "failures", "all"])
def test_restrictive_retention_redacts_live_multi_user_history_with_damaged_metadata(
    tmp_path, monkeypatch, retention,
):
    with SimEndpoint(first_token_delay=.012, chunk_delay=.008) as endpoint:
        fresh = run_virtual(monkeypatch, run_suite(config(
            endpoint, checks=["sessions", "multi_user"], concurrency=1, retention=retention, max_memory_mb=0,
            sessions={"modes": ["live"], "delay_seconds": 0},
            multi_user={"levels": [1], "duration_seconds": .25, "warmup_seconds": 0,
                        "conversations": {"modes": ["live", "fixed"], "delay_seconds": 0}},
        )))
    live = next(record for record in fresh.requests
                if record.check_ids == ["multi_user"] and record.workload.get("mode") == "live"
                and record.workload.get("turn_id") == 1)
    fixed = next(record for record in fresh.requests
                 if record.check_ids == ["multi_user"] and record.workload.get("mode") == "fixed"
                 and record.workload.get("turn_id") == 1)
    ordinary = next(record for record in fresh.requests if record.scenario == "session_live_turn1")
    private = "PRIVATE_PRIOR_MULTI_USER_REPLY"
    assert live.evaluation.messages[1]["role"] == "assistant"
    live.evaluation.messages[1]["content"] = private
    live.workload["request_source"] = "custom_fixtures"
    damaged = live.model_copy(update={
        "id": f"{live.id}-damaged", "check_ids": ["correctness"], "scenario": "imported",
        "condition_id": None, "workload": {"request_source": "custom_fixtures",
                                         "session_id": live.workload["session_id"], "mode": "fixed"},
    })
    sparse = damaged.model_copy(update={
        "id": f"{live.id}-sparse", "check_ids": [],
        "workload": {"request_source": "custom_fixtures", "profile": live.workload["profile"]},
    })
    fresh.requests.extend([damaged, sparse])

    path = write_report(fresh, tmp_path)
    saved = {record.id: record for record in load_report(path).requests}
    assert (private in path.read_text()) is (retention == "all")
    for record in (live, damaged, sparse):
        assert saved[record.id].evaluation.messages[1]["content"] == (private if retention == "all" else "")
    for record in (fixed, ordinary):
        assert record.evaluation.messages[1]["content"]
        assert saved[record.id].evaluation.messages == record.evaluation.messages
