"""Machine-readable comparability preserves the existing human explanations."""

import json

import pytest

from giraffe import states
from giraffe.models import RunReport
from giraffe.reporting import compare_baseline
from tests.test_reporting import make_report


def test_identical_runs_are_comparable():
    current = make_report()
    compared = compare_baseline(current, current)
    assert compared.baseline["comparability"] == "comparable"
    target = compared.baseline["targets"][0]
    assert target["comparability"] == "comparable"
    assert target["reasons"] == target["reason_details"] == []


@pytest.mark.parametrize("baseline_version", [None, 1, 2])
@pytest.mark.parametrize("current_version", [None, 1, 2])
def test_comparison_requires_both_sides_on_current_outcome_counting(current_version, baseline_version):
    current = make_report()
    current.manifest.pop("outcome_counting_version", None)
    previous = current.model_copy(deep=True)
    for run, version in ((current, current_version), (previous, baseline_version)):
        if version is not None:
            run.manifest["outcome_counting_version"] = version
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    details = [{key: detail[key] for key in ("code", "text", "side") if key in detail}
               for detail in target["reason_details"]
               if detail["code"] in {"outcome_counting_differs", "outcome_counting_outdated"}]
    current_ok = current_version == states.OUTCOME_COUNTING_VERSION
    baseline_ok = baseline_version == states.OUTCOME_COUNTING_VERSION
    if current_ok and baseline_ok:
        expected = []
    elif current_ok:
        expected = [{"code": "outcome_counting_differs", "side": "baseline",
                     "text": "Request outcome counting rules differ; rerun the baseline."}]
    elif baseline_ok:
        expected = [{"code": "outcome_counting_differs", "side": "current",
                     "text": "Request outcome counting rules differ; rerun the current run."}]
    else:
        # Equal old versions (absent == 1) are still not comparable.
        expected = [{"code": "outcome_counting_outdated",
                     "text": "Both reports use older request outcome counting rules; rerun both runs."}]
    assert details == expected
    verdict = "comparable" if not expected else "not_comparable"
    assert result.baseline["comparability"] == target["comparability"] == verdict


@pytest.mark.parametrize("change,named", [
    ({}, True),
    ({"valid": False}, False),
    # Builds that recorded the warning: a missing one means no loop.
    ({"response_warnings": []}, False),
    ({"response_warnings": [], "output": "", "output_chars": 5000}, False),
    # Earlier builds: the saved text decides, then its length. A loop needs at least 64 characters.
    ({"predates_warning": True}, True),
    ({"predates_warning": True, "response_warnings": []}, False),
    ({"predates_warning": True, "response_warnings": [], "output": "the box is gray. " * 40}, True),
    ({"predates_warning": True, "response_warnings": [], "output": "<think>" + "the box is gray. " * 40}, False),
    ({"predates_warning": True, "response_warnings": [], "output": "", "output_chars": 64}, True),
    ({"predates_warning": True, "response_warnings": [], "output": "", "output_chars": 63}, False),
    ({"predates_warning": True, "response_warnings": [], "output": "", "output_chars": 0}, False),
    ({"finish_reason": "stop"}, False),
    ({"score": True}, False),
    ({"scorer": "judge"}, False),
    ({"required": False}, False),
    ({"target": "other"}, False),
])
def test_answer_scoring_reason_needs_a_loop_the_older_rules_left_unscored(change, named):
    from giraffe.models import EvaluationEvidence

    current = make_report()
    current.manifest["answer_scoring_version"] = states.ANSWER_SCORING_VERSION
    previous = current.model_copy(deep=True)
    del previous.manifest["answer_scoring_version"]
    change = dict(change)
    if change.pop("predates_warning", False):
        del previous.manifest["config"]["prefill"]
    required, scorer = change.pop("required", True), change.pop("scorer", "contains")
    for run in (current, previous):
        run.checks[0].required = required
    previous.requests[0] = previous.requests[0].model_copy(update={
        "finish_reason": "length", "score": None, "response_warnings": ["repeated_tail"],
        "evaluation": EvaluationEvidence(messages=[], scorer=scorer, expected="42"), **change})
    target, = compare_baseline(current, previous).baseline["targets"]
    reasons = [detail for detail in target["reason_details"] if detail["code"] == "answer_scoring_differs"]
    # Serving shares the request but is not decided by answers.
    assert reasons == ([{"code": "answer_scoring_differs", "side": "baseline",
                         "text": "Answer scoring rules differ for correctness; rerun the baseline run."}] if named else [])


def test_older_counting_pair_with_different_retention_is_not_comparable():
    """Two reports saved by main (counting v1, schema 6): identical results, retention all vs none.

    Each has 20 valid tool-call replies and 20 replies that hit the output limit
    after reasoning, with no answer, no call and no reasoning-token count. Removing
    the response body under `retention: none` removed the only budget evidence.
    """
    from giraffe.client import NO_ANSWER_ERROR
    from giraffe.models import RequestRecord

    def saved(run_id, retained):
        report = make_report(run_id, count=40)
        stop = {"status": "failed", "valid": False, "finish_reason": "length", "output": "",
                "error": NO_ANSWER_ERROR, "reasoning_tokens": None, "score": None,
                "reasoning": "thinking" if retained else ""}
        for index in range(20, 40):
            data = {**report.requests[index].model_dump(mode="json"), **stop}
            data.pop("reasoning_stripped", None)  # main never wrote this key
            data.pop("outcome", None)
            report.requests[index] = RequestRecord.model_validate(data)
        # Load the file without its counting-version key, as main wrote it.
        data = json.loads(report.model_dump_json())
        data["manifest"].pop("outcome_counting_version", None)
        for item in data["requests"]:
            item.pop("outcome", None)
        return RunReport.model_validate(data)

    assert saved("x", True).schema_version == "8"
    assert saved("x", True).manifest["outcome_counting_version"] == 1
    result = compare_baseline(saved("current", False), saved("baseline", True))
    target = result.baseline["targets"][0]
    assert result.baseline["comparability"] == target["comparability"] == "not_comparable"
    assert [detail["code"] for detail in target["reason_details"]] == ["outcome_counting_outdated"]
    assert target["reasons"] == ["Both reports use older request outcome counting rules; rerun both runs."]
    assert result.overall != "fail"
    assert not any(row.get("status") == "fail" for row in target.get("comparisons", []))


@pytest.mark.usefixtures("local_tokenizer")
def test_access_only_comparison_retains_outcome_counting_reason():
    from giraffe.models import CheckResult
    from tests.test_gateway_access import config
    from tests.test_web import report

    current = report(config())
    current.checks = [CheckResult(id="gateway_access", target="proxy", title="Access", status="pass", summary="Observed")]
    current.manifest.update(gateway_access_workload_version=1, outcome_counting_version=2)
    previous = current.model_copy(deep=True)
    del previous.manifest["outcome_counting_version"]
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    assert target["reasons"] == ["Request outcome counting rules differ; rerun the baseline."]
    assert target["reason_details"][0]["code"] == "outcome_counting_differs"
    assert target["comparability"] == result.baseline["comparability"] == "not_comparable"


@pytest.mark.parametrize("codes,expected", [
    ([], "comparable"), (["setting_missing"], "unknown"),
    (["setting_unknown", "comparison_unavailable"], "unknown"),
    (["setting_missing", "schema_differs"], "not_comparable"),
    (["setting_differs"], "not_comparable"),
    (["target_unknown"], "unknown"), (["judge_incomplete"], "unknown"),
    (["user_delivery_zero_baseline"], "unknown"),
])
def test_reason_verdict_derivation(codes, expected):
    assert states.baseline_comparability(codes) == expected


@pytest.mark.parametrize("verdicts,expected", [
    ([], "comparable"), (["comparable", "comparable"], "comparable"),
    (["comparable", "unknown"], "unknown"),
    (["unknown", "not_comparable", "comparable"], "not_comparable"),
])
def test_worst_target_verdict(verdicts, expected):
    assert states.worst_baseline_comparability(verdicts) == expected


@pytest.mark.parametrize("change,code,verdict,text,side", [
    ("schema", "schema_differs", "not_comparable", "Report schema versions differ.", "current"),
    ("abort", "run_aborted", "not_comparable",
     "Current run was aborted; incomplete traffic cannot establish a regression.", "current"),
    ("setting", "setting_differs", "not_comparable", "Run setting overlap_models differs.", None),
    ("target", "target_absent", "not_comparable", "Target is absent from the baseline.", "baseline"),
    ("pack", "request_pack_unknown", "unknown",
     "Request pack identity is missing; comparability is unknown.", "baseline"),
])
def test_real_comparison_reasons(change, code, verdict, text, side):
    current = make_report()
    if change == "pack":
        current.manifest["config"].update(checks=["correctness"], request_source="request_pack", request_pack={
            "version": 1, "cases": [{"fixture_id": "answer", "messages": [{"role": "user", "content": "Return 42"}],
                                     "scorer": "exact", "expected": "42"}]})
        current.manifest["request_pack"] = {"sha256": "same-pack"}
    previous = current.model_copy(deep=True)
    if change == "schema":
        current.schema_version = "unsupported"
    elif change == "abort":
        current.abort_reason = states.STOP_CANCELLED_BY_USER
    elif change == "setting":
        current.manifest["config"]["overlap_models"] = True
    elif change == "target":
        previous.manifest["config"]["targets"][0]["name"] = "other"
    elif change == "pack":
        del previous.manifest["request_pack"]
    before = current.model_dump_json(), previous.model_dump_json()
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    assert target["reasons"] == [text]
    detail, = target["reason_details"]
    assert detail["text"] == text and detail["code"] == code
    assert detail.get("side") == side
    assert result.baseline["comparability"] == target["comparability"] == verdict
    assert (current.model_dump_json(), previous.model_dump_json()) == before
    if change == "setting":
        assert list(detail) == ["code", "key", "current", "baseline", "text"]
        assert detail == {"code": "setting_differs", "key": "overlap_models", "current": True, "baseline": False, "text": text}


def test_top_level_uses_worst_real_target():
    current = make_report()
    other = dict(current.manifest["config"]["targets"][0], name="other")
    current.manifest["config"]["targets"].append(other)
    previous = current.model_copy(deep=True)
    previous.manifest["config"]["targets"].pop()
    result = compare_baseline(current, previous)
    assert [t["comparability"] for t in result.baseline["targets"]] == ["comparable", "not_comparable"]
    assert result.baseline["comparability"] == "not_comparable"


@pytest.mark.usefixtures("local_tokenizer")
def test_gateway_access_transport_reason():
    from giraffe.models import CheckResult
    from tests.test_gateway_access import config
    from tests.test_web import report

    current = report(config())
    current.checks = [CheckResult(id="gateway_access", target="proxy", title="Access", status="pass", summary="Observed")]
    previous = current.model_copy(deep=True)
    previous.manifest["config"]["proxy"] = "http://forward-proxy"
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    text = "Gateway access transport settings differ."
    assert target["reasons"] == [text]
    assert target["reason_details"] == [{"code": "gateway_access_transport_differs", "text": text}]
    assert result.baseline["comparability"] == target["comparability"] == "not_comparable"


@pytest.mark.usefixtures("local_tokenizer")
def test_load_exclusion_reason():
    from tests.test_load_test_baseline import concurrent_report

    previous = concurrent_report()
    previous.checks[0].metrics = {"points": []}
    current = previous.model_copy(deep=True)
    current.requests[0].requested_max_tokens += 1
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    text, = target["reasons"]
    assert text == "load/load_primary_combinations_short_short_concurrent_c1.short_short: Requested work differs: requested output caps."
    assert target["reason_details"] == [{"code": "load_work_excluded", "text": text}]
    assert result.baseline["comparability"] == target["comparability"] == "not_comparable"


def test_missing_detail_is_guarded_and_keeps_production_fallback(monkeypatch, caplog):
    from giraffe.reporting import _comparison_reason_details

    with pytest.raises(AssertionError, match="Undeclared baseline reason code"):
        _comparison_reason_details(["New reason."], {})
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    with caplog.at_level("WARNING", logger="giraffe.states"):
        assert _comparison_reason_details(["New reason."], {}) == [
            {"code": "comparison_unavailable", "text": "New reason."}]
    assert "New reason." in caplog.text


@pytest.mark.parametrize("missing", [True, False, "tokens"])
def test_interference_missing_evidence_and_changed_work_have_distinct_verdicts(missing):
    from giraffe.multi_user_metrics import summarize
    from tests.test_multi_user_reporting import user_report
    from tests.test_multi_user_scenarios import matched_observation

    previous = user_report()
    source, records = matched_observation()
    previous.manifest["config"]["multi_user"].update(source["settings"])
    for window in source["windows"]:
        for item in records:
            if item.workload["window_id"] == window["id"]:
                item.target = "local"
                item.workload.update(scenario=window["scenario"], trigger=window["trigger"],
                                     heavy_profile=window["heavy_profile"], population=window["population"])
    previous.requests = records
    previous.checks[0].metrics["multi_user"] = summarize(source, records)
    current = previous.model_copy(deep=True)
    if missing == "tokens":
        current.requests[-1].output_tokens = None
        text = "Multi-user user-01 at 2 users: Matched heavy work differs or lacks observed token evidence."
        code, verdict = "user_delivery_incomplete", "unknown"
    elif missing:
        current.requests.pop(0)
        text = "Multi-user user-01 at 2 users: Matched control request evidence is incomplete."
        code, verdict = "user_delivery_incomplete", "unknown"
    else:
        current.requests[-1].input_tokens *= 2
        text = "Multi-user user-01 at 2 users: Matched heavy work differs or lacks observed token evidence."
        code, verdict = "user_delivery_differs", "not_comparable"
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert text in target["reasons"]
    matching = [detail for detail in target["reason_details"] if detail["text"] == text]
    assert matching and all(detail["code"] == code for detail in matching)
    assert target["comparability"] == verdict
    if missing:
        assert all(detail["side"] == "current" for detail in matching)


def test_repeated_user_reason_preserves_each_missing_side():
    from copy import deepcopy
    from tests.test_multi_user_reporting import user_report

    current = user_report()
    windows = current.checks[0].metrics["multi_user"]["windows"]
    other = deepcopy(windows[0])
    other.update(id="other-window", scenario="repeated_conversations")
    windows.append(other)
    clones = []
    for record in current.requests:
        clone = record.model_copy(deep=True, update={"id": "other-" + record.id})
        clone.workload.update(window_id="other-window", scenario="repeated_conversations")
        clones.append(clone)
    current.requests.extend(clones)
    for user in other["users"]:
        user["request_ids"] = ["other-" + request_id for request_id in user["request_ids"]]
    previous = current.model_copy(deep=True)
    # Both scenarios emit identical prose, but a different run lacks the coverage.
    windows[0]["users"][0]["coverage"]["status"] = "incomplete"
    previous.checks[0].metrics["multi_user"]["windows"][1]["users"][0]["coverage"]["status"] = "incomplete"
    target = compare_baseline(current, previous).baseline["targets"][0]
    text = "Multi-user user-01 at 5 users: Missing or incomplete shared-window coverage."
    matching = [detail for detail in target["reason_details"] if detail["text"] == text]
    assert matching == [
        {"code": "user_delivery_incomplete", "text": text, "side": "baseline"},
        {"code": "user_delivery_incomplete", "text": text, "side": "current"}]
    assert target["comparability"] == "unknown"


@pytest.mark.parametrize("missing", [True, False, "both_samples"])
def test_fairness_missing_exposure_and_changed_overlap(missing):
    from giraffe.multi_user_metrics import summarize
    from tests.test_multi_user_reporting import user_report

    previous = user_report()
    settings = previous.manifest["config"]["multi_user"]
    settings["pass_criteria"]["max_throughput_ratio"] = 1.1
    for request in previous.requests:
        request.stream = True
        request.answer_chunks = request.answer_reads = 3
        request.last_output_ms = 90
    source = previous.observations["targets"]["local"]["multi_user"]
    source["settings"] = settings
    previous.checks[0].metrics["multi_user"] = summarize(source, previous.requests)
    current = previous.model_copy(deep=True)
    sample = current.checks[0].metrics["multi_user"]["windows"][0]["fairness"]["users"][0]
    if missing == "both_samples":
        sample["valid_samples"] += 1
        previous.checks[0].metrics["multi_user"]["windows"][0]["fairness"]["users"][0]["valid_samples"] += 1
    else:
        sample["active_exposure_ms"] = None if missing else sample["active_exposure_ms"] / 2
    target = compare_baseline(current, previous).baseline["targets"][0]
    text = "Multi-user fairness at 5 users: Observed fairness work or overlap differs or lacks evidence."
    assert target["reasons"] == [text]
    detail, = target["reason_details"]
    assert detail["code"] == ("user_fairness_unknown" if missing else "user_fairness_differs")
    assert detail.get("side") == ("current" if missing is True else None)
    assert target["comparability"] == ("unknown" if missing else "not_comparable")


@pytest.mark.parametrize("missing_side", [None, "current", "baseline", "both"])
def test_target_identity_difference_and_missing_keys(missing_side):
    current = make_report()
    previous = current.model_copy(deep=True)
    key = "parent" if missing_side else "model"
    if missing_side:
        for side, run in (("current", current), ("baseline", previous)):
            if missing_side in {side, "both"}:
                del run.manifest["config"]["targets"][0][key]
    else:
        current.manifest["config"]["targets"][0][key] = "different-model"
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    text = f"Target {key} differs or is unknown."
    assert target["reasons"] == [text]
    detail, = target["reason_details"]
    assert detail["code"] == ("target_unknown" if missing_side else "target_differs")
    assert detail["text"] == text and detail["key"] == key
    if missing_side:
        expected = ["code", "key", "current", "baseline", "text"]
        if missing_side != "both":
            expected.append("side")
        assert detail.get("side") == (None if missing_side == "both" else missing_side)
    else:
        expected = ["code", "key", "baseline", "current", "text"]
        assert detail["baseline"] == "test" and detail["current"] == "different-model"
    assert list(detail) == expected
    assert result.baseline["comparability"] == target["comparability"] == (
        "unknown" if missing_side else "not_comparable")


@pytest.mark.usefixtures("local_tokenizer")
@pytest.mark.parametrize("missing_side", ["current", "baseline"])
def test_load_exclusion_missing_samples_uses_the_compared_group(missing_side):
    from tests.test_load_test_baseline import concurrent_report

    previous = concurrent_report()
    previous.checks[0].metrics = {"points": []}
    current = previous.model_copy(deep=True)
    run = current if missing_side == "current" else previous
    scenario = run.requests[0].scenario
    run.requests = [record for record in run.requests if record.scenario != scenario]
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    text = "load/load_primary_combinations_short_short_concurrent_c1.short_short: Request samples are absent from one run."
    assert target["reasons"] == [text]
    assert target["load_exclusions"][0]["reason"] == "Request samples are absent from one run."
    assert target["reason_details"] == [{"code": "load_samples_missing", "text": text, "side": missing_side}]
    assert result.baseline["comparability"] == target["comparability"] == "unknown"


def test_zero_baseline_user_delivery_is_unknown():
    from tests.test_multi_user_reporting import user_report

    current = user_report()
    previous = current.model_copy(deep=True)
    previous.checks[0].metrics["multi_user"]["windows"][0]["users"][0]["output_tokens_per_second"] = 0
    target = compare_baseline(current, previous).baseline["targets"][0]
    text = "Multi-user user-01 has zero baseline delivery."
    assert target["reasons"] == [text]
    assert target["reason_details"] == [{"code": "user_delivery_zero_baseline", "text": text, "side": "baseline"}]
    assert target["comparability"] == "unknown"


# Missing-evidence matrix: a "differs" code requires evidence recorded on both
# sides; missing or invalid evidence on one side is unknown and names that side.
# The expected prose is unchanged from the first comparability release.
def _fixture_digest(value):
    def mutate(run):
        if value is None:
            del run.manifest["fixture_pack"]["workload_fixture_sha256"]
        else:
            run.manifest["fixture_pack"]["workload_fixture_sha256"] = value
    return mutate


def _drop_manifest(key):
    def mutate(run):
        run.manifest.pop(key)
    return mutate


def _set_manifest(key, value):
    def mutate(run):
        run.manifest[key] = value
    return mutate


def _empty_effective_checks(run):
    run.manifest["config"]["config_version"] = 2
    run.manifest["effective_checks"] = {}


def _changed_effective_checks(run):
    _empty_effective_checks(run)
    run.manifest["effective_checks"] = {"serving": {"samples": 99}}


def _drop_effective_checks(run):
    run.manifest["config"]["config_version"] = 2
    run.manifest.pop("effective_checks", None)


_FIXTURE = "Fixture pack identity differs."
_FIXTURE_MISSING = "Fixture pack identity is missing or unknown."
_EFFECTIVE = "Recorded effective_checks differs or is missing."
_MATRIX = [
    # (id, setup both, mutate current, mutate baseline, text, code, side)
    ("fixture_match", None, None, None, None, None, None),
    ("fixture_differs", None, _fixture_digest("b" * 64), None, _FIXTURE, "fixture_pack_differs", None),
    ("fixture_missing_current", None, _fixture_digest(None), None, _FIXTURE, "fixture_pack_unknown", "current"),
    ("fixture_missing_baseline", None, None, _fixture_digest(None), _FIXTURE, "fixture_pack_unknown", "baseline"),
    ("fixture_invalid_current", None, _fixture_digest("not-a-digest"), None, _FIXTURE, "fixture_pack_unknown", "current"),
    ("fixture_invalid_baseline", None, None, _fixture_digest("B" * 64), _FIXTURE, "fixture_pack_unknown", "baseline"),
    ("fixture_invalid_both", None, _fixture_digest("x"), _fixture_digest("y"), _FIXTURE, "fixture_pack_unknown", None),
    ("fixture_field_differs_without_digest", None,
     lambda run: (_fixture_digest(None)(run), run.manifest["fixture_pack"].update(version="9.9")), None,
     _FIXTURE, "fixture_pack_differs", None),
    ("fixture_field_one_sided", None, lambda run: run.manifest["fixture_pack"].update(builtin_sha256="c" * 64), None,
     _FIXTURE, "fixture_pack_unknown", "baseline"),
    ("fixture_pack_missing_current", None, _drop_manifest("fixture_pack"), None,
     _FIXTURE_MISSING, "fixture_pack_unknown", "current"),
    ("fixture_pack_missing_baseline", None, None, _drop_manifest("fixture_pack"),
     _FIXTURE_MISSING, "fixture_pack_unknown", "baseline"),
    ("effective_checks_match", _empty_effective_checks, None, None, None, None, None),
    ("effective_checks_differs", _empty_effective_checks, _changed_effective_checks, None,
     "Recorded effective_checks differs.", "setting_differs", None),
    ("effective_checks_missing_current", _empty_effective_checks, _drop_effective_checks, None,
     _EFFECTIVE, "setting_unknown", "current"),
    ("effective_checks_missing_baseline", _empty_effective_checks, None, _drop_effective_checks,
     _EFFECTIVE, "setting_unknown", "baseline"),
    ("run_location_differs", None, _set_manifest("run_location", "remote"), None,
     "run_location differs.", "setting_differs", None),
    ("run_location_missing_current", None, _drop_manifest("run_location"), None,
     "Recorded run_location is missing; comparability is unknown.", "setting_missing", "current"),
    ("run_location_missing_baseline", None, None, _drop_manifest("run_location"),
     "Recorded run_location is missing; comparability is unknown.", "setting_missing", "baseline"),
    ("load_shape_missing_baseline", None, None, _drop_manifest("load_shape"),
     "Recorded load_shape is missing; comparability is unknown.", "setting_missing", "baseline"),
]


@pytest.mark.parametrize("setup,mutate_current,mutate_baseline,text,code,side",
                         [case[1:] for case in _MATRIX], ids=[case[0] for case in _MATRIX])
def test_settings_missing_evidence_matrix(setup, mutate_current, mutate_baseline, text, code, side):
    current = make_report()
    if setup:
        setup(current)
    previous = current.model_copy(deep=True)
    for mutate, run in ((mutate_current, current), (mutate_baseline, previous)):
        if mutate:
            mutate(run)
    result = compare_baseline(current, previous)
    target = result.baseline["targets"][0]
    if text is None:
        assert target["reasons"] == target["reason_details"] == []
        assert target["comparability"] == "comparable"
        return
    assert target["reasons"] == [text]
    detail, = target["reason_details"]
    assert (detail["code"], detail.get("side")) == (code, side)
    assert result.baseline["comparability"] == target["comparability"] == states.BASELINE_REASON_CODES[code]


def _recovery_report():
    from giraffe.models import RunReport
    from giraffe.multi_user_metrics import summarize
    from tests.test_multi_user_reporting import user_report
    from tests.test_multi_user_recovery import recovery_observation

    source, records = recovery_observation(lighter_rate=4, sustained_rate=8)
    result = user_report()
    target = result.manifest["config"]["targets"][0]["name"]
    result.manifest["config"]["multi_user"] = source["settings"]
    result.manifest["config"]["limits"]["min_samples"] = 4
    for request in records:
        request.target = target
        request.workload["population"] = 3
    summary = summarize(source, records)
    result.requests = records
    result.checks[0].status = result.overall = summary["status"]
    result.checks[0].metrics["multi_user"] = summary
    result.observations = {"targets": {target: {"multi_user": {**source, "summary": summary}}}}
    return RunReport.model_validate_json(result.model_dump_json())


def _recovery_user(run):
    return run.checks[0].metrics["multi_user"]["windows"][-1]["recovery"]["users"][0]


def _drop_control_ids(run):
    del _recovery_user(run)["control_request_ids"]


def _lighter_workload(update):
    def mutate(run):
        ids = set(_recovery_user(run)["lighter_request_ids"])
        for record in run.requests:
            if record.id in ids:
                update(record.workload)
    return mutate


_RECOVERY = "Multi-user user-01 at 3 users: Matched work differs or lacks evidence across recovery runs."


@pytest.mark.parametrize("mutate_current,mutate_baseline,code,side", [
    (None, None, None, None),
    (_lighter_workload(lambda work: work.update(matched_work_sha256="f" * 64)), None, "user_delivery_differs", None),
    (_drop_control_ids, None, "user_delivery_incomplete", "current"),
    (None, _drop_control_ids, "user_delivery_incomplete", "baseline"),
    (_lighter_workload(lambda work: work.pop("matched_work_sha256")), None, "user_delivery_incomplete", "current"),
    (None, _lighter_workload(lambda work: work.pop("matched_work_sha256")), "user_delivery_incomplete", "baseline"),
], ids=["match", "hash_differs", "control_ids_missing_current", "control_ids_missing_baseline",
        "hash_missing_current", "hash_missing_baseline"])
def test_recovery_missing_phase_evidence_is_unknown(mutate_current, mutate_baseline, code, side):
    current, previous = _recovery_report(), _recovery_report()
    for mutate, run in ((mutate_current, current), (mutate_baseline, previous)):
        if mutate:
            mutate(run)
    target = compare_baseline(current, previous).baseline["targets"][0]
    if code is None:
        assert target["reasons"] == [] and target["comparability"] == "comparable"
        return
    assert target["reasons"] == [_RECOVERY]
    assert target["reason_details"] == [{"code": code, "text": _RECOVERY, **({"side": side} if side else {})}]
    assert target["comparability"] == states.BASELINE_REASON_CODES[code]


@pytest.mark.parametrize("field,value,mutated,code,side", [
    (None, None, None, None, None),
    ("request_hash", "different-live-history", "current", "user_delivery_differs", None),
    ("request_hash", None, "current", "user_delivery_incomplete", "current"),
    ("request_hash", None, "baseline", "user_delivery_incomplete", "baseline"),
    ("input_tokens", None, "current", "user_delivery_incomplete", "current"),
    ("input_tokens", None, "baseline", "user_delivery_incomplete", "baseline"),
    ("output_tokens", 200, "current", "user_delivery_differs", None),
    ("output_tokens", None, "current", "user_delivery_incomplete", "current"),
    ("output_tokens", None, "baseline", "user_delivery_incomplete", "baseline"),
], ids=["match", "hash_differs", "hash_missing_current", "hash_missing_baseline", "tokens_missing_current",
        "tokens_missing_baseline", "output_differs", "output_missing_current", "output_missing_baseline"])
def test_live_history_missing_evidence_is_unknown(field, value, mutated, code, side):
    from tests.test_multi_user_reporting import live_user_report

    current, previous = live_user_report(), live_user_report()
    if field:
        for request in (current if mutated == "current" else previous).requests:
            if request.workload["user_id"] == "user-05" and request.workload["turn_id"] == 1:
                setattr(request, field, value)
    target = compare_baseline(current, previous).baseline["targets"][0]
    if code is None:
        assert target["reasons"] == [] and target["comparability"] == "comparable"
        return
    text = "Multi-user user-05 at 5 users: Observed work or live generated histories differ or lack evidence."
    assert target["reasons"] == [text]
    assert target["reason_details"] == [{"code": code, "text": text, **({"side": side} if side else {})}]
    assert target["comparability"] == states.BASELINE_REASON_CODES[code]


# Confirmed difference on one item beats missing evidence on another, whichever item comes first.
def _phase_workload(phase, update):
    def mutate(run):
        ids = set(_recovery_user(run)[f"{phase}_request_ids"])
        for record in run.requests:
            if record.id in ids:
                update(record.workload)
    return mutate


def _drop_phase_ids(phase):
    def mutate(run):
        del _recovery_user(run)[f"{phase}_request_ids"]
    return mutate


def _changed_hash(work):
    work.update(matched_work_sha256="f" * 64)


@pytest.mark.parametrize("current_mutations,baseline_mutations,code,side", [
    ((), (), None, None),
    ((_phase_workload("lighter", _changed_hash),), (), "user_delivery_differs", None),
    ((_drop_phase_ids("control"),), (), "user_delivery_incomplete", "current"),
    ((), (_drop_phase_ids("lighter"),), "user_delivery_incomplete", "baseline"),
    ((_drop_phase_ids("control"), _phase_workload("lighter", _changed_hash)), (), "user_delivery_differs", None),
    ((_phase_workload("control", _changed_hash), _drop_phase_ids("lighter")), (), "user_delivery_differs", None),
    ((_phase_workload("lighter", _changed_hash),), (_drop_phase_ids("control"),), "user_delivery_differs", None),
], ids=["match", "changed_only", "missing_current", "missing_baseline", "missing_first_changed_later",
        "changed_first_missing_later", "missing_baseline_changed_current"])
def test_recovery_confirmed_difference_beats_missing_phase(current_mutations, baseline_mutations, code, side):
    current, previous = _recovery_report(), _recovery_report()
    for mutations, run in ((current_mutations, current), (baseline_mutations, previous)):
        for mutate in mutations:
            mutate(run)
    target = compare_baseline(current, previous).baseline["targets"][0]
    if code is None:
        assert target["reasons"] == [] and target["comparability"] == "comparable"
        return
    assert target["reasons"] == [_RECOVERY]
    assert target["reason_details"] == [{"code": code, "text": _RECOVERY, **({"side": side} if side else {})}]
    assert target["comparability"] == states.BASELINE_REASON_CODES[code]


@pytest.mark.parametrize("changes,code,side", [
    ((), None, None),
    ((("current", 0, "different-live-history"),), "user_delivery_differs", None),
    ((("current", 1, None),), "user_delivery_incomplete", "current"),
    ((("baseline", 0, None),), "user_delivery_incomplete", "baseline"),
    ((("current", 0, "different-live-history"), ("current", 1, None)), "user_delivery_differs", None),
    ((("current", 0, None), ("current", 1, "different-live-history")), "user_delivery_differs", None),
    ((("baseline", 0, None), ("current", 1, "different-live-history")), "user_delivery_differs", None),
], ids=["match", "changed_only", "missing_current", "missing_baseline", "changed_first_missing_later",
        "missing_first_changed_later", "missing_baseline_changed_current"])
def test_live_history_confirmed_difference_beats_missing_turn(changes, code, side):
    from tests.test_multi_user_reporting import live_user_report

    current, previous = live_user_report(), live_user_report()
    for run, turn, value in changes:
        for request in (current if run == "current" else previous).requests:
            if request.workload["user_id"] == "user-05" and request.workload["turn_id"] == turn:
                request.request_hash = value
    target = compare_baseline(current, previous).baseline["targets"][0]
    if code is None:
        assert target["reasons"] == [] and target["comparability"] == "comparable"
        return
    text = "Multi-user user-05 at 5 users: Observed work or live generated histories differ or lack evidence."
    assert target["reasons"] == [text]
    assert target["reason_details"] == [{"code": code, "text": text, **({"side": side} if side else {})}]
    assert target["comparability"] == states.BASELINE_REASON_CODES[code]


def test_live_history_unpositioned_turns_never_confirm_a_difference():
    from tests.test_multi_user_reporting import live_user_report

    current, previous = live_user_report(), live_user_report()
    for run in (current, previous):
        for request in run.requests:
            if request.workload["user_id"] == "user-05" and request.workload["turn_id"] == 0:
                request.workload["turn_id"] = None
                if run is current:
                    request.request_hash = "different-live-history"
    target = compare_baseline(current, previous).baseline["targets"][0]
    text = "Multi-user user-05 at 5 users: Observed work or live generated histories differ or lack evidence."
    assert target["reasons"] == [text]
    assert target["reason_details"] == [{"code": "user_delivery_incomplete", "text": text}]
    assert target["comparability"] == states.BASELINE_UNKNOWN


@pytest.mark.parametrize("changes,code,side", [
    ((), None, None),
    ((("current", -1, "halve"),), "user_fairness_differs", None),
    ((("current", 0, "drop"),), "user_fairness_unknown", "current"),
    ((("baseline", -1, "drop"),), "user_fairness_unknown", "baseline"),
    ((("current", 0, "drop"), ("current", -1, "halve")), "user_fairness_differs", None),
    ((("current", 0, "halve"), ("current", -1, "drop")), "user_fairness_differs", None),
    ((("baseline", 0, "drop"), ("current", -1, "halve")), "user_fairness_differs", None),
    ((("current", 0, "drop"), ("current", 0, "tokens")), "user_fairness_differs", None),
], ids=["match", "changed_only", "missing_current", "missing_baseline", "missing_first_changed_later",
        "changed_first_missing_later", "missing_baseline_changed_current",
        "missing_and_changed_for_one_user"])
def test_fairness_confirmed_difference_beats_missing_exposure(changes, code, side):
    from giraffe.multi_user_metrics import summarize
    from tests.test_multi_user_reporting import user_report

    previous = user_report()
    settings = previous.manifest["config"]["multi_user"]
    settings["pass_criteria"]["max_throughput_ratio"] = 1.1
    for request in previous.requests:
        request.stream = True
        request.answer_chunks = request.answer_reads = 3
        request.last_output_ms = 90
    source = previous.observations["targets"]["local"]["multi_user"]
    source["settings"] = settings
    previous.checks[0].metrics["multi_user"] = summarize(source, previous.requests)
    current = previous.model_copy(deep=True)
    for run, index, change in changes:
        report = current if run == "current" else previous
        sample = report.checks[0].metrics["multi_user"]["windows"][0]["fairness"]["users"][index]
        if change == "tokens":
            _set_requests([record for record in report.requests
                           if record.workload["user_id"] == sample["user_id"]], {"input_tokens": 400})
            continue
        sample["active_exposure_ms"] = None if change == "drop" else sample["active_exposure_ms"] / 2
    target = compare_baseline(current, previous).baseline["targets"][0]
    if code is None:
        assert target["reasons"] == [] and target["comparability"] == "comparable"
        return
    text = "Multi-user fairness at 5 users: Observed fairness work or overlap differs or lacks evidence."
    assert target["reasons"] == [text]
    detail, = target["reason_details"]
    assert detail["code"] == code
    assert detail.get("side") == side
    assert target["comparability"] == states.BASELINE_REASON_CODES[code]


def test_counting_version_is_declared_by_the_code_that_counted():
    built = make_report()
    assert built.manifest["outcome_counting_version"] == states.OUTCOME_COUNTING_VERSION
    reloaded = RunReport.model_validate_json(built.model_dump_json())
    assert reloaded.manifest["outcome_counting_version"] == states.OUTCOME_COUNTING_VERSION
    data = json.loads(built.model_dump_json())
    del data["manifest"]["outcome_counting_version"]
    assert RunReport.model_validate(data).manifest["outcome_counting_version"] == 1


# Work evidence on individual requests: a recorded difference, or evidence only one run lacks (#244).
_STREAM = "Requested stream logprobs or usage options differ or lack matching evidence."
_NO_FLAGS = {"requested_stream_logprobs": None, "requested_stream_usage": None, "request_hash": None}


def _set_requests(records, change):
    for record in records:
        for field, value in change.items():
            setattr(record, field, value)


def _stream_load_report():
    from tests.test_load_test_baseline import arrival_report

    report = arrival_report(count=5)
    _set_requests(report.requests, {"stream": True, "requested_stream_logprobs": True,
                                    "requested_stream_usage": True, "request_hash": "same-payload"})
    return report


def _point_requests(report, rate=50):
    return [record for record in report.requests if record.load_point["rate"] == rate]


@pytest.mark.parametrize("current_changes,baseline_changes,comparability", [
    ({}, {}, None),
    ({}, {5: {**_NO_FLAGS, "request_hash": "same-payload"}}, None),
    ({5: {"requested_stream_logprobs": False}}, {}, "not_comparable"),
    ({5: {"requested_stream_usage": False}}, {}, "not_comparable"),
    ({5: _NO_FLAGS}, {}, "unknown"),
    ({}, {5: _NO_FLAGS}, "unknown"),
    ({5: _NO_FLAGS}, {1: _NO_FLAGS}, "unknown"),
    ({5: {"requested_stream_usage": False}}, {1: _NO_FLAGS}, "not_comparable"),
    ({2: {"requested_stream_usage": False}}, {1: _NO_FLAGS}, "not_comparable"),
    ({1: {"requested_stream_usage": False}}, {1: _NO_FLAGS}, "unknown"),
], ids=["match", "same_payload_hash", "logprobs_differ", "usage_differs", "missing_current", "missing_baseline",
        "missing_both", "all_changed_one_missing", "more_changed_than_missing", "missing_could_match"])
def test_load_point_separates_missing_stream_options_from_changed_ones(
        current_changes, baseline_changes, comparability):
    current, previous = _stream_load_report(), _stream_load_report()
    for run, changes in ((current, current_changes), (previous, baseline_changes)):
        for count, change in changes.items():
            _set_requests(_point_requests(run)[:count], change)
    if any("requested_stream_usage" in change and change["requested_stream_usage"] is False
           for change in current_changes.values()):
        _set_requests(current.requests, {"request_hash": "current-payload"})
    baseline = compare_baseline(current, previous).baseline
    target = baseline["targets"][0]
    unchanged, point = target["load_test"]["points"]
    assert unchanged["acceptance_change"] == "unchanged_accepted" and "comparability" not in unchanged
    assert baseline["comparability"] == target["comparability"] == (comparability or "comparable")
    assert target["reasons"] == []
    if comparability is None:
        assert point["acceptance_change"] == "unchanged_accepted" and "comparability" not in point
    else:
        assert (point["acceptance_change"], point["reason"], point["comparability"]) == (
            "work_changed", _STREAM, comparability)


def test_load_point_stream_options_differ_when_no_assignment_of_a_missing_request_matches():
    current, previous = _stream_load_report(), _stream_load_report()
    for run in (current, previous):
        for index, record in enumerate(_point_requests(run)):
            _set_requests([record], {"requested_stream_usage": index < 2, "request_hash": f"payload-{index < 2}"})
    extra = _point_requests(current)[0].model_copy(update={"id": "extra", **_NO_FLAGS})
    current.requests.append(extra)
    point = current.checks[0].metrics["points"][1]
    point.update(dispatched=6, scheduled=6, request_ids=[*point["request_ids"], "extra"])
    # Two of five requests ask for usage in the baseline; no choice for the sixth makes that share.
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert target["load_test"]["points"][1]["reason"] == _STREAM
    assert target["comparability"] == "not_comparable"


def test_load_point_with_changed_work_outweighs_a_point_missing_evidence():
    current, previous = _stream_load_report(), _stream_load_report()
    _set_requests(_point_requests(previous), _NO_FLAGS)
    _set_requests(_point_requests(current, rate=10), {"input_chars": 999})
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert [point["comparability"] for point in target["load_test"]["points"]] == ["not_comparable", "unknown"]
    assert target["comparability"] == "not_comparable"


def test_load_point_with_missing_request_records_is_unknown():
    current, previous = _stream_load_report(), _stream_load_report()
    current.requests.remove(_point_requests(current)[0])
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert target["load_test"]["points"][1]["comparability"] == target["comparability"] == "unknown"


def _user_requests(report, user="user-05"):
    return [record for record in report.requests if record.workload["user_id"] == user]


def _resummarize(report):
    from giraffe.multi_user_metrics import summarize

    summary = summarize(report.observations["targets"]["local"]["multi_user"], report.requests)
    report.checks[0].metrics["multi_user"] = summary
    report.checks[0].status = report.overall = summary["status"]
    return report


def _summarized_user_report(criteria, *, prepare=lambda report: None):
    from tests.test_multi_user_reporting import user_report

    report = user_report()
    settings = report.manifest["config"]["multi_user"]
    settings["pass_criteria"].update(criteria)
    source = report.observations["targets"]["local"]["multi_user"]
    source["settings"] = settings
    prepare(report)
    return _resummarize(report)


def _streamed_user_report(ratio=None):
    def prepare(report):
        for record in report.requests:
            _set_requests([record], {
                "stream": True, "requested_stream_logprobs": True, "requested_stream_usage": True,
                "request_hash": record.id, "answer_chunks": 3, "answer_reads": 3, "last_output_ms": 90})
    return _summarized_user_report({"max_throughput_ratio": ratio}, prepare=prepare)


def _codes(target):
    return [(detail["code"], detail.get("side")) for detail in target["reason_details"]]


@pytest.mark.parametrize("ratio", [None, 1.1], ids=["delivery", "fairness"])
@pytest.mark.parametrize("current_change,baseline_change,known,side", [
    ({}, {}, None, None),
    ({}, {**_NO_FLAGS, "request_hash": "keep"}, None, None),
    ({}, {"requested_stream_usage": False}, True, None),
    ({"requested_stream_logprobs": False}, {}, True, None),
    (_NO_FLAGS, {}, False, "current"),
    ({}, _NO_FLAGS, False, "baseline"),
    ({"input_tokens": 400}, _NO_FLAGS, True, None),
    ({"input_tokens": None}, _NO_FLAGS, False, None),
], ids=["match", "same_payload_hash", "usage_differs", "logprobs_differ", "missing_current", "missing_baseline",
        "tokens_differ_flags_missing", "each_run_lacks_something"])
def test_user_delivery_and_fairness_separate_missing_request_evidence(
        ratio, current_change, baseline_change, known, side):
    current, previous = _streamed_user_report(ratio), _streamed_user_report(ratio)
    for run, change in ((current, current_change), (previous, baseline_change)):
        change = {key: value for key, value in change.items() if value != "keep"}
        _set_requests(_user_requests(run), change)
    target = compare_baseline(current, previous).baseline["targets"][0]
    if known is None:
        assert target["reasons"] == [] and target["comparability"] == "comparable"
        return
    # Token counts change fairness work, while in-window delivery only requires the same requests.
    expected = [("user_delivery_differs" if known else "user_delivery_incomplete", side)]
    if ratio is not None:
        expected.append(("user_fairness_differs" if known else "user_fairness_unknown", side))
    if "input_tokens" in current_change:
        expected[0] = ("user_delivery_incomplete", "baseline")
    assert _codes(target) == expected
    assert target["comparability"] == states.worst_baseline_comparability(
        [states.BASELINE_REASON_CODES[code] for code, _ in expected])


def _late_user_report(late):
    def prepare(report):
        for record in _user_requests(report) if late else []:
            record.completed_ms = 10100
            record.elapsed_ms = record.completed_ms - record.dispatch_ms
    return _summarized_user_report({"min_output_tokens_per_second": 1}, prepare=prepare)


@pytest.mark.parametrize("current_change,baseline_change,known,side", [
    ({}, {}, None, None),
    ({"input_tokens": 200}, {}, True, None),
    ({"output_tokens": 200}, {}, True, None),
    ({"input_tokens": None}, {}, False, "current"),
    ({}, {"input_tokens": None}, False, "baseline"),
    ({"output_tokens": None}, {}, False, "current"),
    ({}, {"output_tokens": None}, False, "baseline"),
    ({"output_tokens": None}, {"output_tokens": None}, False, None),
    ({"output_tokens": None, "input_tokens": 200}, {}, True, None),
    ({"output_tokens": None}, {"input_tokens": 200}, True, None),
], ids=["match", "input_differs", "output_differs", "input_missing_current", "input_missing_baseline",
        "output_missing_current", "output_missing_baseline", "output_missing_both",
        "output_missing_input_differs", "missing_and_differs_on_opposite_runs"])
def test_drained_work_separates_missing_tokens_from_changed_tokens(current_change, baseline_change, known, side):
    current, previous = _late_user_report(True), _late_user_report(False)
    _set_requests(_user_requests(current), current_change)
    _set_requests(_user_requests(previous), baseline_change)
    baseline = compare_baseline(current, previous).baseline
    target = baseline["targets"][0]
    if known is None:
        assert target["reasons"] == [] and baseline["status"] == "fail"
        assert baseline["comparability"] == "comparable"
        return
    code = "user_delivery_differs" if known else "user_delivery_incomplete"
    prefix = "Multi-user user-05 at 5 users: "
    assert target["reasons"] == [
        prefix + "Observed work including drained requests differs or lacks token evidence.",
        prefix + "Work behind the selected acceptance criteria differs or lacks evidence."]
    assert _codes(target) == [(code, side)] * 2
    assert baseline["comparability"] == states.BASELINE_REASON_CODES[code]


@pytest.mark.parametrize("missing,known", [(1, True), (3, True), (4, False)])
def test_one_missing_token_count_does_not_hide_a_changed_median(missing, known):
    current, previous = _late_user_report(True), _late_user_report(False)
    _set_requests(_user_requests(current), {"output_tokens": 20})
    _set_requests(_user_requests(current)[:missing], {"output_tokens": None})
    target = compare_baseline(current, previous).baseline["targets"][0]
    # The baseline median is 100. With four of eight counts missing, the current one could be too.
    assert _codes(target) == [("user_delivery_differs", None) if known else
                              ("user_delivery_incomplete", "current")] * 2


def _scheduled_user_report(*, slow=False, prepare=lambda report: None):
    def scheduled(report):
        source = report.observations["targets"]["local"]["multi_user"]
        window = source["windows"][0]
        source["settings"]["scenarios"] = ["arrivals"]
        window.update(scenario="arrivals", role="arrivals", offer_accounting={
            "planned": len(report.requests), "offered": len(report.requests), "dispatched": len(report.requests)})
        for record in report.requests:
            record.workload.update(scenario="arrivals", role="arrivals", population=window["population"])
        for record in _user_requests(report) if slow else []:
            record.elapsed_ms = 500
            record.completed_ms = record.dispatch_ms + record.elapsed_ms
        prepare(report)
    return _summarized_user_report({"max_completion_ms": 200}, prepare=scheduled)


@pytest.mark.parametrize("cap,known", [(200, True), (100, False)])
def test_missing_usage_does_not_hide_a_changed_output_cap_behind_a_missed_deadline(cap, known):
    current, previous = _scheduled_user_report(), _scheduled_user_report()
    for run in (current, previous):
        _set_requests(_user_requests(run), {"requested_max_tokens": 100})
        _user_requests(run)[0].output_tokens = None
    late = _user_requests(current)[-1]
    late.elapsed_ms, late.completed_ms = 10100 - late.dispatch_ms, 10100
    late.requested_max_tokens = cap
    _resummarize(current)
    target = compare_baseline(current, previous).baseline["targets"][0]
    row, = [row for row in target["comparisons"] if row["metric"] == "user_acceptance"]
    assert row["status"] == "inconclusive"
    assert [detail["code"] for detail in target["reason_details"] if detail["text"] == row["reason"]] == [
        "user_delivery_differs" if known else "user_delivery_incomplete"]
    assert target["comparability"] == ("not_comparable" if known else "unknown")


def test_incomplete_drained_work_does_not_confirm_a_changed_mix():
    def mixed(report):
        for index, record in enumerate(_user_requests(report)):
            record.fixture_id = f"question-{index % 2}"

    def mostly_late(report):
        mixed(report)
        for record in _user_requests(report)[3:]:
            record.completed_ms = 10100
            record.elapsed_ms = record.completed_ms - record.dispatch_ms

    current, previous = _scheduled_user_report(prepare=mostly_late), _scheduled_user_report(prepare=mixed)
    current.requests.remove(_user_requests(current)[-1])
    target = compare_baseline(current, previous).baseline["targets"][0]
    text = "Multi-user user-05 at 5 users: Complete admitted work including drained requests is missing."
    assert [(detail["code"], detail.get("side")) for detail in target["reason_details"] if detail["text"] == text] == [
        ("user_delivery_incomplete", "current")]


@pytest.mark.parametrize("current_change,baseline_change,known,side", [
    ({}, {}, None, None),
    ({"output_tokens": 200}, {}, True, None),
    ({"input_tokens": None, "output_tokens": None}, {}, False, "current"),
    ({}, {"input_tokens": None, "output_tokens": None}, False, "baseline"),
    ({"input_tokens": None, "output_tokens": None}, {"input_tokens": None, "output_tokens": None}, False, None),
    ({"input_tokens": 400, "output_tokens": None}, {}, True, None),
], ids=["match", "output_differs", "missing_current", "missing_baseline", "endpoint_reports_no_usage",
        "input_differs_output_missing"])
def test_slowdown_without_token_counts_is_not_reported_as_changed_work(current_change, baseline_change, known, side):
    """An endpoint that reports no usage does the same work in both runs; only the counts are missing."""
    current, previous = _scheduled_user_report(slow=True), _scheduled_user_report()
    _set_requests(_user_requests(current), current_change)
    _set_requests(_user_requests(previous), baseline_change)
    baseline = compare_baseline(current, previous).baseline
    target = baseline["targets"][0]
    assert baseline["acceptance"] == {"baseline": "pass", "current": "fail"}
    text = "Multi-user user-05 at 5 users: Observed work behind timing acceptance differs or lacks evidence."
    if known is None:
        assert text not in target["reasons"] and baseline["status"] == "fail"
        return
    code = "user_delivery_differs" if known else "user_delivery_incomplete"
    assert [(detail["code"], detail.get("side")) for detail in target["reason_details"] if detail["text"] == text] == [
        (code, side)]
    assert baseline["comparability"] == states.BASELINE_REASON_CODES[code]


def test_live_turn_recorded_twice_cannot_confirm_a_difference():
    from tests.test_multi_user_reporting import live_user_report

    current, previous = live_user_report(), live_user_report()
    turns = _user_requests(current)
    turns[2].workload.update(conversation_sequence=1, turn_id=0)  # Repeats turns[0] with another history.
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert _codes(target) == [("user_delivery_incomplete", "current")]


@pytest.mark.parametrize("change,known", [
    ({"input_tokens": 400}, True), ({}, False)], ids=["extra_inputs_differ", "output_missing_only"])
def test_extra_live_repetition_without_output_does_not_hide_changed_inputs(change, known):
    from tests.test_multi_user_reporting import live_user_report

    current, previous = live_user_report(), live_user_report()
    for record in _user_requests(current)[4:]:
        current.requests.remove(record)
    extra = _user_requests(previous)[4:]
    _set_requests(extra, change)
    extra[-1].output_tokens = None
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert _codes(target) == [("user_delivery_differs", None) if known else ("user_delivery_incomplete", "baseline")]


@pytest.mark.parametrize("missing,extra,known", [
    ({}, {"request_hash": "unseen"}, True), ({}, {}, False),
    ({"input_tokens": None}, {"request_hash": "unseen"}, True), ({"input_tokens": None}, {}, False)], ids=[
    "unseen_history", "could_repeat", "unseen_history_missing_witness", "could_repeat_missing_witness"])
def test_missing_live_output_only_covers_turns_it_could_match(missing, extra, known):
    from tests.test_multi_user_reporting import live_user_report

    current, previous = live_user_report(), live_user_report()
    for run in (current, previous):
        for record in _user_requests(run):
            turn = record.workload["turn_id"]
            record.workload["task_type"] = "chat"
            _set_requests([record], {"request_hash": f"turn-{turn}", "input_tokens": 100 + turn})
    for record in _user_requests(current)[2:]:
        current.requests.remove(record)
    _set_requests(_user_requests(current)[:1], missing)
    # Only the last repetition's final output is missing. It says nothing about the other first turns.
    repetitions = _user_requests(previous)[2:]
    repetitions[-1].output_tokens = None
    _set_requests([record for record in repetitions if record.workload["turn_id"] == 0], extra)
    target = compare_baseline(current, previous).baseline["targets"][0]
    side = None if missing else "baseline"
    assert _codes(target) == [("user_delivery_differs", None) if known else ("user_delivery_incomplete", side)]
    assert target["comparability"] == ("not_comparable" if known else "unknown")


@pytest.mark.parametrize("current_is_longer", [False, True])
@pytest.mark.parametrize("output,matches", [
    (81, {False: True, True: False}), (119, {False: True, True: True}), (121, {False: False, True: True})])
def test_extra_live_turns_keep_the_baseline_as_the_tolerance_denominator(output, matches, current_is_longer):
    from giraffe.reporting import _live_input_work_changed
    from tests.test_multi_user_reporting import live_user_report

    turns = [record for record in _user_requests(live_user_report()) if record.workload["turn_id"] == 0][:2]
    for record in turns:
        record.workload["task_type"] = "chat"
        _set_requests([record], {"request_hash": "turn-0", "output_tokens": 100, "completion_tokens": None})
    single = turns[0].model_copy(deep=True)
    # The lone turn is within or outside 20% of the first repetition; the extra repetition equals it exactly.
    _set_requests([single, turns[1]], {"output_tokens": output})
    runs = (turns, [single]) if current_is_longer else ([single], turns)
    assert (_live_input_work_changed(*runs, 20, compare_output=True) is None) is matches[current_is_longer]


def test_matching_extra_live_turns_does_not_scan_every_recorded_turn():
    from giraffe.reporting import _live_input_work_changed
    from tests.test_multi_user_reporting import live_user_report

    class Text(str):
        compared = 0

        def __eq__(self, other):
            Text.compared += 1
            return str.__eq__(self, other)

        __hash__ = str.__hash__

    template = _user_requests(live_user_report())[0]
    runs = []
    for count in (100, 200):
        run = []
        for index in range(count):
            record = template.model_copy(deep=True, update={"id": f"{count}-{index}"})
            record.workload.update(task_type="chat", conversation_sequence=index + 1)
            record.request_hash = Text(f"history-{index % 100}")
            run.append(record)
        runs.append(run)
    assert _live_input_work_changed(*runs, 20, compare_output=True) is None
    # 100 extra turns against 100 recorded ones: a scan needs 10,000 comparisons.
    assert Text.compared < 2_000


def test_missing_live_hash_does_not_hide_different_recorded_turns():
    from tests.test_multi_user_reporting import live_user_report

    current, previous = live_user_report(), live_user_report()
    turns = _user_requests(current)
    turns[0].request_hash = None
    turns[-1].workload["conversation_sequence"] = 9
    target = compare_baseline(current, previous).baseline["targets"][0]
    assert _codes(target) == [("user_delivery_differs", None)]


def test_matched_recovery_difference_outweighs_another_request_without_identity():
    current, previous = _recovery_report(), _recovery_report()
    ids = _recovery_user(current)["lighter_request_ids"]
    lighter = [record for record in current.requests if record.id in ids]
    del lighter[0].workload["matched_work_sha256"]
    missing = compare_baseline(current, previous).baseline["targets"][0]
    assert _codes(missing) == [("user_delivery_incomplete", "current")]
    lighter[-1].input_tokens *= 3
    changed = compare_baseline(current, previous).baseline["targets"][0]
    assert ("user_delivery_differs", None) in _codes(changed)


@pytest.mark.parametrize("changed,expected", [(0, (False, "current")), (1, (True, None))])
def test_recovery_request_without_identity_accounts_for_only_one_unmatched_request(changed, expected):
    from giraffe.reporting import _matched_recovery_work_changed

    report = _recovery_report()
    ids = _recovery_user(report)["lighter_request_ids"]
    previous = [record for record in report.requests if record.id in ids]
    current = [record.model_copy(deep=True) for record in previous]
    del current[0].workload["matched_work_sha256"]
    for record in current[1:1 + changed]:
        record.workload["matched_work_sha256"] = "f" * 64
    assert _matched_recovery_work_changed(current, previous, 10) == expected


def test_recovery_timing_without_a_clock_does_not_confirm_changed_work():
    from giraffe.reporting import _recovery_timing_work_changed

    user = _recovery_user(_recovery_report())
    records = {record.id: record for record in _recovery_report().requests}
    previous = [records[rid] for rid in user["lighter_request_ids"]]
    current = [record.model_copy(deep=True) for record in previous]
    assert _recovery_timing_work_changed(current, previous, 10, first_answer=True) is None
    current[0].first_output_ms = None
    assert _recovery_timing_work_changed(current, previous, 10, first_answer=True) == (False, "current")
    current[1].input_tokens *= 5
    assert _recovery_timing_work_changed(current, previous, 10, first_answer=True) == (True, None)


def _issue_load():
    current, previous = _stream_load_report(), _stream_load_report()
    _set_requests(_point_requests(previous), _NO_FLAGS)
    return current, previous, []


def _issue_drain():
    current, previous = _late_user_report(True), _late_user_report(False)
    _set_requests(_user_requests(current), {"output_tokens": None})
    return current, previous, [("user_delivery_incomplete", "current")] * 2


def _issue_flags(ratio=None):
    current, previous = _streamed_user_report(ratio), _streamed_user_report(ratio)
    _set_requests(_user_requests(previous), _NO_FLAGS)
    return current, previous, [("user_delivery_incomplete", "baseline")]


def _issue_fairness():
    current, previous, codes = _issue_flags(1.1)
    return current, previous, [*codes, ("user_fairness_unknown", "baseline")]


@pytest.mark.realtime(reason="drives the loopback web app")
@pytest.mark.parametrize("case", [_issue_load, _issue_drain, _issue_flags, _issue_fairness])
async def test_saved_run_comparison_downloads_missing_evidence_as_unknown(tmp_path, local_tokenizer, case):
    from giraffe.reporting import write_report
    from tests.test_web import browser

    current, previous, codes = case()
    for name, report in (("before", previous), ("after", current)):
        report.run_id = name
        write_report(report, tmp_path / name)
    async with browser(tmp_path) as client:
        saved = (await client.post("/api/baselines", json={"run_id": "before", "name": "Before"})).json()
        response = await client.post("/api/runs/after/compare", json={"baseline_id": saved["id"]})
        assert response.status_code == 200, response.text
        baseline = (await client.get("/api/runs/after/report.json")).json()["baseline"]
    target, = baseline["targets"]
    assert baseline["comparability"] == target["comparability"] == "unknown"
    assert _codes(target) == codes
    if case is _issue_load:
        assert target["load_test"]["points"][1]["comparability"] == "unknown"
