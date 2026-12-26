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
], ids=["match", "hash_differs", "hash_missing_current", "hash_missing_baseline", "tokens_missing_current"])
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
], ids=["match", "changed_only", "missing_current", "missing_baseline", "missing_first_changed_later",
        "changed_first_missing_later", "missing_baseline_changed_current"])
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
        users = (current if run == "current" else previous).checks[0].metrics["multi_user"]["windows"][0]["fairness"]["users"]
        sample = users[index]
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
