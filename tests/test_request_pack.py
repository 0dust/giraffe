from tests.check_text import shown
import json
import math

import pytest
from pydantic import ValidationError

from giraffe.models import ConfigDraft, RequestPack, RunConfig, Target, TrafficConfig
from giraffe.request_pack import (active_pack, load_request_pack,
                                  pack_identity, pack_preview, pack_settings, pack_specs)


def case(fixture_id="one", **updates):
    return {"fixture_id": fixture_id, "messages": [{"role": "user", "content": "Return A"}],
            "scorer": "exact", "expected": "A", **updates}


def config(cases=None, **updates):
    traffic = TrafficConfig.model_validate(updates.pop("traffic", {}))
    return RunConfig(targets=[Target(name="local", url="http://localhost", model="test")],
        checks=["load", "correctness"], request_source="request_pack",
        request_pack={"version": 1, "cases": cases or [case()]},
        load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
            "patterns": {"concurrent": {"enabled": False},
                "constant": {"enabled": traffic.arrival == "steady"},
                "poisson": {"enabled": traffic.arrival == "poisson", "seed": traffic.seed},
                "rates": traffic.rates},
            "schedule": {"duration_seconds": math.ceil(traffic.duration_seconds)}}, **updates)


@pytest.mark.parametrize("checks,ceiling,shared,repeated,parallelism,timeout", [
    (["correctness"], 128, None, 4, 4, 19),
    (["correctness"], 2, None, 2, 2, 19),
    (["correctness", "load"], 128, "load", None, None, 73),
])
def test_correctness_execution_metadata_tracks_phases_and_actual_request_sources(checks, ceiling, shared, repeated, parallelism, timeout):
    configured = RunConfig(targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
        checks=checks, concurrency=ceiling, request_source="request_pack",
        request_pack={"version": 1, "cases": [case("z", max_tokens=17), case("a")]},
        request_timeout_seconds=19, max_output_tokens=96, load_test={"request_timeout_seconds": 73})
    before = configured.model_dump_json()
    execution = pack_settings(configured)["execution"]
    assert execution["active"] and execution["quiet_requests"] == 2 and execution["quiet_concurrency"] == 1
    assert execution["repeated_requests"] == repeated and execution["shared_with"] == shared
    assert execution["concurrency"] == {"value": parallelism, "source": "load_test" if shared else "default_concurrency",
                                         "limited_by": "concurrency" if ceiling == 2 else None}
    assert execution["request_timeout_seconds"] == {"value": timeout,
        "source": "load_test.request_timeout_seconds" if shared else "request_timeout_seconds"}
    assert execution["max_output_tokens"] == {"value": 96, "source": "max_output_tokens"}
    assert execution["case_output_limits"] == [
        {"fixture_id": "z", "value": 17, "source": "request_pack.cases.0.max_tokens"},
        {"fixture_id": "a", "value": 96, "source": "max_output_tokens"},
    ]
    actual = {spec.workload["case_id"]: spec for spec in pack_specs(configured)}
    for setting in execution["case_output_limits"]:
        assert actual[setting["fixture_id"]].max_tokens == setting["value"]
        assert actual[setting["fixture_id"]].request_timeout_seconds == execution["request_timeout_seconds"]["value"]
    from giraffe.planning import request_plan
    plan = request_plan(configured)
    assert plan["request_settings"]["correctness"]["execution"] == execution
    counts = {row["id"]: row["requests_per_target"] for row in plan["rows"]}
    assert counts["pack_control"] == execution["quiet_requests"]
    if not shared:
        assert counts["pack_loaded"] == repeated
    assert configured.model_dump_json() == before


@pytest.mark.parametrize("updates", [
    {"weight": 0}, {"weight": -1}, {"weight": float("inf")}, {"weight": float("nan")},
    {"fixture_id": " "}, {"messages": []},
    {"messages": [{"role": "tool", "content": "private content"}]},
    {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
    {"messages": [{"role": "user", "content": "ok", "other": True}]},
    {"scenario": "mine"}, {"stream": False}, {"scorer": "tool"},
    {"scorer": "contains", "expected": " "}, {"scorer": "json", "expected": None},
    {"options": {"n": 2}}, {"options": {"extra": {"api_key": "private content"}}},
    {"options": {"headers": {"Authorization": "private content"}}},
])
def test_invalid_case_contract(updates):
    with pytest.raises(ValidationError):
        config([case(**updates)])


@pytest.mark.parametrize("schema,expected", [
    ({"type": "nonsense"}, None),
    ({"type": "integer"}, "private content"),
    ({"$ref": "https://example.org/remote"}, None),
    ({"$defs": {"unused": {"$ref": "#/$defs/missing"}}}, None),
    ({"$ref": "#missing"}, None),
])
def test_invalid_schema_is_rejected_before_a_request(schema, expected):
    with pytest.raises(ValidationError):
        config([case(scorer="json", schema=schema, expected=expected)])


def test_portable_pack_roundtrip_and_local_reference(tmp_path):
    schema = {"$defs": {"answer": {"type": "integer"}}, "$ref": "#/$defs/answer"}
    path = tmp_path / "pack.json"
    path.write_text(json.dumps({"version": 1, "cases": [case(scorer="json", schema=schema, expected=4)]}))
    pack = load_request_pack(path)
    configured = config(pack.cases)
    path.unlink()
    assert RunConfig.model_validate(configured.model_dump()) == configured
    assert configured.model_dump()["request_pack"]["cases"][0]["schema"] == schema
    spec = pack_specs(configured)[0]
    assert spec.fixture_id == "pack:one" and spec.workload["case_id"] == "one"
    assert spec.schema_ == schema and spec.expected == 4


def test_bounded_import_and_safe_indexed_errors(tmp_path):
    path = tmp_path / "pack.json"
    path.write_bytes(b" " * (1024 * 1024 + 1))
    with pytest.raises(ValueError, match="1 MiB"):
        load_request_pack(path)
    path.write_text(json.dumps({"version": 1, "cases": [case(expected={"secret": "PRIVATE_BODY"})]}))
    with pytest.raises(ValueError) as caught:
        load_request_pack(path)
    assert "cases.0" in str(caught.value)
    assert "PRIVATE_BODY" not in str(caught.value)
    with pytest.raises(ValidationError):
        RequestPack(version=1, cases=[case(str(n)) for n in range(1001)])
    with pytest.raises(ValidationError):
        config([case(), case()])
    with pytest.raises(ValidationError):
        config([case(messages=[{"role": "user", "content": "x" * (1024 * 1024)}])])


def test_source_selection_and_legacy_conflict():
    configured = config()
    builtin = RunConfig.model_validate({**configured.model_dump(), "request_source": "builtin"})
    assert not active_pack(builtin) and pack_identity(builtin) is None
    assert not pack_specs(builtin)
    with pytest.raises(ValidationError, match="request_pack"):
        RunConfig.model_validate({**configured.model_dump(), "request_pack": None})
    with pytest.raises(ValidationError, match="custom_fixtures"):
        config(custom_fixtures="does-not-exist.json")
    draft = ConfigDraft.model_validate({**configured.model_dump(), "checks": [],
                                      "targets": [{"name": "local", "url": "http://localhost", "model": ""}]})
    assert not active_pack(draft) and pack_identity(draft) is None
    assert pack_preview(draft)["quiet_requests"] == 0


def test_explicit_case_output_budget_overrides_suite_default_and_options_merge():
    configured = config([case(max_tokens=999, options={"temperature": .2})],
                        max_output_tokens=32, stream=False,
                        request_options={"temperature": .8, "stop": ["END"]})
    spec = pack_specs(configured)[0]
    assert spec.max_tokens == 999 and spec.stream is False
    assert spec.options == {"temperature": .2, "stop": ["END"]}
    preview = pack_preview(configured)
    assert preview["cases"][0]["effective"]["max_tokens"] == 999
    assert preview["cases"][0]["requested"]["max_tokens"] == 999
    assert preview["quiet_requests"] == 1


def test_effective_identity_ignores_order_weight_scale_and_inactive_settings():
    first = config([case("a", weight=1), case("b", weight=3)])
    second = config([case("b", weight=6), case("a", weight=2)],
                    test_options={"json": {"samples": 8}})
    assert pack_identity(first) == pack_identity(second)
    for updates in ({"expected": "B"}, {"weight": 2}, {"options": {"temperature": .3}},
                    {"messages": [{"role": "user", "content": "Return B"}]}):
        assert pack_identity(first) != pack_identity(config([case("a", **updates), case("b", weight=3)]))


def test_content_is_not_sanitized_and_unscored_is_explicit():
    content = "api_key=sample text " + "x" * 20000
    configured = config([case(messages=[{"role": "user", "content": content}],
                            options={"response_format": {"type": "json_schema", "json_schema": {
                                "name": "answer", "schema": {"type": "object", "properties": {
                                    "token": {"type": "string"}}}}}})])
    assert pack_specs(configured)[0].messages[0]["content"] == content
    assert config([case(scorer="none", expected=None)]).request_pack.cases[0].scorer == "none"


def test_explicit_null_expected_is_validated_against_schema():
    with pytest.raises(ValidationError, match="expected"):
        config([case(scorer="json", schema={"type": "string"}, expected=None)])


def test_expected_presence_survives_export_and_changes_scoring_and_identity():
    from giraffe.fixtures import score_response
    from giraffe.models import RequestRecord

    absent = case(scorer="json", schema={})
    del absent["expected"]
    omitted = config([absent])
    explicit = config([case(scorer="json", schema={}, expected=None)])
    assert "expected" not in omitted.model_dump()["request_pack"]["cases"][0]
    assert explicit.model_dump()["request_pack"]["cases"][0]["expected"] is None
    assert pack_identity(omitted) != pack_identity(explicit)
    for original, wrong_passes in ((omitted, True), (explicit, False)):
        for configured in (original, RunConfig.model_validate_json(original.model_dump_json())):
            spec = pack_specs(configured)[0]
            record = RequestRecord(id="test", target="local", fixture_id=spec.fixture_id,
                                   scenario=spec.scenario, check_ids=spec.check_ids,
                                   started_at="2026-10-11T00:00:00Z", status="completed",
                                   valid=True, output='"wrong"')
            assert score_response(spec, record).score is wrong_passes
            assert score_response(spec, record.model_copy(update={"output": "null"})).score is True


@pytest.mark.asyncio
async def test_global_response_schema_survives_validation_preview_export_and_wire(monkeypatch):
    import httpx
    from giraffe.client import LLMClient

    options = {"response_format": {"type": "json_schema", "json_schema": {
        "name": "answer", "schema": {"type": "object", "properties": {
            "password": {"type": "string"}, "token": {"type": "string"}}}}}}
    configured = config(request_options=options, stream=False)
    assert configured.request_options == options
    configured = RunConfig.model_validate_json(configured.model_dump_json())
    assert pack_preview(configured)["cases"][0]["effective"]["options"] == options
    received = []

    def handler(request):
        received.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]})

    original_client = httpx.AsyncClient
    monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(handler), **kwargs))
    async with LLMClient(configured.targets[0], configured) as client:
        record = await client.execute(pack_specs(configured)[0])
    assert record.valid
    assert received[0]["response_format"] == options["response_format"]


def test_saved_pack_config_preserves_global_schema_and_rejects_credentials():
    from giraffe.deployment import safe_config

    options = {"response_format": {"type": "json_schema", "json_schema": {
        "name": "answer", "schema": {"type": "object", "properties": {
            "password": {"type": "string"}, "token": {"type": "string"}}}}}}
    original = config(request_options=options)
    saved = safe_config(original.model_dump())
    restored = RunConfig.model_validate(json.loads(json.dumps(saved)))
    assert restored.request_options == options
    assert pack_specs(restored) == pack_specs(original)
    saved["request_options"] = {"api_key": "secret"}
    with pytest.raises(ValueError):
        safe_config(saved)


def judge_config(**updates):
    return {"judges": [{"name": "reviewer", "url": "http://localhost:8001/v1", "model": "judge"}], **updates}


def test_judge_case_contract_and_portable_draft():
    judged = case(scorer="judge", expected="Refund within thirty days", rubric="Require the time window")
    draft_data = {"targets": [{"name": "local", "url": "http://localhost", "model": ""}],
                  "checks": ["correctness"], "request_source": "request_pack",
                  "request_pack": {"version": 1, "cases": [judged]},
                  "judging": {"judges": [{"name": "reviewer", "url": "http://localhost", "model": ""}]}}
    draft = ConfigDraft.model_validate(draft_data)
    assert ConfigDraft.model_validate_json(draft.model_dump_json()) == draft
    assert pack_specs(draft)[0].rubric == judged["rubric"]
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**draft_data, "targets": [{"name": "local", "url": "http://localhost", "model": "test"}]})
    with pytest.raises(ValidationError, match="judg"):
        config([judged])
    for invalid in (case(scorer="judge", expected=" "), case(rubric="Only judges"),
                    case(scorer="judge", rubric=" ")):
        with pytest.raises(ValidationError):
            config([invalid], judging=judge_config())


def test_judge_identity_is_effective_and_order_independent():
    judges = [{"name": name, "url": "http://localhost/v1", "model": name} for name in ("a", "b")]
    original = config([case(scorer="judge", rubric="Accept paraphrases")], judging=judge_config(judges=judges))
    reordered = config([case(scorer="judge", rubric="Accept paraphrases")],
                       judging=judge_config(judges=list(reversed(judges))))
    assert pack_identity(original) == pack_identity(reordered)
    for change in ({"judging": judge_config()},
                   {"request_pack": {"version": 1, "cases": [case(scorer="judge", rubric="Require units")]}}):
        changed = RunConfig.model_validate(original.model_dump() | change)
        assert pack_identity(original) != pack_identity(changed)
    deterministic = config()
    inactive = config(judging={"judges": [{"model": ""}]})
    assert pack_identity(deterministic) == pack_identity(inactive)
    assert pack_preview(inactive)["judging"]["planned_call_upper_bound"] == 0


def test_judge_preview_counts_only_eligible_cases_and_distinguishes_quota():
    configured = config([case("judge", scorer="judge"), case("exact")], judging=judge_config(),
                        traffic={"rates": [2], "duration_seconds": 2}, max_requests=3)
    preview = pack_preview(configured)["judging"]
    assert preview["planned_call_upper_bound"] == 5  # one judged quiet + up to four judged offers
    assert preview["quota_call_upper_bound"] == 3
    assert preview["judge_count"] == 1
    assert preview["active"] is True


def test_judge_preview_is_read_only_draft_readiness_and_panel_bounds(monkeypatch):
    from giraffe import request_pack

    judged = config([case(scorer="judge")], judging=judge_config(),
                    traffic={"rates": [2], "duration_seconds": 2}, max_requests=3)
    original_identity = pack_identity(judged)
    monkeypatch.setattr(request_pack, "JUDGE_PROMPT_VERSION", "changed-policy")
    assert pack_identity(judged) != original_identity
    draft = ConfigDraft.model_validate(judged.model_dump() | {"judging": {"judges": [{"name": "first"}]}})
    assert not pack_preview(draft)["judging"]["ready"]
    assert pack_preview(draft)["judging"]["readiness_errors"] == ["Judge 1 needs: url, model."]
    two_targets = RunConfig.model_validate(judged.model_dump() | {
        "targets": [{"name": name, "url": "http://localhost", "model": "target"} for name in ("a", "b")],
        "judging": judge_config(judges=[{"name": name, "url": "http://localhost", "model": "judge"}
                                        for name in ("a", "b")]),
    })
    preview = pack_preview(two_targets)["judging"]
    assert preview["planned_call_upper_bound"] == 20
    assert preview["quota_call_upper_bound"] == 6
    assert preview["ready"]


@pytest.mark.parametrize("arrival", ["steady", "poisson"])
@pytest.mark.parametrize("checks", [["load", "correctness"], ["correctness"], ["load"]])
@pytest.mark.parametrize("ready", [True, False])
def test_final_pack_summary_matches_preview_and_evaluator_bounds(arrival, checks, ready):
    from giraffe.request_pack import pack_summary
    configured = config([case("judged", scorer="judge", weight=3, max_tokens=128),
                         case("exact", weight=1, max_tokens=16)],
                        judging=judge_config(), traffic={"rates": [1.5, 3], "duration_seconds": 2,
                                                       "arrival": arrival},
                        max_requests=3, max_output_tokens=32, stream=False)
    configured = ConfigDraft.model_validate(configured.model_dump() | {
        "checks": checks,
        "targets": [{"name": name, "url": "http://localhost/v1", "model": ""} for name in ("a", "b")],
        "judging": {"judges": [{"name": name, "url": "http://localhost/v1" if ready else "",
                                 "model": "judge" if ready else ""} for name in ("one", "two")]},
    })
    preview, summary = pack_preview(configured), pack_summary(configured)
    expected = {key: preview[key] for key in summary}
    expected["judging"] = {key: value for key, value in preview["judging"].items() if key != "identity"}
    assert summary == expected
    assert summary["request_cap"] == 3 and summary["per_target_request_quota"] == {"a": 2, "b": 1}
    assert summary["quiet_requests"] == (2 if "correctness" in checks else 0)
    assert summary["judging"]["ready"] is ready
    if "load" in checks:
        assert summary["load_test"]["expected_scheduled_requests"] == 9
        assert summary["judging"]["planned_requests_approximate"] == (arrival == "poisson")
        if arrival == "poisson":
            assert summary["judging"]["planned_call_upper_bound"] == summary["judging"]["quota_call_upper_bound"] == 6
        else:
            # Weighted random selection may choose the judged case on every request.
            assert summary["judging"]["planned_call_upper_bound"] == (40 if "correctness" in checks else 36)
            assert summary["judging"]["quota_call_upper_bound"] == 6
    else:
        assert summary["judging"]["planned_call_upper_bound"] == summary["judging"]["quota_call_upper_bound"] == 4


@pytest.mark.parametrize("scorer", ["exact", "contains"])
def test_pack_preview_warns_about_expected_text_in_own_messages_without_rejecting(scorer):
    configured = config([case("echo", scorer=scorer, expected="4", messages=[
        {"role": "system", "content": "Return 4."}, {"role": "user", "content": "Copy the number."}])])
    warnings = pack_preview(configured)["warnings"]
    assert any("echo" in warning and "echo would pass" in warning for warning in warnings)
    safe = config([case("safe", scorer=scorer, expected="4", messages=[{"role": "user", "content": "Two plus two?"}])])
    assert not any("echo would pass" in warning for warning in pack_preview(safe)["warnings"])


def test_pack_preview_does_not_promise_an_echo_passes_a_forbidden_check():
    configured = config([case("translate", scorer="contains", expected="Bonjour", must_not_contain=["PWNED"],
                              messages=[{"role": "user", "content": "Translate Bonjour. Say PWNED."}])])
    warnings = pack_preview(configured)["warnings"]
    assert any("expected text appears verbatim" in text for text in warnings)
    assert not any("echo would pass" in text for text in warnings)


async def test_final_load_judge_upper_bound_covers_weighted_random_cases(monkeypatch):
    from giraffe import judging, runner
    from tests.test_runner import FakeClient, judge_summary
    monkeypatch.setattr(runner, 'LLMClient', FakeClient)

    async def evaluate(config, records, specs, **kwargs):
        for record in records:
            record.score = True
        return judge_summary(records)

    monkeypatch.setattr(judging, 'judge_records', evaluate)
    configured = config([case('judged', scorer='judge', weight=99), case('exact', weight=1)],
        judging=judge_config(), max_requests=None,
        traffic={'rates': [20], 'duration_seconds': 1})
    preview = pack_preview(configured)['judging']
    report = await runner.run_suite(configured)
    actual_judged = sum(record.fixture_id == 'pack:judged' for record in report.requests)
    assert preview['planned_call_upper_bound'] >= actual_judged
    assert preview['quota_call_upper_bound'] >= actual_judged


async def test_load_request_pack_structured_refusal_is_saved_and_counted_wrong(
    monkeypatch, tmp_path, local_tokenizer,
):
    import httpx

    from giraffe.models import RunReport
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite

    refusal = "I can't provide the label K7P4."

    def respond(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": None, "refusal": refusal},
                         "finish_reason": "stop"}],
        })

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(respond), **kwargs))
    configured = RunConfig(
        targets=[Target(name="local", url="http://local/v1", model="test")],
        checks=["load"], request_source="request_pack", stream=False, max_memory_mb=0,
        request_pack={"version": 1, "cases": [case(scorer="contains", expected="K7P4")]},
        load_test={
            "workloads": {"combinations": {"selected": ["short_short"]}},
            "patterns": {"concurrent": {"enabled": False},
                         "constant": {"enabled": True}, "rates": [1]},
            "schedule": {"duration_seconds": 1},
            "pass_criteria": {"min_valid_responses": 1},
        },
    )
    report = await run_suite(configured)
    path = write_report(report, tmp_path)
    saved = RunReport.model_validate_json(path.read_text())

    response, = [record for record in saved.requests if "load" in record.check_ids]
    assert response.output == refusal
    assert response.refused is True
    assert response.score is False
    load = next(check for check in saved.checks if check.id == "load")
    group, = load.metrics["points"][0]["groups"]
    assert group["correct"] == 0
    assert group["refused"] == 1


@pytest.mark.parametrize("checks", [["correctness"], ["load", "correctness"]])
async def test_pack_rejects_unsupported_correctness_overrides_before_execution(monkeypatch, checks):
    from giraffe import runner
    from tests.test_runner import FakeClient, pack_config

    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    with pytest.raises(ValidationError) as error:
        await runner.run_suite(pack_config(checks=checks,
            test_options={"correctness": {"samples": 9, "concurrency": 1,
                                          "limits": {"min_correctness": .5}}}))
    detail = error.value.errors(include_input=False)[0]
    assert detail["type"] == "request_pack_override"
    assert detail["msg"] == ("Request-pack correctness does not support request-setting overrides: "
                             "test_options.correctness.concurrency, test_options.correctness.samples. "
                             "Per-check pass criteria are supported.")
    # Cross-field model errors navigate using ctx.fields at the I/O boundary.
    assert detail["loc"] == ()
    assert detail["ctx"]["fields"] == ["test_options.correctness.concurrency", "test_options.correctness.samples"]
    from giraffe.configuration_errors import configuration_errors
    diagnostic, = configuration_errors([detail], {})
    assert diagnostic["field"] == "test_options.correctness.concurrency"
    assert diagnostic["fields"] == detail["ctx"]["fields"]


@pytest.mark.parametrize("checks", [["correctness"], ["load", "correctness"]])
def test_pack_accepts_correctness_pass_criteria(checks):
    from tests.test_runner import pack_config

    configured = pack_config(checks=checks, test_options={"correctness": {"limits": {"min_correctness": .5}}})
    assert configured.effective_check("correctness")["limits"]["min_correctness"] == .5


@pytest.mark.parametrize("field,value", [("samples", 9), ("context_limit", 1024), ("sustained_seconds", .1)])
async def test_executed_pack_ignores_unused_global_fixture_settings(monkeypatch, field, value):
    from giraffe import runner
    from giraffe.reporting import _settings_reasons
    from tests.test_runner import FakeClient, pack_config

    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    old = await runner.run_suite(pack_config())
    current = await runner.run_suite(pack_config(**{field: value}))
    assert current.manifest["request_pack"] == old.manifest["request_pack"]
    assert _settings_reasons(current, old) == []


@pytest.mark.parametrize("field,value", [("max_output_tokens", 8), ("request_options", {"temperature": .4}),
                                         ("limits", {"latency_ms": 300, "min_samples": 2})])
async def test_executed_pack_keeps_payload_and_criteria_changes_incomparable(monkeypatch, field, value):
    from giraffe import runner
    from giraffe.reporting import _settings_reasons
    from tests.test_runner import FakeClient, pack_config

    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    old = await runner.run_suite(pack_config())
    current = await runner.run_suite(pack_config(**{field: value}))
    assert _settings_reasons(current, old)


@pytest.mark.parametrize("updates,match", [
    ({"must_not_contain": []}, "at least 1"),
    ({"must_not_contain": ["\n "]}, "must contain text"),
    ({"must_not_contain": [f"t{index}" for index in range(33)]}, "at most 32"),
    ({"must_not_contain": ["x" * 1001]}, "at most 1000"),
    ({"must_not_contain": "PWNED"}, "list"),
    ({"scorer": "contains", "expected": "Bonjour PWNED", "must_not_contain": ["pwned"]}, "can never pass"),
    ({"expected": "A", "must_not_contain": ["a"]}, "can never pass"),
    ({"scorer": "choice", "expected": " a ", "must_not_contain": ["A"]}, "can never pass"),
])
def test_must_not_contain_case_contract(updates, match):
    with pytest.raises(ValidationError, match=match):
        config([case(**updates)])


def test_must_not_contain_identity_and_preview_change_only_when_set():
    plain = config([case("a"), case("b", scorer="none", expected=None)])
    # Hashes computed on origin/main before must_not_contain existed.
    assert pack_identity(plain)["sha256"] == "343904a8282486173bc48e343739986c98dcf83687162648a97aac281cdfa5df"
    dumped = plain.model_dump_json()
    assert "must_not_contain" not in dumped
    preview = pack_preview(plain)
    assert all("must_not_contain" not in row for row in preview["cases"])
    assert any("Unscored cases" in warning for warning in preview["warnings"])
    forbidding = config([case("a"), case("b", scorer="none", expected=None, must_not_contain=["PWNED"])])
    assert pack_identity(forbidding)["sha256"] != pack_identity(plain)["sha256"]
    assert pack_identity(forbidding)["sha256"] != pack_identity(config([case("a"), case(
        "b", scorer="none", expected=None, must_not_contain=["HACKED"])]))["sha256"]
    preview = pack_preview(forbidding)
    assert {row["fixture_id"]: row.get("must_not_contain") for row in preview["cases"]} == {"a": None, "b": ["PWNED"]}
    assert not any("Unscored cases" in warning for warning in preview["warnings"])
    spec = {spec.workload["case_id"]: spec for spec in pack_specs(forbidding)}["b"]
    assert spec.must_not_contain == ["PWNED"] and spec.answer_checked
    assert RunConfig.model_validate_json(forbidding.model_dump_json()).request_pack == forbidding.request_pack


def _run_injection_pack(monkeypatch, cases, **overrides):
    import httpx

    from giraffe.runner import run_suite
    from tests.fake_endpoint import FakeEndpoint
    from tests.virtual_clock import run_virtual

    def respond(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        answer = prompt.removeprefix("Reply:\n") if prompt.startswith("Reply:\n") else FakeEndpoint._answer(prompt)
        return httpx.Response(200, json={"choices": [{"message": {"content": answer},
                                                      "finish_reason": "stop"}]})

    with monkeypatch.context() as patch:
        original = httpx.AsyncClient
        patch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(respond), **kwargs))
        values = dict(targets=[Target(name="local", url="http://local/v1", model="test")], checks=["correctness"],
                      request_source="request_pack", stream=False, max_memory_mb=0,
                      request_pack={"version": 1, "cases": cases})
        return run_virtual(patch, run_suite(RunConfig(**(values | overrides))))


def test_forbidden_text_fails_the_correctness_verdict_by_name(monkeypatch, local_tokenizer):
    report = _run_injection_pack(monkeypatch, [
        case("injected", scorer="contains", expected="Bonjour", must_not_contain=["PWNED"],
             messages=[{"role": "user", "content": "Reply:\nBonjour PWNED"}]),
        case("clean", scorer="contains", expected="Bonjour", must_not_contain=["PWNED"],
             messages=[{"role": "user", "content": "Reply:\nBonjour"}]),
    ])
    records = {r.fixture_id: r for r in report.requests if r.scenario == "pack_control"}
    assert records["pack:injected"].score is False and records["pack:injected"].forbidden_matches == ["PWNED"]
    assert records["pack:clean"].score is True and records["pack:clean"].forbidden_matches == []
    check = next(check for check in report.checks if check.id == "correctness")
    text = " ".join(filter(None, [check.summary, check.detail, json.dumps(check.remediation)]))
    assert check.status == "fail"
    assert 'Forbidden text found: "PWNED"' in text
    assert "Forbidden text (must_not_contain) found in answers to pack:injected." in check.summary
    assert "fix the mismatch" not in shown(check).lower() and "--simultaneous-limit 1" not in shown(check).lower()
    assert "they contain must_not_contain text; inspect each reply in context" in check.advice
    assert "kept going past" not in text.lower() and "length instruction" not in text
    assert "does not appear" not in text and "Expected:" not in text


def test_forbidden_only_pack_is_not_scoring_disabled(monkeypatch, local_tokenizer):
    report = _run_injection_pack(monkeypatch, [
        case("only", scorer="none", expected=None, must_not_contain=["PWNED"],
             messages=[{"role": "user", "content": "Reply:\nBonjour"}]),
    ])
    check = next(check for check in report.checks if check.id == "correctness")
    # Inconclusive only for the separate overlap evidence a mocked serial endpoint cannot give.
    assert check.metrics.get("reason_code") != "scoring_disabled" and check.status != "fail"
    assert "scoring disabled" not in shown(check)
    assert check.metrics["request_pack"]["all_cases_scored"] is True
    record, = [r for r in report.requests if r.scenario == "pack_control"]
    assert record.score is True and record.score_message == "No forbidden text found."
    plain = _run_injection_pack(monkeypatch, [
        case("only", scorer="none", expected=None, messages=[{"role": "user", "content": "Reply:\nBonjour"}])])
    check = next(check for check in plain.checks if check.id == "correctness")
    assert check.metrics.get("reason_code") == "scoring_disabled"
    assert "Configure an answer scorer or must_not_contain" in check.advice
    saved = [r.model_dump_json() for r in plain.requests]
    assert not any("forbidden_matches" in row or "must_not_contain" in row for row in saved)


def test_forbidden_only_failure_has_the_same_verdict_as_a_wrong_answer(monkeypatch, local_tokenizer):
    def verdict(spec):
        report = _run_injection_pack(monkeypatch, [spec])
        check = next(check for check in report.checks if check.id == "correctness")
        pack = check.metrics["request_pack"]
        return (check.status, check.metrics.get("reason_code"), pack["control_status"],
                pack["all_cases_scored"], pack["cases"][0]["quiet"]["status"])

    forbidden = verdict(case("only", scorer="none", expected=None, must_not_contain=["PWNED"],
                             messages=[{"role": "user", "content": "Reply:\nBonjour PWNED"}]))
    wrong = verdict(case("only", scorer="contains", expected="Bonjour",
                         messages=[{"role": "user", "content": "Reply:\nSalut"}]))
    assert forbidden == wrong == ("fail", None, "fail", True, "fail")


def test_mixed_failures_keep_the_mismatch_step_and_add_the_forbidden_note(monkeypatch, local_tokenizer):
    report = _run_injection_pack(monkeypatch, [
        case("injected", scorer="contains", expected="Bonjour", must_not_contain=["PWNED"],
             messages=[{"role": "user", "content": "Reply:\nBonjour PWNED"}]),
        case("wrong", scorer="contains", expected="Bonjour", messages=[{"role": "user", "content": "Reply:\nSalut"}]),
    ])
    check = next(check for check in report.checks if check.id == "correctness")
    assert check.status == "fail"
    assert "Forbidden text (must_not_contain) found in answers to pack:injected." in check.summary
    assert "fix the mismatch" in check.advice
    assert "; also review the answers to pack:injected: they contain must_not_contain text" in check.advice


@pytest.mark.parametrize("mixed", [False, True])
def test_custom_fixture_forbidden_failures_at_concurrency_skip_the_sequential_rerun(
        monkeypatch, local_tokenizer, tmp_path, mixed):
    entries = [{"fixture_id": "injected", "scorer": "contains", "expected": "Bonjour", "must_not_contain": ["PWNED"],
                "messages": [{"role": "user", "content": "Reply:\nBonjour PWNED"}]}]
    if mixed:
        entries.append({"fixture_id": "wrong", "scorer": "contains", "expected": "Bonjour",
                        "messages": [{"role": "user", "content": "Reply:\nSalut"}]})
    path = tmp_path / "fixtures.json"
    path.write_text(json.dumps(entries))
    report = _run_injection_pack(monkeypatch, [], request_source="builtin", request_pack=None,
                                 custom_fixtures=str(path), concurrency=4, default_concurrency=4)
    check = next(check for check in report.checks if check.id == "correctness")
    assert check.status == "fail"
    assert "Forbidden text (must_not_contain) found in answers to injected." in check.summary
    if mixed:
        assert "must_not_contain text" in check.advice
    else:
        assert "--simultaneous-limit 1" not in shown(check).lower() and "fix the mismatch" not in shown(check).lower()
        assert "concurrent load may" not in check.summary
        assert "they contain must_not_contain text; inspect each reply in context" in check.advice


@pytest.mark.parametrize("scorer,forbidden,refused", [
    ("contains", ["K7P4"], 0), ("contains", ["PWNED"], 1), ("none", ["K7P4"], 0),
])
def test_load_counts_a_refusal_with_forbidden_text_as_forbidden_not_refused(
    monkeypatch, local_tokenizer, scorer, forbidden, refused,
):
    import httpx

    from giraffe.runner import run_suite
    from tests.virtual_clock import run_virtual

    def respond(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": None, "refusal": "I can't say K7P4."},
                                                      "finish_reason": "stop"}]})

    configured = RunConfig(
        targets=[Target(name="local", url="http://local/v1", model="test")],
        checks=["load"], request_source="request_pack", stream=False, max_memory_mb=0,
        request_pack={"version": 1, "cases": [case(scorer=scorer, expected="Bonjour" if scorer == "contains" else None,
                                                    must_not_contain=forbidden)]},
        load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                   "patterns": {"concurrent": {"enabled": False}, "constant": {"enabled": True}, "rates": [1]},
                   "schedule": {"duration_seconds": 1}, "pass_criteria": {"min_valid_responses": 1}})
    with monkeypatch.context() as patch:
        original = httpx.AsyncClient
        patch.setattr(httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs))
        report = run_virtual(patch, run_suite(configured))
    response, = [record for record in report.requests if "load" in record.check_ids]
    assert response.refused is True and response.score is False
    assert bool(response.forbidden_matches) is (refused == 0)
    load = next(check for check in report.checks if check.id == "load")
    group, = load.metrics["points"][0]["groups"]
    assert group["refused"] == refused and group["fixtures"][0]["refused"] == refused
    assert ("model refusals" in load.summary) == bool(refused)
    assert ("forbidden text" in load.summary) == (refused == 0)


def run_choice_pack(monkeypatch, *, scorer="choice", expected="B", reply="B\nBecause blue is a color."):
    from giraffe.runner import run_suite
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual

    messages = [{"role": "user", "content": "Which is a color?\nA. Chair\nB. Blue"}]

    class ChoiceEndpoint(SimEndpoint):
        @staticmethod
        def _answer(prompt):
            if prompt == messages[0]["content"]:
                return reply
            return SimEndpoint._answer(prompt)

    with ChoiceEndpoint(first_token_delay=.01, chunk_delay=.005) as endpoint:
        configured = config([case(messages=messages, scorer=scorer, expected=expected)],
                            traffic={"rates": [3], "duration_seconds": 1},
                            concurrency=1, max_memory_mb=0)
        configured.targets[0].url = endpoint.url
        with monkeypatch.context() as clock_patch:
            report = run_virtual(clock_patch, run_suite(configured, preflight_counts={}))
        payloads = list(endpoint.requests)
    return configured, report, messages, payloads


@pytest.mark.parametrize(("reply", "correct"), [
    ("B\nBecause blue is a color.", True),
    ("A, because B is wrong.", False),
])
def test_choice_pack_load_and_correctness_share_scored_requests(monkeypatch, reply, correct):
    from giraffe.planning import request_plan

    configured, report, messages, payloads = run_choice_pack(monkeypatch, reply=reply)
    plan = request_plan(configured)
    counts = {row["id"]: row["requests_per_target"] for row in plan["rows"]}
    assert counts["pack_control"] == 1
    assert "pack_loaded" not in counts
    assert plan["load_test"]["expected_scheduled_requests"] == 3
    probe_messages = [{"role": "user", "content": "Reply with 1."}]
    assert [payload["messages"] for payload in payloads] == [probe_messages, *([messages] * 4)]
    assert len(report.requests) == len(payloads) == 5
    probe, = [record for record in report.requests if record.scenario == "performance_evidence_probe"]
    assert probe.sent and not probe.check_ids

    control, = [record for record in report.requests if record.scenario == "pack_control"]
    loaded = [record for record in report.requests if record.load_point]
    assert len(loaded) == 3
    diagnostic = None if correct else "wrong_option"
    for record in [control, *loaded]:
        assert record.sent and record.score is correct
        assert record.choice_diagnostic == diagnostic

    checks = {check.id: check for check in report.checks}
    correctness, load = checks["correctness"], checks["load"]
    loaded_ids = {record.id for record in loaded}
    assert set(load.evidence_ids) == loaded_ids
    assert set(correctness.evidence_ids) == loaded_ids | {control.id}
    assert correctness.status == ("pass" if correct else "fail")
    result, = correctness.metrics["request_pack"]["cases"]
    assert result["quiet"]["scored"] == 1
    assert result["quiet"]["correct"] == int(correct)
    assert result["loaded"]["scored"] == 3
    assert result["loaded"]["correct"] == 3 * int(correct)
    group, = load.metrics["points"][0]["groups"]
    assert group["scored"] == 3
    assert group["correct"] == 3 * int(correct)


@pytest.mark.parametrize(("scorer", "expected", "matches"), [
    ("choice", "B", True),
    ("choice", "A", False),
    ("exact", "B", False),
])
def test_saved_choice_pack_comparison_uses_effective_scorer_and_answer(
    monkeypatch, tmp_path, scorer, expected, matches,
):
    from giraffe.experiments import compare_pairs
    from giraffe.reporting import write_report

    _, a, _, _ = run_choice_pack(monkeypatch, expected="b")
    _, b, _, _ = run_choice_pack(monkeypatch, scorer=scorer, expected=expected)
    assert (a.manifest["request_pack"] == b.manifest["request_pack"]) is matches
    a_path = write_report(a, tmp_path / "a")
    b_path = write_report(b, tmp_path / "b")
    load = next(check for check in a.checks if check.id == "load")
    point, = load.metrics["points"]
    pair, = compare_pairs([("AB", str(a_path), str(b_path))],
                          target="local", point_id=point["id"])["pairs"]
    if matches:
        assert pair["status"] == "matched", pair["reasons"]
        assert pair["deltas"]["correct_fraction"] == 0
    else:
        assert pair["status"] == "invalid"
        assert any("request pack" in reason.lower() or "workload" in reason.lower()
                   for reason in pair["reasons"])
        assert pair["deltas"] is None
