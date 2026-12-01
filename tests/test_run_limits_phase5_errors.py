"""Structured conflicts share destinations, safe evidence and CLI/API copy."""

import json

import pytest

from giraffe.cli import main
from giraffe.configuration_errors import configuration_errors
from tests.test_web import browser


TARGET = {"name": "local", "url": "http://endpoint.invalid/v1", "model": "model"}
SINGLE = ("250 requests/second × 3,600 seconds = 900,000 planned arrivals. "
          "This traffic plan allows at most 100,000 per endpoint. "
          "At this rate, the longest stage is 400 seconds (6 minutes 40 seconds).")


def config(**updates):
    return {"config_version": 2, "targets": [TARGET], "checks": ["load"], **updates}


CONFLICTS = [
    config(checks=["tools"], stream=False, tool_checks={"modes": ["stream"]}),
    config(checks=["sessions"], test_options={"sessions": {"max_output_tokens": 256}}),
    config(checks=["correctness"], concurrency=40, test_options={"correctness": {"concurrency": 64}}),
    config(checks=["load"], concurrency=40, load_test={"patterns": {"concurrent": {"levels": [64]}}}),
    config(checks=["load"], concurrency=40, load_test={"patterns": {"bursts": {"enabled": True, "size": 64, "first_seconds": 0}}}),
    config(checks=["sessions"], concurrency=16, sessions={"sessions": 64, "concurrency": 32}),
    config(checks=["consistency"], concurrency=40, consistency={"levels": [64]}),
    config(checks=["load"], load_test={"profile": {"medium": {"input_tokens": 1}}}),
    config(checks=["load"], stream=False, load_test={"workloads": {"interference": {"enabled": True}}}),
    config(checks=["correctness"], request_source="request_pack", request_pack={"version": 1, "cases": [{
        "fixture_id": "one", "messages": [{"role": "user", "content": "Question"}], "scorer": "none"}]},
        test_options={"correctness": {"max_output_tokens": 256}}),
    config(checks=["load"], load_test={"workloads": {"interference": {"trigger": "bad"}}}),
    config(checks=["access"], targets=[{"url": "http://endpoint.invalid/v1", "model": "model"}]),
]


@pytest.mark.parametrize("values", CONFLICTS)
@pytest.mark.parametrize("command", ["validate", "preview", "run"])
async def test_api_and_cli_use_same_conflict_messages(tmp_path, capsys, values, command):
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 422, response.text
    api_issues = response.json()["detail"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    assert main([command, "--config", str(path), "--output-format", "json"]) == 4
    captured = capsys.readouterr()
    assert captured.err == ""
    cli_issues = json.loads(captured.out)["errors"]
    assert [issue["message"] for issue in cli_issues] == [issue["msg"] for issue in api_issues]
    for issue in api_issues:
        assert issue["field"] == issue["fields"][0]
        assert issue["actions"]
        assert all(action.get("field") in issue["fields"] or action.get("fields") for action in issue["actions"])
    for cli, api in zip(cli_issues, api_issues):
        if "fields" in cli:
            assert cli["fields"] == api["fields"]
            assert cli["values"] == api["values"]
            assert cli["actions"] == api["actions"]


@pytest.mark.parametrize("location,fields,expected", [
    (("body", "config", "load_test"), ["patterns.rates", "schedule.duration_seconds"],
     ["load_test.patterns.rates", "load_test.schedule.duration_seconds"]),
    (("body", "config", "load_test"), ["load_test.patterns.rates", "load_test.schedule.duration_seconds"],
     ["load_test.patterns.rates", "load_test.schedule.duration_seconds"]),
    (("body", "load_test", "profile", "medium", "input_tokens"), ["medium.input_tokens", "short.input_tokens"],
     ["load_test.profile.medium.input_tokens", "load_test.profile.short.input_tokens"]),
    (("body", "load_test", "profile", "medium", "input_tokens"), ["short.input_tokens", "medium.input_tokens"],
     ["load_test.profile.short.input_tokens", "load_test.profile.medium.input_tokens"]),
])
def test_relative_fields_values_and_actions_get_one_consistent_prefix(location, fields, expected):
    issues = configuration_errors([{"loc": location, "type": "test_conflict", "msg": "Conflict",
        "ctx": {"fields": fields, "values": {fields[0]: 250, fields[1]: 3600, "planned_arrivals": 900000},
                "actions": [{"label": "Use 400 seconds", "field": fields[1], "value": 400},
                            {"label": "Edit both", "fields": fields}]}}], {})
    issue, = issues
    assert issue["fields"] == expected
    assert issue["values"][expected[0]] == 250
    assert issue["values"][expected[1]] == 3600
    assert issue["values"]["planned_arrivals"] == 900000
    assert issue["actions"] == [{"label": "Use 400 seconds", "field": expected[1], "value": 400},
                                {"label": "Edit both", "fields": expected}]


def test_diagnostics_keep_computed_numbers_but_never_echo_sensitive_or_nonfinite_values():
    issue, = configuration_errors([{"loc": ("body", "load_test"), "type": "load_test", "msg": SINGLE,
        "ctx": {"fields": ["load_test.patterns.rates", "load_test.schedule.duration_seconds"],
                "values": {"load_test.patterns.rates": [250], "load_test.schedule.duration_seconds": 3600, "planned_arrivals": 900000,
                           "api_key": 1234, "secret": "PRIVATE", "headers": {"Authorization": "PRIVATE"},
                           "nan": float("nan"), "inf": float("inf"), "nested": {"private": 1},
                           "invalid": [1, "PRIVATE"]},
                "actions": [{"label": "Wrong field", "field": "api_key", "value": 1234},
                            {"label": "Wrong value", "field": "load_test.patterns.rates", "value": float("inf")}],
                "input": "PRIVATE"}}], {"load_test": {"patterns": {"rates": [250]}, "schedule": {"duration_seconds": 3600}}, "api_key": "PRIVATE"})
    assert issue["values"] == {"load_test.patterns.rates": [250], "load_test.schedule.duration_seconds": 3600, "planned_arrivals": 900000}
    assert all(action["field"] in issue["fields"] for action in issue["actions"])
    assert "PRIVATE" not in json.dumps(issue, allow_nan=False)
    assert "input" not in issue and "ctx" not in issue


async def test_tool_stream_conflict_has_both_setting_destinations_and_safe_bool_evidence(tmp_path):
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=config(checks=["tools"], stream=False,
                                                                      tool_checks={"modes": ["stream"]}))
    assert response.status_code == 422
    issue, = response.json()["detail"]
    assert issue["fields"] == ["tool_checks.modes", "stream"]
    assert issue["values"] == {"stream": False}
    assert [action["field"] for action in issue["actions"]] == issue["fields"]
    assert issue["msg"] == "Enable streaming on Connect or choose complete tool requests."


async def test_plan_warning_classes_all_supply_inline_fields_safe_values_and_edit_actions(tmp_path):
    values = config(checks=["load", "correctness"], concurrency=2, max_requests=1, max_duration_seconds=.5,
        load_test={"patterns": {"concurrent": {"enabled": False}, "rates": [25]},
                   "schedule": {"duration_seconds": 1}})
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 200, response.text
    plan = response.json()["request_plan"]
    for group in ("concurrency_warnings", "load_warnings", "time_warnings", "request_warnings"):
        assert plan[group]
        for issue in plan[group]:
            assert issue["fields"]
            assert "values" in issue
            assert issue["actions"]
            assert issue["msg"] in plan["warnings"]


@pytest.mark.parametrize("time_budget,request_budget", [(None, None), (300, None), (None, 100), (300, 100)])
async def test_a13_valid_long_traffic_has_separate_nonblocking_budget_guidance(tmp_path, capsys, time_budget, request_budget):
    values = config(load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                               "patterns": {"concurrent": {"enabled": False}, "rates": [25]},
                               "schedule": {"duration_seconds": 3600}},
                    max_duration_seconds=time_budget, max_requests=request_budget)
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/validate", json=values)
    assert response.status_code == 200, response.text
    plan = response.json()["request_plan"]
    assert plan["load_test"]["expected_scheduled_requests"] == 90000
    assert plan["errors"] == []
    assert bool(plan["time_warnings"]) == (time_budget is not None)
    assert bool(plan["request_warnings"]) == (request_budget is not None)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    assert main(["validate", "--config", str(path), "--output-format", "json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["config"]["load_test"]["patterns"]["rates"] == [25]
    assert cli["config"]["load_test"]["schedule"]["duration_seconds"] == 3600
    for warning in [*plan["time_warnings"], *plan["request_warnings"]]:
        assert warning["msg"] in cli["warnings"]


@pytest.mark.parametrize('endpoint', ['draft', 'preview', 'validate', 'plan', 'start', 'cli'])
async def test_merged_arrival_cap_preserves_arithmetic_and_a_duration_only_correction(tmp_path, endpoint):
    values = config(checks=['load'], load_test={
        'workloads': {'combinations': {'selected': ['short_short']}},
        'patterns': {'concurrent': {'enabled': False}, 'constant': {'enabled': True}, 'rates': [250]},
        'schedule': {'duration_seconds': 3600}})
    route = '/api/runs' if endpoint == 'start' else '/api/config/' + endpoint
    async with browser(tmp_path) as client:
        response = await client.post(route, json={'config': values} if endpoint in {'start', 'cli'} else values)
        assert response.status_code == 422, response.text
        issue, = response.json()['detail']
        assert issue['msg'] == SINGLE + ' This bounds scheduled traffic only; run budgets are separate.'
        assert issue['fields'] == ['load_test.patterns.rates', 'load_test.schedule.duration_seconds']
        assert issue['values'] == {'load_test.patterns.rates': [250], 'load_test.schedule.duration_seconds': 3600,
            'planned_arrivals': 900000, 'maximum_planned_arrivals': 100000, 'longest_stage_seconds': 400}
        assert issue['actions'] == [
            {'label': 'Use 400 seconds', 'field': 'load_test.schedule.duration_seconds', 'value': 400},
            {'label': 'Edit Rates (requests/second)', 'field': 'load_test.patterns.rates'}]
        action = issue['actions'][0]
        owner = values
        *parents, field = action['field'].split('.')
        for parent in parents:
            owner = owner[parent]
        owner[field] = action['value']
        fixed = await client.post('/api/config/preview', json=values)
    assert fixed.status_code == 200, fixed.text
    assert fixed.json()['config']['load_test']['patterns']['rates'] == [250]
    assert fixed.json()['config']['load_test']['schedule']['duration_seconds'] == 400
    assert fixed.json()['request_plan']['load_test']['expected_scheduled_requests'] == 100000
