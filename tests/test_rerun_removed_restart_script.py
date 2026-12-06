"""Saved restart_script settings were removed; they fail with an error naming restart_command."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from giraffe.cli import main
from giraffe.models import RunConfig
from giraffe.web import create_app
from tests.test_ux_catalogue import browser_logic


SCRIPT_MESSAGE = "'restart_script' was removed; to use cold start, set restart_command for this endpoint."
TIMEOUT_MESSAGE = "'restart_script_timeout_seconds' was removed; cold start uses each target's restart_command."


def saved_config(script=None, timeout=True):
    config = {
        "config_version": 2,
        "targets": [{"name": "local", "url": "http://localhost/v1", "model": "test"}],
        "checks": ["access"],
    }
    if script is not False:
        config["targets"][0]["restart_script"] = script
    if timeout:
        config["restart_script_timeout_seconds"] = 600
    return config


@pytest.mark.parametrize("source,message", [
    (saved_config("/opt/restart.sh", timeout=False), SCRIPT_MESSAGE),
    (saved_config(None, timeout=False), SCRIPT_MESSAGE),
    (saved_config(False), TIMEOUT_MESSAGE),
])
def test_model_rejects_removed_restart_settings(source, message):
    with pytest.raises(ValidationError) as caught:
        RunConfig.model_validate(source)
    (error,) = caught.value.errors()
    assert error["type"] == "removed_setting"
    assert error["msg"] == message


def test_validate_rejects_removed_restart_settings(tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(saved_config("/opt/restart.sh")))
    assert main(["validate", "--config", str(path), "--output-format", "json"]) == 4
    errors = json.loads(capsys.readouterr().out)["errors"]
    messages = [error["message"] for error in errors]
    assert messages == [f"{TIMEOUT_MESSAGE} targets.0: {SCRIPT_MESSAGE}"]
    assert {error["type"] for error in errors} == {"removed_setting"}


def test_run_from_saved_run_rejects_removed_restart_settings(tmp_path, capsys):
    run = tmp_path / "saved"
    run.mkdir()
    (run / ".web.json").write_text(json.dumps({"id": "saved", "config": saved_config("/opt/restart.sh", timeout=False)}))
    assert main(["run", "--from", str(run), "--output", str(tmp_path / "next")]) == 4
    assert SCRIPT_MESSAGE in capsys.readouterr().err
    assert not (tmp_path / "next").exists()


@pytest.mark.realtime(reason="TestClient app lifespan timers")
def test_draft_rejects_removed_restart_settings(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        response = client.post("/api/config/draft", json=saved_config("/opt/restart.sh", timeout=False))
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["type"] == "removed_setting"
    assert error["field"] == "targets.0.restart_script"
    assert error["msg"] == SCRIPT_MESSAGE


NESTED_REMOVED = {"config_version": 2, "targets": [{"name": "local", "url": "http://127.0.0.1:8149/v1", "model": "demo",
                                                   "restart_script": "/opt/restart.sh"}],
                  "checks": ["access"], "restart_script_timeout_seconds": 60,
                  "load_test": {"schedule": {"duration_seconds": 1, "finish_seconds": 1}}}
FINISH_MESSAGE = "'finish_seconds' was removed; there is no replacement: each request finishes or reaches its own timeout."


@pytest.mark.realtime(reason="TestClient app lifespan timers")
def test_draft_reports_root_and_nested_removed_settings_together(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        response = client.post("/api/config/draft", json=NESTED_REMOVED)
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["fields"] == ["restart_script_timeout_seconds", "targets.0.restart_script",
                               "load_test.schedule.finish_seconds"]
    assert "restart_command" in error["msg"] and "no replacement" in error["msg"]
    with pytest.raises(ValidationError) as caught:
        RunConfig.model_validate(NESTED_REMOVED)
    for message in (SCRIPT_MESSAGE, TIMEOUT_MESSAGE, FINISH_MESSAGE):
        assert message in str(caught.value)


@pytest.mark.realtime(reason="TestClient app lifespan timers")
@pytest.mark.parametrize("scripted", [(0, 1), (1,)])
def test_folded_removed_settings_name_each_target(tmp_path, capsys, scripted):
    target = {"url": "http://127.0.0.1:8149/v1", "model": "demo"}
    source = {"config_version": 2, "checks": ["access"], "restart_script_timeout_seconds": 60,
              "targets": [{**target, "name": f"t{i}", **({"restart_script": "/opt/r.sh"} if i in scripted else {})}
                          for i in range(2)]}
    expected = " ".join([TIMEOUT_MESSAGE, *(f"targets.{i}: {SCRIPT_MESSAGE}" for i in scripted)])
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        response = client.post("/api/config/draft", json=source)
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["msg"] == expected
    assert error["fields"] == ["restart_script_timeout_seconds", *(f"targets.{i}.restart_script" for i in scripted)]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(source))
    assert main(["validate", "--config", str(path)]) == 4
    assert capsys.readouterr().err == f"giraffe: {expected}\n"


@pytest.mark.realtime(reason="TestClient app lifespan timers")
def test_rerun_explains_removed_restart_settings(tmp_path):
    source = saved_config("/opt/restart.sh", timeout=False)
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        body = client.post("/api/config/draft", json=source).json()
    browser_logic("const responseBody=" + json.dumps(body) + ";const savedSource=" + json.dumps(source) + r'''
location.hash='#runs/saved';state.detail={report:{manifest:{config:savedSource}},baseline_id:null};
let message;toast=text=>{message=text;};
fetch=async()=>({ok:false,status:422,json:async()=>responseBody});
await rerun();
assert.equal(message,'This run was saved by an earlier Giraffe version with settings this version no longer supports: targets.0.restart_script. Start a new run from Setup instead.');
assert.equal(location.hash,'#runs/saved');
''')


@pytest.mark.realtime(reason="TestClient app lifespan timers")
def test_rerun_lists_every_path_of_one_removed_setting_diagnostic(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        body = client.post("/api/config/draft", json=NESTED_REMOVED).json()
    (error,) = body["detail"]
    assert error["fields"] == ["restart_script_timeout_seconds", "targets.0.restart_script",
                               "load_test.schedule.finish_seconds"]
    browser_logic("const responseBody=" + json.dumps(body) + ";const savedSource=" + json.dumps(NESTED_REMOVED) + r'''
location.hash='#runs/saved';state.detail={report:{manifest:{config:savedSource}},baseline_id:null};
let message;toast=text=>{message=text;};
fetch=async()=>({ok:false,status:422,json:async()=>responseBody});
await rerun();
assert.equal(message,'This run was saved by an earlier Giraffe version with settings this version no longer supports: restart_script_timeout_seconds, targets.0.restart_script, load_test.schedule.finish_seconds. Start a new run from Setup instead.');
assert.equal(location.hash,'#runs/saved');
''')


def test_draft_preserves_unsupported_field_type_and_rerun_explains_it(tmp_path):
    source = saved_config(False, timeout=False)
    source["targets"][0]["bogus_setting"] = True
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8787") as client:
        response = client.post("/api/config/draft", json=source)
    assert response.status_code == 422, response.text
    body = response.json()
    error = next(item for item in body["detail"] if item["field"] == "targets.0.bogus_setting")
    assert error["type"] == "extra_forbidden"
    browser_logic("const responseBody=" + json.dumps(body) + ";const savedSource=" + json.dumps(source) + r'''
location.hash='#runs/saved';state.detail={report:{manifest:{config:savedSource}},baseline_id:null};
let message;toast=text=>{message=text;};
fetch=async(path,options)=>{
 assert.equal(path,'/api/config/draft');assert.equal(options.body,JSON.stringify(savedSource));
 return {ok:false,status:422,json:async()=>responseBody};
};
await rerun();
assert.equal(message,'This run was saved by an earlier Giraffe version with settings this version no longer supports: targets.0.bogus_setting. Start a new run from Setup instead.');
assert.equal(location.hash,'#runs/saved');
''')


def test_compare_run_uses_saved_baseline_after_success():
    browser_logic(r'''
renderRequestPreview=()=>{};
location.hash='#runs/saved';state.detail={id:'saved',config,baseline_id:'previous-baseline'};
state.baselines=[{id:'saved-baseline',run_id:'saved'}];
api=async(path,options)=>{assert.equal(path,'/api/config/draft');return {config:JSON.parse(options.body)};};
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'compare-run'}}:null}});
assert.equal(state.prefillBaseline,'saved-baseline');assert.equal(location.hash,'#new');
''')


def test_rerun_preserves_route_guard():
    browser_logic(r'''
location.hash='#runs/saved';state.detail={id:'saved',config};const original=state.config;
state.baselines=[{id:'saved-baseline',run_id:'saved'}];state.prefillBaseline='existing-baseline';
api=async()=>{state.routeVersion++;location.hash='#runs/other';return {config};};
await listeners.click({target:{closest:q=>q==='[data-action]'?{dataset:{action:'compare-run'}}:null}});
assert.equal(location.hash,'#runs/other');assert.equal(state.config,original);
assert.equal(state.prefillBaseline,'existing-baseline');
''')


def test_rerun_keeps_other_error_message_and_stays_on_run():
    browser_logic(r'''
location.hash='#runs/saved';state.detail={config};let message;toast=text=>{message=text;};
api=async()=>{throw new Error('Draft request failed');};
await rerun();assert.equal(message,'Draft request failed');assert.equal(location.hash,'#runs/saved');
''')
