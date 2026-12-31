"""Exercise browser job boundaries and the real suite through its local HTTP API."""

import asyncio
import json
import os
import re
import threading
from pathlib import Path
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
import pytest
from fastapi import HTTPException

from tests.fake_endpoint import FakeEndpoint
from giraffe.models import (
    CHECK_LIMIT_FIELDS, CHECK_OPTION_FIELDS, DEFAULT_CHECKS, CheckResult, RequestRecord, RunConfig, RunReport,
)
from giraffe.reporting import write_report
from giraffe.web import create_app

pytestmark = pytest.mark.usefixtures("local_tokenizer")


@pytest.mark.parametrize("endpoint", ["preview", "draft", "validate", "plan"])
async def test_config_conflicts_include_fields_and_safe_values(tmp_path, endpoint):
    values = config(checks=["load"], concurrency=40, load_test={"patterns": {"concurrent": {"levels": [1, 2]}}})
    values["load_test"]["patterns"]["concurrent"]["levels"] = [1, 64]
    async with browser(tmp_path) as client:
        response = await client.post(f"/api/config/{endpoint}", json=values)
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["field"] == "load_test.patterns.concurrent.levels"
    assert error["fields"] == ["load_test.patterns.concurrent.levels", "concurrency"]
    assert error["values"] == {"load_test.patterns.concurrent.levels": [1, 64], "concurrency": 40}
    assert error["msg"] == "Concurrency levels exceed the run ceiling: 64 > 40. Update Run limits or lower the levels."


@pytest.mark.parametrize("endpoint", ["preview", "validate"])
async def test_config_time_policy_before_start(tmp_path, endpoint):
    values = config(checks=["load"], max_duration_seconds=9,
                    load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                               "patterns": {"concurrent": {"enabled": False}, "rates": [1, 2]},
                               "schedule": {"duration_seconds": 5}})
    async with browser(tmp_path) as client:
        response = await client.post(f"/api/config/{endpoint}", json=values)
        assert response.status_code == 200, response.text
        plan = response.json()["request_plan"]
        assert plan["errors"] == []
        assert plan["time_warnings"][0]["fields"][0] == "max_duration_seconds"
        assert plan["time_warnings"][0]["cut_checks"]
        values["max_duration_seconds"] = 12
        response = await client.post(f"/api/config/{endpoint}", json=values)
        assert response.status_code == 200
        assert response.json()["request_plan"]["time_warnings"]


async def test_time_coverage_warnings_remain_editable_exportable_and_allow_dataset_changes(tmp_path, fake_runner):
    values = config(checks=["load"], max_duration_seconds=120,
                    load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                               "patterns": {"concurrent": {"enabled": False}, "rates": [1, 2, 3]},
                               "schedule": {"duration_seconds": 60}})
    async with browser(tmp_path) as client:
        for edit in (False, True):
            if edit:
                values["request_pack"] = {"version": 1, "cases": [{"fixture_id": "one",
                    "messages": [{"role": "user", "content": "Question"}], "scorer": "none"}]}
                values["request_source"] = "request_pack"
            response = await client.post("/api/config/draft", json=values)
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["request_plan"]["errors"] == []
            assert result["request_plan"]["time_warnings"][0]["fields"][0] == "max_duration_seconds"
            values = result["config"]  # Applying/importing and saving the normalized draft stays possible.
            assert values["max_duration_seconds"] == 120
            assert (await client.post("/api/config/validate", json=values)).status_code == 200
            assert (await client.post("/api/config/cli", json={"config": values})).status_code == 200
            started = await client.post("/api/runs", json={"config": values})
            assert started.status_code == 202, started.text
            assert (await finished(client, started.json()["id"]))["state"] == "completed"


@pytest.mark.parametrize("updates,field,expected", [
    ({"checks": ["load"], "concurrency": 4, "load_test": {"patterns": {"concurrent": {"levels": [1, 16]}}}}, "concurrency", 4),
    ({"checks": ["correctness"], "concurrency": 4, "test_options": {"correctness": {"concurrency": 8}}}, "concurrency", 4),
])
async def test_conflicts_resolve_explicit_ceiling_and_omitted_request_defaults(tmp_path, updates, field, expected):
    values = {"targets": [{"name": "local", "url": "http://localhost/v1", "model": "test"}], **updates}
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert "None" not in error["msg"]
    assert error["values"][field] == expected


async def test_profile_caps_can_exceed_suite_default_without_clamping(tmp_path):
    values = {"targets": [{"name": "local", "url": "http://localhost/v1", "model": "test"}],
              "checks": ["load"], "max_output_tokens": "64", "load_test": {
                  "profile": {"short": {"input_tokens": 128, "output_tokens": 16},
                              "medium": {"input_tokens": 512, "output_tokens": 48},
                              "long": {"input_tokens": 2048, "output_tokens": 96}}}}
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 200, response.text
    resolved = response.json()["config"]
    assert resolved["max_output_tokens"] == 64
    assert resolved["load_test"]["profile"] == {
        "short": {"input_tokens": 128, "output_tokens": 16},
        "medium": {"input_tokens": 512, "output_tokens": 48},
        "long": {"input_tokens": 2048, "output_tokens": 96},
    }


@pytest.mark.parametrize("raw_limit,expected", [("64", 200), ("not-a-number", 422)])
async def test_concurrent_defaults_do_not_compare_raw_numeric_strings(tmp_path, raw_limit, expected):
    values = {"targets": [{"name": "local", "url": "http://localhost/v1", "model": "test"}],
              "checks": ["load"], "concurrency": "4", "max_output_tokens": raw_limit,
              "load_test": {"profile":{"short":{"input_tokens":128,"output_tokens":16},"medium":{"input_tokens":512,"output_tokens":32},"long":{"input_tokens":2048,"output_tokens":64}}}}
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == expected, response.text
    if expected == 200:
        assert response.json()["config"]["max_output_tokens"] == 64
        assert response.json()["config"]["load_test"]["profile"]["long"]["output_tokens"] == 64


async def test_performance_workload_cap_can_exceed_suite_default(tmp_path):
    values = config(checks=["sessions"], max_output_tokens=64, sessions={"profile": "performance",
        "modes": ["live"], "workloads": [{"name": "coding", "turns": ["First", "Next"], "max_tokens": 32}]})
    values["sessions"]["workloads"][0]["max_tokens"] = "96"
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 200, response.text
    assert response.json()["config"]["sessions"]["workloads"][0]["max_tokens"] == 96
    assert response.json()["config"]["max_output_tokens"] == 64
    assert response.json()["request_plan"]["errors"] == []


async def test_workload_question_validation_does_not_echo_numeric_input(tmp_path):
    values = config(checks=["sessions"], sessions={"profile": "performance", "modes": ["live"],
        "workloads": [{"name": "chat", "turns": ["First", "Second"]}]})
    values["sessions"]["workloads"][0]["turns"][0] = 123456789
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 422
    assert "123456789" not in response.text


async def test_field_validation_has_destination_without_echoing_secret_input(tmp_path):
    values = config(checks=["access"])
    values["request_timeout_seconds"] = "pasted-secret"
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["field"] == "request_timeout_seconds"
    assert error["loc"] == ["body", "request_timeout_seconds"]
    assert error["values"] == {}
    assert "pasted-secret" not in response.text


async def test_check_timeout_can_exceed_suite_default(tmp_path):
    values = config(checks=["access"], request_timeout_seconds=30)
    values["test_options"] = {"access": {"request_timeout_seconds": 60}}
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
    assert response.status_code == 200, response.text
    plan = response.json()["request_plan"]
    assert plan["request_settings"]["access"]["request_timeout_seconds"] == 60
    assert response.json()["config"]["request_timeout_seconds"] == 30
    assert plan["errors"] == []


async def test_nonfinite_validation_values_remain_serializable(tmp_path):
    values = config(checks=["access"])
    values["request_timeout_seconds"] = float("nan")
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", content=json.dumps(values),
                                     headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["values"] == {}


async def test_short_time_budget_starts_partial_fixed_window_work(tmp_path, fake_runner):
    values = config(checks=["load"], max_duration_seconds=1,
                    load_test={"workloads": {"combinations": {"selected": ["short_short"]}},
                               "patterns": {"concurrent": {"enabled": False}, "rates": [1]},
                               "schedule": {"duration_seconds": 2}})
    async with browser(tmp_path) as client:
        response = await client.post("/api/runs", json={"config": values})
        assert response.status_code == 202, response.text
        assert (await finished(client, response.json()["id"]))["state"] == "completed"
        assert len((await client.get("/api/runs")).json()["runs"]) == 1


def test_run_summary_targets_record_each_metrics_source_and_profile():
    from giraffe.web import _targets
    values = config(checks=["access"])
    values["targets"].append({**values["targets"][0], "name": "other", "metrics_profile": "sglang",
                              "metrics_url": "http://localhost:9000/metrics"})
    assert _targets(RunConfig.model_validate(values).model_dump(mode="json")) == [
        {"name": "local", "model": "test-model", "url": "http://localhost:11434/v1",
         "metrics_profile": "unknown", "metrics_url": None},
        {"name": "other", "model": "test-model", "url": "http://localhost:11434/v1",
         "metrics_profile": "sglang", "metrics_url": "http://localhost:9000/metrics"}]


def config(**updates):
    return RunConfig(targets=[{"name": "local", "url": "http://localhost:11434/v1",
                               "model": "test-model"}], **updates).model_dump(mode="json")


def report(configuration, *, cancelled=False):
    return RunReport(run_id="suite-run-id", started_at="2026-10-04T10:00:00+00:00",
                     finished_at="2026-10-04T10:00:01+00:00",
                     overall="inconclusive" if cancelled else "pass",
                     observations={"request_counts": {"sent": 1, "budget_counted": 1,
                         "budget_counted_unsent": 0, "budget_exempt": 0, "saved_observations": 1,
                         "budget_exempt_by_reason": {}, "available": True, "complete": True, "targets": {}}},
                     manifest={"config": configuration.model_dump(mode="json")},
                     abort_reason="cancelled by user" if cancelled else None,
                     checks=[CheckResult(id="serving", target="local", title="Serving success",
                                         status="inconclusive" if cancelled else "pass",
                                         summary="Interrupted" if cancelled else "Completed")],
                     requests=[RequestRecord(id="request-one", target="local", fixture_id="short",
                                             scenario="warm", check_ids=["serving"],
                                             started_at="2026-10-04T10:00:00+00:00",
                                             status="completed", valid=True, score=True, sent=True,
                                             output="private successful answer", output_chars=25)])


async def successful_runner(configuration, *, progress, stop_event):
    progress({"event": "request_completed", "target": "local", "scenario": "warm",
              "completed": 1, "attempted": 1})
    await asyncio.sleep(0.01)
    return report(configuration)


@pytest.mark.parametrize("checks", [[], ["load"], ["correctness"]])
async def test_pack_preview_matches_cli_and_preserves_blank_model_draft(tmp_path, monkeypatch, capsys, checks):
    import io
    from giraffe.cli import main
    from tests.test_cli import operator_pack

    values = config(checks=["load"], request_source="request_pack", request_pack=operator_pack())
    values["targets"][0]["model"] = ""
    values["checks"] = checks
    monkeypatch.setattr("giraffe.web.run_suite", lambda *a, **k: pytest.fail("Preview sent traffic"))
    monkeypatch.setattr("giraffe.web.load_custom_fixtures", lambda *a: pytest.fail("Preview read fixtures"))
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/preview", json=values)
        assert response.status_code == 200, response.text
        normalized = response.json()["config"]
        assert normalized["request_pack"] == values["request_pack"]
        assert normalized["targets"][0]["model"] == ""
        assert (await client.post("/api/config/draft", json=normalized)).json()["config"] == normalized
        for endpoint in ("/api/config/cli", "/api/runs"):
            assert (await client.post(endpoint, json={"config": normalized})).status_code == 422
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(values)))
        assert main(["preview", "--config", "-"]) == 0
        assert json.loads(capsys.readouterr().out) == response.json()
        assert (await client.get("/api/runs")).json()["runs"] == []


@pytest.mark.parametrize("pack", ["/private/pack.json", "https://example.com/pack.json", {
    "version": 1, "cases": [{"fixture_id": "secret", "messages": [{"role": "user", "content": "PRIVATE_SECRET"}],
                            "scorer": "PRIVATE_SECRET"}]}])
async def test_pack_api_rejects_paths_and_bad_cases_without_input_echo(tmp_path, monkeypatch, pack):
    monkeypatch.setattr("giraffe.web.run_suite", lambda *a, **k: pytest.fail("Invalid pack sent traffic"))
    monkeypatch.setattr("giraffe.web.load_custom_fixtures", lambda *a: pytest.fail("Invalid pack read fixtures"))
    values = config() | {"request_source": "request_pack", "request_pack": pack}
    async with browser(tmp_path) as client:
        for endpoint in ("/api/config/preview", "/api/config/draft", "/api/config/validate", "/api/config/cli", "/api/runs"):
            body = {"config": values} if endpoint in {"/api/config/cli", "/api/runs"} else values
            response = await client.post(endpoint, json=body)
            assert response.status_code == 422, response.text
            assert "PRIVATE_SECRET" not in response.text
            assert "request_pack" in str(response.json()["detail"][0]["loc"])
        assert (await client.get("/api/runs")).json()["runs"] == []


async def test_pack_conflicts_with_legacy_before_files_or_run_creation(tmp_path, monkeypatch):
    from tests.test_cli import operator_pack

    monkeypatch.setattr("giraffe.web.load_custom_fixtures", lambda *a: pytest.fail("Read conflicting fixtures"))
    values = config() | {"request_source": "request_pack", "request_pack": operator_pack(),
                         "custom_fixtures": "/missing/fixtures.json"}
    async with browser(tmp_path) as client:
        for endpoint in ("/api/config/preview", "/api/config/cli", "/api/runs"):
            response = await client.post(endpoint, json=values if endpoint.endswith("preview") else {"config": values})
            assert response.status_code == 422
            assert "cannot be combined" in response.text
        assert (await client.get("/api/runs")).json()["runs"] == []


async def test_pack_saved_config_download_preserves_inputs_under_response_retention(tmp_path, fake_runner):
    from tests.test_cli import operator_pack

    pack = operator_pack()
    pack["cases"][0]["messages"][0]["content"] = "api_key=literal-case-content " * 1000
    values = config(checks=["correctness"], request_source="request_pack", request_pack=pack,
                    retention="none")
    async with browser(tmp_path) as client:
        identifier = await start(client, values)
        result = await finished(client, identifier)
        saved = (await client.get(f"/api/runs/{identifier}/config.json")).json()
        assert saved["request_pack"] == values["request_pack"]
        assert result["report"]["requests_compact"]
        evidence = await client.get(f"/api/runs/{identifier}/requests/{result['report']['requests'][0]['id']}")
        assert evidence.json()["output"] == ""
        command = await client.post("/api/config/cli", json={"config": saved})
        assert command.status_code == 200
        assert "api_key=literal-case-content" in command.json()["command"]


@asynccontextmanager
async def browser(tmp_path, **kwargs):
    app = create_app(tmp_path, **kwargs)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://localhost:8787") as client:
            yield client


async def finished(client, identifier):
    for _ in range(200):
        detail = (await client.get(f"/api/runs/{identifier}")).json()
        if detail["state"] not in {"running", "stopping"}:
            return detail
        await asyncio.sleep(0.01)
    pytest.fail("Run did not finish")


async def detail_when(client, identifier, ready):
    for _ in range(200):
        detail = (await client.get(f"/api/runs/{identifier}")).json()
        if ready(detail):
            return detail
        await asyncio.sleep(0.01)
    pytest.fail("Run progress did not become ready")


async def start(client, configuration=None, **values):
    response = await client.post("/api/runs", json={"config": configuration or config(), **values})
    assert response.status_code == 202, response.text
    return response.json()["id"]


@pytest.fixture
def fake_runner(monkeypatch):
    monkeypatch.setattr("giraffe.web.run_suite", successful_runner)


@pytest.mark.parametrize("path", [
    "/", "/static/index.html", "/static/styles.css", "/static/app.js", "/static/form-config.mjs",
    "/static/run-view.mjs",
])
async def test_frontend_assets_require_revalidation_without_losing_validators(tmp_path, path):
    async with browser(tmp_path) as client:
        response = await client.get(path, params={"v": "previous-build"})
        assert response.status_code == 200
        assert response.headers.get("cache-control") == "no-cache"
        assert response.headers["etag"]
        assert response.headers["last-modified"]
        if path == "/":
            return  # The index route uses FileResponse; static files support conditional responses.
        unchanged = await client.get(response.url, headers={"If-None-Match": response.headers["etag"]})
        assert unchanged.status_code == 304
        assert unchanged.content == b""
        assert unchanged.headers.get("cache-control") == "no-cache"
        assert unchanged.headers["etag"] == response.headers["etag"]
        changed = await client.get(response.url, headers={"If-None-Match": '"previous-build"'})
        assert changed.status_code == 200
        assert changed.content == response.content
        assert changed.headers.get("cache-control") == "no-cache"
        head = await client.head(response.url)
        assert head.status_code == 200
        assert head.content == b""
        assert head.headers["etag"] == response.headers["etag"]
        assert head.headers.get("cache-control") == "no-cache"


@pytest.mark.parametrize("path,expected_text", [
    ("/", "<title>Giraffe · Endpoint checks</title>"),
    ("/static/app.js", "Go to…"),
    ("/static/run-view.mjs", "pass:'✓'"),
])
async def test_frontend_text_assets_use_utf8_with_a_non_utf8_locale(
    tmp_path, monkeypatch, path, expected_text,
):
    from pathlib import Path

    read_text = Path.read_text

    def locale_read_text(file, encoding=None, errors=None):
        return read_text(file, encoding=encoding or "cp1252", errors=errors)

    monkeypatch.setattr(Path, "read_text", locale_read_text)
    async with browser(tmp_path) as client:
        response = await client.get(path)
    assert response.status_code == 200
    assert expected_text in response.text


async def test_frontend_entrypoints_and_module_dependency_have_versioned_content_hashes(tmp_path):
    async with browser(tmp_path) as client:
        index = await client.get("/")
        app_match = re.search(r'<script type="module" src="([^"]+)"', index.text)
        style_match = re.search(r'<link rel="stylesheet" href="([^"]+)"', index.text)
        assert app_match and style_match
        app = await client.get(app_match[1])
        style = await client.get(style_match[1])
        assert app.status_code == style.status_code == 200
        form_match = re.search(r"from ['\"]([^'\"]+form-config\.mjs\?[^'\"]+)['\"];", app.text)
        assert form_match
        form = await client.get(urljoin(str(app.url), form_match[1]))
        assert form.status_code == 200
        view_match = re.search(r"from ['\"]([^'\"]+run-view\.mjs\?[^'\"]+)['\"];", app.text)
        assert view_match
        view = await client.get(urljoin(str(app.url), view_match[1]))
        assert view.status_code == 200
        versions = [parse_qs(urlsplit(str(asset.url)).query).get("v", [None])[0]
                    for asset in (app, style, form, view)]
        import hashlib
        from giraffe import __version__
        assert versions == [f"{__version__}-{hashlib.sha256(asset.content).hexdigest()[:16]}"
                            for asset in (app, style, form, view)]
        for asset in (app, style, form, view):
            assert asset.headers.get("cache-control") == "no-cache"


async def test_frontend_cache_policy_preserves_api_and_font_responses(tmp_path):
    async with browser(tmp_path) as client:
        bootstrap = await client.get("/api/bootstrap")
        assert bootstrap.status_code == 200
        assert "cache-control" not in bootstrap.headers
        font = await client.get("/static/fonts/Geist-Variable.woff2")
        assert font.status_code == 200
        assert "cache-control" not in font.headers
        unchanged = await client.get(font.url, headers={"If-None-Match": font.headers["etag"]})
        assert unchanged.status_code == 304
        assert "cache-control" not in unchanged.headers


async def test_bootstrap_has_blank_model_and_no_automatic_traffic(tmp_path, monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("Bootstrap must not send inference requests")
    monkeypatch.setattr("giraffe.web.run_suite", forbidden)
    async with browser(tmp_path) as client:
        result = (await client.get("/api/bootstrap")).json()
        assert result["config"]["targets"][0]["model"] == ""
        assert result["config"]["restart_target"] is None
        from giraffe.models import CHECK_NAMES
        assert {check["id"] for check in result["checks"]} == set(CHECK_NAMES)
        assert any(check["id"] == "gateway_attribution" for check in result["checks"])
        assert len(result["checks"]) == 22
        assert next(check for check in result["checks"] if check["id"] == "scale_down")["optional"] is True
        assert "scale_down" not in result["config"]["checks"]
        assert result["config"]["scale_down"] is None
        assert {c["id"] for c in result["checks"] if not c["optional"]} == set(DEFAULT_CHECKS)
        assert result["active_run_id"] is None
        assert (await client.get("/api/runs")).json()["runs"] == []


async def test_bootstrap_exposes_authoritative_configuration_fields(tmp_path):
    async with browser(tmp_path) as client:
        result = (await client.get("/api/bootstrap")).json()
        for check in result["checks"]:
            assert set(check["option_fields"]) == CHECK_OPTION_FIELDS.get(check["id"], set())
            assert set(check["limit_fields"]) == CHECK_LIMIT_FIELDS.get(check["id"], set())
            assert set(check["option_fields"]) <= result["option_schema"]["properties"].keys()
            assert set(check["limit_fields"]) <= result["limits_schema"]["properties"].keys()
        assert result["config"]["checks"] == list(DEFAULT_CHECKS)


@pytest.mark.parametrize("provided_config", [False, True], ids=["fresh-browser", "provided-unlimited"])
async def test_request_plan_is_additive_on_every_setup_endpoint(tmp_path, monkeypatch, provided_config):
    from giraffe.request_pack import pack_preview

    monkeypatch.setattr("giraffe.web.run_suite", lambda *a, **k: pytest.fail("Setup sent traffic"))
    defaults = config(checks=list(DEFAULT_CHECKS)) if provided_config else None
    async with browser(tmp_path, defaults=defaults) as client:
        bootstrap = (await client.get("/api/bootstrap")).json()
        assert bootstrap["request_plan"]["planned_per_target"] == 13
        assert bootstrap["browser_default_run_limits"] is (not provided_config)
        assert next(row for row in bootstrap["checks"] if row["id"] == "knee")["defaults"] == {
            "concurrency": 64, "max_requests": None, "max_duration_seconds": None}
        values = bootstrap["config"]
        assert values["max_requests"] == (None if provided_config else 50000)
        assert values["max_duration_seconds"] == (None if provided_config else 7200)
        assert values["concurrency"] == (None if provided_config else 128)
        values["targets"][0]["model"] = "test-model"
        for endpoint in ("draft", "validate", "preview"):
            response = await client.post(f"/api/config/{endpoint}", json=values)
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["config"] == values
            assert result["request_plan"] == bootstrap["request_plan"]
            if endpoint == "preview":
                assert result["request_pack_preview"] == pack_preview(RunConfig.model_validate(values))
        values["targets"][0]["model"] = ""
        values["checks"] = []
        draft = (await client.post("/api/config/draft", json=values)).json()
        assert draft["config"]["checks"] == []
        assert draft["request_plan"]["planned_total"] == 0


async def test_launcher_defaults_preserve_explicit_checks(tmp_path):
    values = config(checks=["access", "generation", "load"])
    async with browser(tmp_path, defaults=values) as client:
        result = (await client.get("/api/bootstrap")).json()
        assert result["config"]["checks"] == values["checks"]
        from giraffe.planning import request_plan
        assert result["request_plan"]["planned_per_target"] == request_plan(RunConfig.model_validate(values))["planned_per_target"]


async def test_capabilities_share_the_cli_catalog_and_do_not_start_traffic(tmp_path, monkeypatch):
    from giraffe import __version__
    from giraffe.capabilities import capabilities

    async def forbidden(*args, **kwargs):
        pytest.fail("Capability discovery must not send traffic")

    monkeypatch.setattr("giraffe.web.run_suite", forbidden)
    async with browser(tmp_path) as client:
        discovery = (await client.get("/api/capabilities")).json()
        bootstrap = (await client.get("/api/bootstrap")).json()
        assert discovery == capabilities()
        assert discovery["version"] == __version__
        assert discovery["checks"] == bootstrap["checks"]
        assert discovery["config_schema"] == bootstrap["config_schema"]
        assert (await client.get("/api/runs")).json()["runs"] == []


async def test_copy_cli_preserves_intent_without_starting_a_run(tmp_path, monkeypatch):
    from giraffe.handoff import cli_command

    async def forbidden(*args, **kwargs):
        pytest.fail("Copy CLI must not start traffic")

    monkeypatch.setattr("giraffe.web.run_suite", forbidden)
    values = config(checks=["correctness"], test_options={"correctness": {"samples": 9}})
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/cli", json={"config": values})
        assert response.status_code == 200
        assert response.json() == {"command": cli_command(RunConfig.model_validate(values))}
        assert (await client.get("/api/runs")).json()["runs"] == []
        assert not any(path.is_dir() and not path.name.startswith(".") for path in tmp_path.iterdir())


@pytest.mark.parametrize("mode,restart_target,config_restart,hook", [
    ("normal", "local", None, ["true"]),
    ("normal", None, "local", ["true"]),
    ("cold-start", None, None, ["true"]),
    ("cold-start", "unknown", None, ["true"]),
    ("cold-start", "local\x00", None, ["true"]),
    ("cold-start", "local", None, None),
])
async def test_copy_cli_and_start_reject_the_same_invalid_restart_intent(
    tmp_path, mode, restart_target, config_restart, hook,
):
    values = config(checks=["access"])
    values["targets"][0]["restart_command"] = hook
    values["restart_target"] = config_restart
    body = {"config": values, "mode": mode, "restart_target": restart_target}
    async with browser(tmp_path, allow_restart_command=True) as client:
        copy = await client.post("/api/config/cli", json=body)
        start = await client.post("/api/runs", json=body)
        assert copy.status_code == start.status_code == 422
        assert copy.json() == start.json()


async def test_copy_cli_checks_selected_fixture_and_baseline_availability(tmp_path):
    async with browser(tmp_path) as client:
        values = config(checks=["correctness"], custom_fixtures="/missing-fixtures.json")
        assert (await client.post("/api/config/cli", json={"config": values})).status_code == 422
        values["checks"] = ["access"]
        assert (await client.post("/api/config/cli", json={"config": values})).status_code == 200
        for endpoint in ("/api/config/cli", "/api/runs"):
            assert (await client.post(endpoint, json={"config": values,
                                                      "baseline_id": "missing"})).status_code == 404


async def test_download_config_returns_exact_saved_manifest_and_no_resolved_credentials(tmp_path, fake_runner):
    values = config(checks=["correctness"], test_options={"correctness": {"samples": 11}})
    values["targets"][0]["api_key_env"] = "LOCAL_MODEL_KEY"
    async with browser(tmp_path) as client:
        identifier = await start(client, values)
        detail = await finished(client, identifier)
        response = await client.get(f"/api/runs/{identifier}/config.json")
        assert response.status_code == 200
        assert response.json() == detail["report"]["manifest"]["config"]
        assert response.json()["targets"][0]["api_key_env"] == "LOCAL_MODEL_KEY"
        assert "attachment" in response.headers["content-disposition"]
        assert (await client.get("/api/runs/missing/config.json")).status_code == 404


async def test_config_validation_never_starts_traffic_and_preserves_sparse_overrides(
    tmp_path, monkeypatch,
):
    async def forbidden(*args, **kwargs):
        pytest.fail("Validating configuration must not start a runner")
    monkeypatch.setattr("giraffe.web.run_suite", forbidden)
    values = config(checks=["load"], limits={"latency_ms": 800}, test_options={

        "correctness": {"samples": 12},
    }, load_test={"patterns":{"rates":[1,3],"poisson":{"enabled":True}},"pass_criteria":{"max_completion_ms":None,"max_first_answer_ms":400}})
    values["targets"].append({"name": "other", "url": "http://localhost:8000/v1", "model": "b"})
    async with browser(tmp_path) as client:
        response = await client.post("/api/config/validate", json=values)
        assert response.status_code == 200, response.text
        saved = response.json()["config"]
        assert saved["checks"] == ["load"]
        assert saved["test_options"] == values["test_options"]
        assert saved["targets"][1]["name"] == "other"
        assert saved["load_test"]["patterns"]["poisson"]["enabled"]
        assert saved["load_test"]["pass_criteria"]["max_completion_ms"] is None
        assert saved["load_test"]["pass_criteria"]["max_first_answer_ms"] == 400
        assert (await client.get("/api/runs")).json()["runs"] == []
        for changes in ({"load_test": {"patterns":{"rates": [3, 1]}}},
                        {"test_options": {"correctness": {"sustained_seconds": 5}}}):
            rejected = await client.post("/api/config/validate", json=values | changes)
            assert rejected.status_code == 422
        empty = await client.post("/api/config/validate", json=values | {"checks": []})
        assert empty.status_code == 200 and empty.json()["config"]["checks"] == []
        assert (await client.get("/api/runs")).json()["runs"] == []


@pytest.mark.parametrize("checks", [[], ["load"]])
async def test_blank_model_draft_sync_and_export_keep_execution_strict(tmp_path, checks):
    async with browser(tmp_path) as client:
        values = (await client.get("/api/bootstrap")).json()["config"]
        values["load_test"]["patterns"]["rates"] = [1, 3]
        values["checks"] = checks
        values["load_test"]["pass_criteria"]["max_completion_ms"] = None
        values["test_options"] = {"correctness":{"limits":{"min_correctness":1}}}
        values["targets"].append({"name": "second", "url": "http://localhost:8000/v1", "model": ""})
        response = await client.post("/api/config/draft", json=values)
        assert response.status_code == 200, response.text
        saved = response.json()["config"]
        assert [t["model"] for t in saved["targets"]] == ["", ""]
        assert saved["load_test"]["patterns"]["rates"] == [1, 3]
        assert saved["checks"] == checks
        assert saved["test_options"] == values["test_options"]
        assert (await client.post("/api/config/draft", json=saved)).json()["config"] == saved
        for endpoint, body in (("/api/config/validate", saved), ("/api/config/cli", {"config": saved}),
                               ("/api/runs", {"config": saved})):
            assert (await client.post(endpoint, json=body)).status_code == 422
        for changes in ({"load_test": {"patterns":{"rates": [3, 1]}}}, {"checks": ["unknown"]},
                        {"test_options": {"correctness": {"sustained_seconds": 5}}}):
            assert (await client.post("/api/config/draft", json=saved | changes)).status_code == 422
        for target in saved["targets"]:
            target["model"] = "test-model"
        assert (await client.post("/api/config/validate", json=saved)).status_code == 200
        saved["checks"] = ["load"]
        assert (await client.post("/api/config/validate", json=saved)).status_code == 200
        assert (await client.post("/api/config/cli", json={"config": saved})).status_code == 200
        assert (await client.get("/api/runs")).json()["runs"] == []


async def test_workload_and_deployment_drafts_survive_sync_and_remain_opt_in(tmp_path, monkeypatch):
    seen = []

    async def capture(configuration, **kwargs):
        seen.append(configuration)
        return report(configuration)

    monkeypatch.setattr("giraffe.web.run_suite", capture)
    async with browser(tmp_path) as client:
        values = (await client.get("/api/bootstrap")).json()["config"]
        values.update(checks=["prefix"], prefix={"repeats": 7},
                      consistency={"repetitions": 8})
        values["targets"][0].update(
            deployment={"runtime": {"version": "custom-runtime"}, "discovery": "vllm"},
            metrics_profile="vllm-v1", metrics_api_key_env="METRICS_TOKEN")
        draft = await client.post("/api/config/draft", json=values)
        assert draft.status_code == 200, draft.text
        saved = draft.json()["config"]
        assert saved["checks"] == ["prefix"]
        assert saved["targets"][0]["model"] == ""
        assert saved["prefix"]["repeats"] == 7
        assert saved["targets"][0]["deployment"]["runtime"] == {"version": "custom-runtime"}
        assert saved["targets"][0]["metrics_api_key_env"] == "METRICS_TOKEN"
        assert (await client.post("/api/config/draft", json=saved)).json()["config"] == saved
        saved["checks"] = ["correctness"]
        saved["targets"][0]["model"] = "test-model"
        command = await client.post("/api/config/cli", json={"config": saved})
        assert command.status_code == 200, command.text
        assert '"repeats": 7' in command.json()["command"]
        identifier = await start(client, saved)
        await finished(client, identifier)
        assert seen[0].checks == ["correctness"]
        assert seen[0].prefix.repeats == 7
        assert seen[0].targets[0].deployment.runtime == {"version": "custom-runtime"}


@pytest.mark.parametrize(("probe_overrides", "target_overrides", "config_overrides", "expected_window"), [
    ({}, {"headers_env": {"x-route": "PREVIEW_ROUTE"}}, {}, 4096),
    ({}, {"headers_env": {"X-Route": "OTHER_ROUTE"}}, {}, 16384),
    ({}, {"headers_env": {"X-Route": "OTHER_ROUTE"}}, {"checks": ["load", "prefill"]}, 16384),
    ({"api_key_env": "PROBE_KEY", "headers_env": {"AUTHORIZATION": "PREVIEW_ROUTE"}},
     {"api_key_env": "OTHER_KEY", "headers_env": {"authorization": "PREVIEW_ROUTE"}}, {}, 4096),
    ({"api_key_env": "PROBE_KEY"}, {"api_key_env": "OTHER_KEY"}, {}, 16384),
    ({"api_key": "pasted-test-key"}, {}, {}, 16384),
    ({"proxy": "http://localhost:8888"}, {}, {}, 16384),
    ({"ca_bundle": "/tmp/probe-ca.pem"}, {}, {}, 16384),
    ({}, {"headers_env": {"X-Route": "OTHER_ROUTE"}}, {"checks": ["load"]}, 4096),
])
async def test_prefill_preview_only_reuses_context_window_from_same_route(
    tmp_path, monkeypatch, probe_overrides, target_overrides, config_overrides, expected_window,
):
    async def connect(body):
        return {
            "status": "connected", "model": body.model,
            "context_window": {"value": 4096, "source": "/v1/models"},
        }

    for name in ("PREVIEW_ROUTE", "OTHER_ROUTE", "PROBE_KEY", "OTHER_KEY"):
        monkeypatch.setenv(name, f"fixture-{name}")
    monkeypatch.setattr("giraffe.web.check_connection", connect)
    values = config(checks=["prefill"], prefill={"input_tokens": [8192]})
    target = values["targets"][0]
    target.update(headers_env={"X-Route": "PREVIEW_ROUTE"},
                  deployment={"serving": {"context_limit": 16384}})
    target.update(target_overrides)
    values.update(config_overrides)
    probe = {"url": target["url"], "model": target["model"],
             "headers_env": {"X-Route": "PREVIEW_ROUTE"}} | probe_overrides
    app = create_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://localhost:8787") as client:
        response = await client.post("/api/targets/test-connection", json=probe)
        assert response.status_code == 200, response.text
        response = await client.post("/api/config/preview", json=values)
        assert response.status_code == 200, response.text
    plan = response.json()["request_plan"]
    assert plan["context_windows"]["local"]["value"] == expected_window
    if "prefill" in values["checks"]:
        assert any("8,192-token prompts" in message for message in plan["warnings"]) == (expected_window == 4096)


@pytest.mark.parametrize(("checks", "expected_window"), [
    (["prefill"], None),
    (["load", "prefill"], None),
    (["load"], 4096),
])
async def test_browser_launch_does_not_reuse_context_window_across_prefill_routes(
    tmp_path, monkeypatch, checks, expected_window,
):
    seen = []

    async def connect(body):
        assert body.headers_env == {"X-Route": "PREVIEW_ROUTE"}
        return {
            "status": "connected",
            "model": body.model,
            "context_window": {"value": 4096, "source": "/v1/models"},
        }

    async def probe(configuration):
        assert configuration.targets[0].headers_env == {"X-Route": "RUN_ROUTE"}
        return {}

    def capture(configuration):
        seen.append(configuration._preflight_context_windows.get("local"))
        # The launch has resolved the window before validation. Stop before
        # storage and worker startup so the test has no real-time dependency.
        raise HTTPException(422, "Test stopped at plan validation")

    monkeypatch.setenv("PREVIEW_ROUTE", "preview-backend")
    monkeypatch.setenv("RUN_ROUTE", "run-backend")
    monkeypatch.setattr("giraffe.web.check_connection", connect)
    monkeypatch.setattr("giraffe.web.probe_context_windows", probe)
    monkeypatch.setattr("giraffe.web._validated_plan", capture)
    values = config(checks=checks, prefill={"input_tokens": [8192]})
    target = values["targets"][0]
    app = create_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://localhost:8787") as client:
        connection = await client.post("/api/targets/test-connection", json={
            "url": target["url"], "model": target["model"], "headers_env": {"X-Route": "PREVIEW_ROUTE"},
        })
        assert connection.status_code == 200, connection.text
        assert connection.json()["context_window"]["value"] == 4096
        target["headers_env"] = {"X-Route": "RUN_ROUTE"}
        response = await client.post("/api/runs", json={"config": values})
        assert response.status_code == 422
        assert response.json()["detail"] == "Test stopped at plan validation"
    assert len(seen) == 1
    assert (seen[0]["value"] if seen[0] else None) == expected_window


async def test_selected_checks_and_custom_settings_reach_runner_exactly(tmp_path, monkeypatch):
    seen = []

    async def capture(configuration, **kwargs):
        seen.append(configuration)
        return report(configuration)

    monkeypatch.setattr("giraffe.web.run_suite", capture)
    values = config(checks=["correctness"], test_options={"correctness": {"samples": 9},
                                                        "recovery": {"sustained_seconds": 2}})
    # Old flags must not silently re-enable explicitly deselected checks.
    values.update(structured_json=True, metrics=True)
    async with browser(tmp_path) as client:
        identifier = await start(client, values)
        detail = await finished(client, identifier)
        assert seen[0].checks == ["correctness"]
        assert seen[0].effective_check("correctness")["samples"] == 9
        assert seen[0].test_options["recovery"].sustained_seconds == 2
        assert detail["config"]["checks"] == ["correctness"]
        assert not detail["config"]["structured_json"]
        assert not detail["config"]["metrics"]


async def test_job_lifecycle_reads_retained_artifacts(tmp_path, fake_runner):
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await finished(client, identifier)
        assert detail["state"] == "completed"
        assert detail["report"]["requests_compact"]
        evidence = await client.get(f"/api/runs/{identifier}/requests/{detail['report']['requests'][0]['id']}")
        assert evidence.json()["output"] == ""
        assert detail["report"]["run_id"] == "suite-run-id"
        assert detail["report"]["manifest"]["invocation"] == {"source": "web_api", "argv": None}
        listing = (await client.get("/api/runs")).json()
        assert listing["active_run_id"] is None
        assert listing["runs"][0]["id"] == identifier
        assert listing["runs"][0]["overall"] == "pass"
        assert listing["runs"][0]["request_counts"]["sent"] == 1
        assert listing["runs"][0]["check_counts"]["pass"] == 1
        saved = await client.get(f"/api/runs/{identifier}/report.json")
        assert saved.status_code == 200
        assert "attachment" in saved.headers["content-disposition"]
        assert saved.json()["requests"][0] == evidence.json()
        assert {k: v for k, v in saved.json().items() if k != "requests"} == {
            k: v for k, v in detail["report"].items()
            if k not in {"requests", "request_counts", "requests_compact", "comparison_summary", "scenario_measurements", "finding"}}
        assert detail["report"]["finding"] == {"headline": "Selected acceptance checks passed", "detail": ""}
        assert "finding" not in saved.json()
        assert detail["report"]["comparison_summary"]["comparison_status"] == "absent"
        assert "comparison_summary" not in saved.json()
        html = await client.get(f"/api/runs/{identifier}/report.html")
        assert html.status_code == 200
        from tests.test_report_export import page_payload
        assert "private successful answer" not in json.dumps(page_payload(html.text))
        assert (await client.get(f"/api/runs/{identifier}/report.exe")).status_code == 404
    async with browser(tmp_path) as client:
        assert (await client.get(f"/api/runs/{identifier}")).json()["state"] == "completed"


async def test_one_active_run_progress_and_cancel_preserves_partial_report(tmp_path, monkeypatch):
    from giraffe import storage

    monkeypatch.setattr(storage, "process_identity", lambda pid: "web-owner-created")

    async def waiting(configuration, *, progress, stop_event):
        saved = json.loads(next(tmp_path.glob("*/.web.json")).read_text())
        assert saved["owner_pid"] == os.getpid()
        assert saved["owner_process_identity"] == "web-owner-created"
        for i in range(150):
            progress({"event": "request_completed", "completed": i, "scenario": "warm"})
        await stop_event.wait()
        return report(configuration, cancelled=True)
    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await detail_when(client, identifier, lambda value: value["progress"].get("completed") == 149)
        second = await client.post("/api/runs", json={"config": config()})
        assert second.status_code == 409
        assert detail["progress"]["completed"] == 149
        assert len(detail["events"]) == 100
        assert detail["report"] is None
        assert (await client.get("/api/bootstrap")).json()["active_run_id"] == identifier
        assert (await client.post(f"/api/runs/{identifier}/cancel", json={})).status_code == 200
        detail = await finished(client, identifier)
        assert detail["report"]["abort_reason"] == "cancelled by user"
        assert detail["report"]["overall"] == "inconclusive"
        # Repeated cancellation cannot mutate the completed report.
        assert (await client.post(f"/api/runs/{identifier}/cancel", json={})).json()["state"] == "completed"


async def test_cancel_still_stops_traffic_when_status_write_fails(tmp_path, monkeypatch):
    from giraffe.web import _write

    stopped = threading.Event()

    async def waiting(configuration, *, progress, stop_event):
        await stop_event.wait()
        stopped.set()
        return report(configuration, cancelled=True)

    def fail_stopping_write(path, value, **options):
        if value.get("state") == "stopping":
            raise OSError("disk full")
        return _write(path, value, **options)

    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        monkeypatch.setattr("giraffe.web._write", fail_stopping_write)
        response = await client.post(f"/api/runs/{identifier}/cancel", json={})
        assert response.status_code == 200
        assert response.json()["state"] == "stopping"
        assert await asyncio.to_thread(stopped.wait, 1)
        detail = await finished(client, identifier)
        assert detail["report"]["abort_reason"] == "cancelled by user"


async def test_final_state_remains_visible_when_status_write_fails(tmp_path, monkeypatch):
    release = threading.Event()

    async def waiting(configuration, *, progress, stop_event):
        await asyncio.to_thread(release.wait, 2)
        return report(configuration)

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        monkeypatch.setattr("giraffe.web._write", fail_write)
        release.set()
        detail = await finished(client, identifier)
        assert detail["state"] == "completed"
        assert detail["report"]["overall"] == "pass"
        assert "status could not be saved" in detail["error"]
        assert (await client.get("/api/runs")).json()["active_run_id"] is None


async def test_shutdown_cooperatively_saves_report(tmp_path, monkeypatch):
    async def waiting(configuration, *, progress, stop_event):
        await stop_event.wait()
        return report(configuration, cancelled=True)
    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
    saved = json.loads((tmp_path / identifier / "report.json").read_text())
    assert saved["abort_reason"] == "cancelled by user"
    assert json.loads((tmp_path / identifier / ".web.json").read_text())["state"] == "completed"


async def test_unexpected_failure_is_visible_without_exception_contents(tmp_path, monkeypatch):
    async def failing(*args, **kwargs):
        raise RuntimeError("secret-key-hidden")
    monkeypatch.setattr("giraffe.web.run_suite", failing)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await finished(client, identifier)
        assert detail["state"] == "error"
        assert "RuntimeError" in detail["error"]
        assert "secret-key" not in json.dumps(detail)
        assert (await client.get("/api/runs")).json()["active_run_id"] is None
        assert detail["report"] is None


async def test_shutdown_timeout_marks_interrupted(tmp_path, monkeypatch):
    async def waiting(*args, **kwargs):
        await asyncio.Event().wait()
    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    monkeypatch.setattr("giraffe.web._SHUTDOWN_SECONDS", 0.01)
    async with browser(tmp_path) as client:
        identifier = await start(client)
    assert json.loads((tmp_path / identifier / ".web.json").read_text())["state"] == "interrupted"


async def test_existing_cli_runs_and_interrupted_jobs_survive_restart(tmp_path):
    write_report(report(RunConfig.model_validate(config())), tmp_path / "from-cli")
    interrupted = tmp_path / "old-web"
    interrupted.mkdir()
    (interrupted / ".web.json").write_text(json.dumps({"id": "old-web", "state": "running", "config": config(),
                                                      "started_at": "2026-10-04T12:00:00Z"}))
    os.utime(interrupted / ".web.json", (1, 1))
    # A standalone baseline JSON is not a run directory.
    (tmp_path / "baseline.json").write_text("{}")
    async with browser(tmp_path) as client:
        rows = (await client.get("/api/runs")).json()["runs"]
        assert {row["id"] for row in rows} == {"from-cli", "old-web"}
        assert rows[0]["state"] == "interrupted"
        assert rows[1]["state"] == "completed"


async def test_baselines_are_explicit_named_copies_and_never_replaced_by_run(tmp_path, fake_runner):
    async with browser(tmp_path) as client:
        first = await start(client)
        await finished(client, first)
        assert (await client.get("/api/baselines")).json()["baselines"] == []
        response = await client.post("/api/baselines", json={"run_id": first, "name": "Before upgrade"})
        assert response.status_code == 201
        baseline = response.json()
        saved_path = tmp_path / ".baselines" / baseline["id"] / "report.json"
        original = saved_path.read_bytes()
        second = await start(client, baseline_id=baseline["id"])
        detail = await finished(client, second)
        assert detail["baseline_id"] == baseline["id"]
        assert detail["report"]["baseline"] is not None
        assert saved_path.read_bytes() == original
        assert (await client.post("/api/baselines", json={"run_id": second,
               "name": "Before upgrade"})).status_code == 409
        replaced = await client.post("/api/baselines", json={"run_id": second,
                                    "name": "Before upgrade", "replace": True})
        assert replaced.status_code == 201
        assert replaced.json()["id"] == baseline["id"]
        assert (await client.get("/api/baselines")).json()["baselines"][0]["run_id"] == second


async def test_unknown_baseline_rejected_before_any_run_starts(tmp_path, fake_runner):
    async with browser(tmp_path) as client:
        result = await client.post("/api/runs", json={"config": config(), "baseline_id": "unknown"})
        assert result.status_code == 404
        assert (await client.get("/api/runs")).json()["runs"] == []


async def test_invalid_configuration_and_custom_fixtures_preflight(tmp_path, fake_runner):
    async with browser(tmp_path) as client:
        invalid = config()
        invalid["targets"][0]["url"] = "https://secret-key@example.com"
        response = await client.post("/api/runs", json={"config": invalid})
        assert response.status_code == 422
        assert "secret-key" not in response.text
        missing = await client.post("/api/runs", json={"config": config(custom_fixtures="/missing")})
        assert missing.status_code == 422
        assert (await client.get("/api/runs")).json()["runs"] == []


async def test_disabled_correctness_does_not_load_custom_fixture_file(tmp_path, fake_runner):
    async with browser(tmp_path) as client:
        identifier = await start(client, config(checks=["access"], custom_fixtures="/missing"))
        detail = await finished(client, identifier)
        assert detail["state"] == "completed"
        assert detail["config"]["custom_fixtures"] == "/missing"


async def test_normal_run_never_runs_restart_config(tmp_path, fake_runner):
    values = config(restart_target="local")
    values["targets"][0]["restart_command"] = ["echo", "restart"]
    async with browser(tmp_path, defaults=values, allow_restart_command=True) as client:
        assert (await client.get("/api/bootstrap")).json()["config"]["restart_target"] is None
        response = await client.post("/api/runs", json={"config": values})
        assert response.status_code == 422
        response = await client.post("/api/runs", json={"config": values, "mode": "cold-start"})
        assert response.status_code == 422
        identifier = await start(client, values, mode="cold-start", restart_target="local")
        assert (await finished(client, identifier))["config"]["restart_target"] == "local"


async def test_cold_start_requires_matching_target_with_hook(tmp_path, fake_runner):
    async with browser(tmp_path, allow_restart_command=True) as client:
        response = await client.post("/api/runs", json={"config": config(), "mode": "cold-start",
                                                       "restart_target": "local"})
        assert response.status_code == 422
        values = config(restart_target="local")
        values["targets"].append({"name": "other", "url": "http://localhost:1234/v1",
                                  "model": "test", "restart_command": ["echo", "restart"]})
        response = await client.post("/api/runs", json={"config": values, "mode": "cold-start",
                                                       "restart_target": "other"})
        assert response.status_code == 422


async def test_mutations_require_json_and_same_origin(tmp_path, fake_runner):
    async with browser(tmp_path) as client:
        response = await client.post("/api/runs", content=json.dumps({"config": config()}))
        assert response.status_code == 415
        response = await client.post("/api/runs", json={"config": config()},
                                     headers={"Origin": "https://elsewhere.example"})
        assert response.status_code == 403
        malformed = await client.post("/api/runs", json={"config": config()},
                                      headers={"Origin": "http://["})
        assert malformed.status_code == 403
        response = await client.post("/api/runs", json={"config": config()},
                                     headers={"Sec-Fetch-Site": "cross-site"})
        assert response.status_code == 403
        response = await client.post("/api/runs", json={"config": config()},
                                     headers={"Origin": "http://localhost:8787"})
        assert response.status_code == 202
        await finished(client, response.json()["id"])


async def test_paths_and_symlinks_do_not_expose_unrelated_files(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    write_report(report(RunConfig.model_validate(config())), outside)
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "linked").symlink_to(outside, target_is_directory=True)
    (runs / "bad-artifact").mkdir()
    (runs / "bad-artifact" / "report.json").symlink_to(outside / "report.json")
    async with browser(runs) as client:
        assert (await client.get("/api/runs/linked")).status_code == 404
        assert (await client.get("/api/runs/linked/report.json")).status_code == 404
        assert (await client.get("/api/runs/bad-artifact/report.json")).status_code == 404
        assert (await client.get("/api/runs/%2E%2E%2Foutside")).status_code == 404
        assert all(row["id"] != "linked" for row in (await client.get("/api/runs")).json()["runs"])


async def test_real_api_to_runner_to_http_endpoint(tmp_path):
    with FakeEndpoint(first_token_delay=0.03, chunk_delay=0.03) as endpoint:
        values = config(checks=["access", "serving", "correctness"], concurrency=2,
                        samples=2, max_requests=30, max_duration_seconds=15)
        values["targets"][0]["url"] = endpoint.url
        async with browser(tmp_path) as client:
            identifier = await start(client, values)
            detail = await finished(client, identifier)
            assert detail["state"] == "completed"
            assert detail["report"]["overall"] == "pass"
            assert len(endpoint.requests) > 0
            assert len(detail["report"]["requests"]) == len(endpoint.requests)
            assert {check["id"] for check in detail["report"]["checks"]
                    if check["status"] != "skipped"} == {
                "access", "serving", "correctness"}


async def test_live_requests_and_phases_survive_activity_feed_truncation(tmp_path, monkeypatch):
    async def waiting(configuration, *, progress, stop_event):
        progress({"event": "scenario_started", "target": "local", "scenario": "warm",
                  "elapsed_seconds": 0})
        for slot in range(120):
            progress({"event": "request_started", "request_slot": slot, "budget_request_slot": slot, "target": "local",
                      "scenario": "warm", "fixture_id": f"fixture-{slot}"})
        for slot in reversed(range(120)):
            progress({"event": "request_completed", "request_slot": slot, "budget_request_slot": slot,
                      "request": {"id": f"request-{slot}", "status": "completed", "score": None}})
        progress({"event": "scenario_finished", "target": "local", "scenario": "warm",
                  "elapsed_seconds": 12})
        await stop_event.wait()
        return report(configuration, cancelled=True)

    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await detail_when(client, identifier,
                                  lambda value: len(value["phases"]) == 2)
        assert len(detail["events"]) == 100
        assert len(detail["live_requests"]) == 120
        assert [r["slot"] for r in detail["live_requests"]] == list(range(120))
        assert detail["live_requests"][0]["id"] == "request-0"
        assert [p["event"] for p in detail["phases"]] == ["scenario_started", "scenario_finished"]
        await client.post(f"/api/runs/{identifier}/cancel", json={})
        await finished(client, identifier)


async def test_startup_and_read_only_requests_leave_runs_directory_absent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = create_app()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://localhost:8787") as client:
            assert (await client.get("/")).status_code == 200
            assert (await client.get("/api/bootstrap")).status_code == 200
            assert (await client.get("/api/runs")).json()["runs"] == []
            assert (await client.get("/api/baselines")).json()["baselines"] == []
            assert (await client.get("/api/runs/missing")).status_code == 404
            assert (await client.post("/api/runs", json={})).status_code == 422
    assert not (tmp_path / "runs").exists()


async def test_first_run_and_baseline_create_only_their_required_directories(tmp_path, fake_runner):
    runs = tmp_path / "nested" / "custom-runs"
    async with browser(runs) as client:
        assert not runs.exists()
        identifier = await start(client)
        await finished(client, identifier)
        assert (runs / identifier / "report.json").is_file()
        assert not (runs / ".baselines").exists()
        assert (await client.get("/api/baselines")).json()["baselines"] == []
        assert not (runs / ".baselines").exists()
        response = await client.post("/api/baselines", json={"run_id": identifier, "name": "First"})
        assert response.status_code == 201
        baseline = response.json()
        assert (runs / ".baselines" / baseline["id"] / "report.json").is_file()
        assert (await client.get("/api/baselines")).json()["baselines"] == [baseline]


async def test_dropped_offer_count_in_live_judging_and_reopened_payload(tmp_path, monkeypatch):
    release = threading.Event()
    target = {"sent": 2, "budget_counted": 4, "budget_counted_unsent": 2,
              "budget_exempt": 0, "saved_observations": 2, "budget_exempt_by_reason": {}}
    counts = {**target, "available": True, "complete": True, "targets": {"local": target}}

    async def waiting(configuration, *, progress, stop_event):
        progress({"event": "offer_dropped", "budget_used": 4, "attempted": 2,
                  "completed": 2, "dropped_offers": 2, "request_counts": counts})
        progress({"event": "judging_started", "phase": "judging", "budget_used": 4,
                  "attempted": 2, "completed": 2, "dropped_offers": 2, "request_counts": counts})
        await asyncio.to_thread(release.wait, 2)
        return report(configuration)

    monkeypatch.setattr("giraffe.web.run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        detail = await detail_when(client, identifier,
                                  lambda value: value["progress"].get("phase") == "judging")
        assert detail["state"] == "running"
        assert detail["progress"]["phase"] == "judging"
        assert detail["progress"]["request_counts"] == counts
        assert all("request_counts" not in event for event in detail["events"])
        for value in [detail["progress"], *detail["events"]]:
            assert not {"budget_used", "sent", "budget_exempt", "attempted", "dropped_offers"} & value.keys()
        release.set()
        await finished(client, identifier)
    async with browser(tmp_path) as client:
        saved = (await client.get(f"/api/runs/{identifier}")).json()
        assert saved["state"] == "completed"
        # Terminal progress publishes the finalized report's validated counts.
        assert saved["progress"]["request_counts"] == saved["report"]["observations"]["request_counts"]
        assert not {"budget_used", "sent", "budget_exempt", "attempted", "dropped_offers"} & saved["progress"].keys()


def saved_comparison_fixture(root, name, *, latency=100):
    saved = report(RunConfig.model_validate(config(checks=['serving'], retention='all')))
    saved.run_id = name
    saved.requests = [saved.requests[0].model_copy(update={
        'id': f'{name}-{index}', 'elapsed_ms': latency, 'first_output_ms': latency / 2,
        'input_chars': 20, 'requested_max_tokens': 32, 'stream': True,
    }) for index in range(8)]
    write_report(saved, root / name)
    return saved


async def test_compare_completed_run_without_inference_preserves_evidence_and_baselines(tmp_path, monkeypatch):
    from giraffe.reporting import compare_baseline

    def no_inference(*args, **kwargs):
        pytest.fail('Post-run comparison must not call the inference runner')

    monkeypatch.setattr('giraffe.web.run_suite', no_inference)
    before = saved_comparison_fixture(tmp_path, 'before')
    after = saved_comparison_fixture(tmp_path, 'after', latency=200)
    saved_comparison_fixture(tmp_path, 'other', latency=200)
    original = json.loads((tmp_path / 'after/report.json').read_text())
    async with browser(tmp_path) as client:
        baseline = (await client.post('/api/baselines', json={'run_id': 'before', 'name': 'Before'})).json()
        snapshot = (await client.post('/api/baselines', json={'run_id': 'after', 'name': 'After snapshot'})).json()
        alternate = (await client.post('/api/baselines', json={'run_id': 'other', 'name': 'Other'})).json()
        baseline_files = {p: p.read_bytes() for p in (tmp_path / '.baselines').rglob('*.json')}
        response = await client.post('/api/runs/after/compare', json={'baseline_id': baseline['id']})
        assert response.status_code == 200, response.text
        detail = (await client.get('/api/runs/after')).json()
        expected = compare_baseline(after, before)
        assert detail['report']['baseline']['status'] == expected.baseline['status']
        assert detail['baseline_id'] == baseline['id']
        assert detail['report']['baseline']['saved_baseline_name'] == 'Before'
        disk = json.loads((tmp_path / 'after/report.json').read_text())
        for key in ('requests', 'inputs', 'manifest', 'started_at', 'finished_at'):
            assert disk[key] == original[key]
        assert [c for c in disk['checks'] if c['id'] != 'baseline'] == original['checks']
        assert all(p.read_bytes() == value for p, value in baseline_files.items())
        listed = (await client.get('/api/runs')).json()['runs']
        assert len(listed) == 3
        assert next(item for item in listed if item['id'] == 'after')['baseline_id'] == baseline['id']
        exported = (await client.get('/api/runs/after/report.json')).json()
        assert exported['baseline']['run_id'] == 'before'
        from tests.test_report_export import page_payload
        page = page_payload((await client.get('/api/runs/after/report.html')).text)
        assert page['detail']['report']['baseline']['run_id'] == 'before'
        assert page_payload((tmp_path / 'after/report.html').read_text())['detail']['baseline_id'] == baseline['id']
        # Replace only the comparison, not the measurements or a saved snapshot.
        response = await client.post('/api/runs/after/compare', json={'baseline_id': alternate['id']})
        assert response.status_code == 200
        disk = json.loads((tmp_path / 'after/report.json').read_text())
        assert disk['baseline']['run_id'] == 'other'
        assert len([c for c in disk['checks'] if c['id'] == 'baseline']) == 1
        assert disk['requests'] == original['requests']
        assert all(p.read_bytes() == value for p, value in baseline_files.items())
        listed = (await client.get('/api/runs')).json()['runs']
        assert next(item for item in listed if item['id'] == 'after')['baseline_id'] == alternate['id']
        assert (await client.post('/api/runs/after/compare', json={'baseline_id': snapshot['id']})).status_code == 422
    # A new app instance reads the persisted reference, without depending on memory.
    async with browser(tmp_path) as client:
        detail = (await client.get('/api/runs/after')).json()
        assert detail['baseline_id'] == alternate['id']
        assert detail['report']['baseline']['saved_baseline_name'] == 'Other'
        listed = (await client.get('/api/runs')).json()['runs']
        assert next(item for item in listed if item['id'] == 'after')['baseline_id'] == alternate['id']


@pytest.mark.parametrize('baseline_digest', ['match', 'missing', 'invalid', 'different'])
async def test_saved_run_compare_reports_unknown_fixture_identity_for_missing_digest(tmp_path, baseline_digest):
    saved_comparison_fixture(tmp_path, 'before')
    saved_comparison_fixture(tmp_path, 'after')
    for name in ('before', 'after'):
        run_path = tmp_path / name / 'report.json'
        run = json.loads(run_path.read_text())
        run['manifest']['fixture_pack'] = {'version': '1', 'custom': None, 'workload_fixture_sha256': 'a' * 64}
        run_path.write_text(json.dumps(run))
    path = tmp_path / 'before/report.json'
    saved = json.loads(path.read_text())
    pack = saved['manifest']['fixture_pack']
    if baseline_digest == 'missing':
        del pack['workload_fixture_sha256']
    elif baseline_digest == 'invalid':
        pack['workload_fixture_sha256'] = 'not-a-digest'
    elif baseline_digest == 'different':
        pack['workload_fixture_sha256'] = 'f' * 64
    path.write_text(json.dumps(saved))
    async with browser(tmp_path) as client:
        baseline = (await client.post('/api/baselines', json={'run_id': 'before', 'name': 'Before'})).json()
        response = await client.post('/api/runs/after/compare', json={'baseline_id': baseline['id']})
        assert response.status_code == 200, response.text
        exported = (await client.get('/api/runs/after/report.json')).json()['baseline']
    target, = exported['targets']
    details = [detail for detail in target['reason_details'] if detail['code'].startswith('fixture_pack')]
    if baseline_digest == 'match':
        assert details == [] and 'Fixture pack identity differs.' not in target['reasons']
        return
    assert 'Fixture pack identity differs.' in target['reasons']
    expected = ({'code': 'fixture_pack_differs', 'text': 'Fixture pack identity differs.'} if baseline_digest == 'different'
                else {'code': 'fixture_pack_unknown', 'text': 'Fixture pack identity differs.', 'side': 'baseline'})
    assert details == [expected]
    assert exported['comparability'] == ('not_comparable' if baseline_digest == 'different' else target['comparability'])


async def test_post_run_comparison_rejects_unavailable_runs_references_and_write_failures(tmp_path, monkeypatch):
    saved_comparison_fixture(tmp_path, 'before')
    saved_comparison_fixture(tmp_path, 'after')
    original = (tmp_path / 'after/report.json').read_bytes()
    async with browser(tmp_path) as client:
        baseline = (await client.post('/api/baselines', json={'run_id': 'before', 'name': 'Before'})).json()
        assert (await client.post('/api/runs/after/compare', json={'baseline_id': 'unknown'})).status_code == 404
        assert (await client.post('/api/runs/missing/compare', json={'baseline_id': baseline['id']})).status_code == 404
        for state in ('running', 'queued', 'stopping', 'error', 'cancelled'):
            (tmp_path / 'after/.web.json').write_text(json.dumps({'state': state}))
            assert (await client.post('/api/runs/after/compare', json={'baseline_id': baseline['id']})).status_code == 409
        (tmp_path / 'after/.web.json').write_text('{}')
        def fail_write(*args, **kwargs):
            raise OSError('disk full')
        monkeypatch.setattr('giraffe.web.write_comparison_report', fail_write)
        assert (await client.post('/api/runs/after/compare', json={'baseline_id': baseline['id']})).status_code == 507
        assert (tmp_path / 'after/report.json').read_bytes() == original


async def test_post_run_comparison_storage_limit_does_not_trim_existing_evidence(tmp_path):
    saved_comparison_fixture(tmp_path, 'before')
    saved_comparison_fixture(tmp_path, 'after')
    original = (tmp_path / 'after/report.json').read_bytes()
    async with browser(tmp_path, max_run_storage=1) as client:
        baseline = (await client.post('/api/baselines', json={'run_id': 'before', 'name': 'Before'})).json()
        response = await client.post('/api/runs/after/compare', json={'baseline_id': baseline['id']})
        assert response.status_code == 507
        assert (tmp_path / 'after/report.json').read_bytes() == original


async def test_post_run_comparison_html_failure_keeps_saved_json(tmp_path, monkeypatch):
    saved_comparison_fixture(tmp_path, 'before')
    saved_comparison_fixture(tmp_path, 'after')
    replace = Path.replace

    def fail_html(self, target):
        if Path(target).name == 'report.html':
            raise PermissionError(13, 'Cannot write HTML')
        return replace(self, target)

    async with browser(tmp_path) as client:
        baseline = (await client.post('/api/baselines', json={'run_id': 'before', 'name': 'Before'})).json()
        monkeypatch.setattr(Path, 'replace', fail_html)
        response = await client.post('/api/runs/after/compare', json={'baseline_id': baseline['id']})
        assert response.status_code == 200
        warning = 'HTML report could not be saved: permission denied; report.json is complete'
        assert response.json()['warning'] == warning
        # Recorded with the run, like every other report.html writer's warning.
        assert warning in json.loads((tmp_path / 'after/.web.json').read_text())['error']
        assert json.loads((tmp_path / 'after/report.json').read_text())['baseline']['saved_baseline_id'] == baseline['id']
        assert not (tmp_path / 'after/report.html').exists()
        assert (await client.get('/api/runs/after')).json()['baseline_id'] == baseline['id']


@pytest.mark.parametrize('explicit', [False, True])
async def test_bootstrap_round_trip_keeps_serial_correctness_intent(tmp_path, monkeypatch, explicit):
    from tests.test_check_intent_overlap import StreamEndpoint

    StreamEndpoint(monkeypatch, serial=True)
    async with browser(tmp_path) as client:
        values = (await client.get('/api/bootstrap')).json()['config']
        values['targets'][0].update(url='http://stream.test/v1', model='fake-model')
        if explicit:
            values['default_concurrency'] = 4
        for attempt in range(2):
            response = await client.post('/api/runs', json={'config': values})
            assert response.status_code == 202, response.text
            detail = await finished(client, response.json()['id'])
            result = next(check for check in detail['report']['checks'] if check['id'] == 'correctness')
            assert result['status'] == ('inconclusive' if explicit else 'pass')
            assert detail['report']['overall'] == ('inconclusive' if explicit else 'pass')
            assert result['metrics']['evidenced_overlap'] < 2
            if explicit:
                assert 'server concurrency is unverified' in result['summary'].lower()
            else:
                assert result['caveat']['label'] == 'Concurrency not tested'
            values = detail['report']['manifest']['config']


@pytest.mark.parametrize('entry', ['draft', 'launcher'])
async def test_ui_config_without_parallelism_keeps_correctness_serial(tmp_path, monkeypatch, entry):
    from giraffe.models import RunConfig
    from tests.test_check_intent_overlap import StreamEndpoint

    StreamEndpoint(monkeypatch, serial=True)
    values = {'targets': [{'name': 'local', 'url': 'http://stream.test/v1', 'model': 'fake-model'}],
              'checks': ['correctness']}
    defaults = RunConfig.model_validate(values).model_dump(mode='json') if entry == 'launcher' else None
    async with browser(tmp_path, defaults=defaults) as client:
        response = (await client.get('/api/bootstrap') if entry == 'launcher' else
                    await client.post('/api/config/draft', json=values))
        assert response.status_code == 200, response.text
        normalized = response.json()['config']
        assert not RunConfig.model_validate(normalized).parallelism_requested('correctness')
        response = await client.post('/api/runs', json={'config': normalized})
        assert response.status_code == 202, response.text
        detail = await finished(client, response.json()['id'])
        result = next(check for check in detail['report']['checks'] if check['id'] == 'correctness')
        assert result['status'] == 'pass'
        assert result['metrics']['evidenced_overlap'] < 2


def test_live_budget_slots_exclude_exempt_requests():
    from collections import OrderedDict
    from giraffe.web import _track_live_request

    job = {"requests": OrderedDict(), "live_request_count": 0,
           "live_request_summary": {"through_slot": None, "evicted": 0, "statuses": {}},
           "evicted_running": set()}
    _track_live_request(job, {"event": "request_started", "request_slot": 0, "budget_request_slot": 0,
                             "request_budget_exempt": True, "scenario": "readiness"}, 2)
    for slot in (1, 2):
        _track_live_request(job, {"event": "request_started", "request_slot": slot, "budget_request_slot": slot - 1,
                                 "request_budget_exempt": False, "budget_exempt": 1}, 2)
    _track_live_request(job, {"event": "request_completed", "request_slot": 0, "budget_request_slot": 0,
                             "request_budget_exempt": True,
                             "request": {"id": "probe", "status": "completed"}}, 2)
    for slot in (2, 1):
        _track_live_request(job, {"event": "request_completed", "request_slot": slot, "budget_request_slot": slot - 1,
                                 "request_budget_exempt": False, "budget_exempt": 1,
                                 "request": {"id": str(slot), "status": "completed"}}, 2)
    assert list(job["requests"]) == [0, 1]
    assert [request["id"] for request in job["requests"].values()] == ["1", "2"]
    assert job["live_request_count"] == 2


def test_live_budget_slots_survive_out_of_order_exempt_journal_completion():
    from collections import OrderedDict
    from giraffe.web import _track_live_request

    job = {"requests": OrderedDict(), "live_request_count": 0,
           "live_request_summary": {"through_slot": None, "evicted": 0, "statuses": {}},
           "evicted_running": set()}
    for raw_slot, budget_slot, exempt in [(2, 1, False), (1, 0, False), (0, None, True)]:
        _track_live_request(job, {"event": "request_completed", "request_slot": raw_slot,
                                 "budget_request_slot": budget_slot,
                                 "request_budget_exempt": exempt, "budget_exempt": 1,
                                 "request": {"id": str(raw_slot), "status": "completed"}}, 2)
    assert list(job["requests"]) == [0, 1]
    assert [request["id"] for request in job["requests"].values()] == ["1", "2"]
    assert job["live_request_count"] == 2


def test_live_mosaic_requires_explicit_budget_slot():
    from collections import OrderedDict
    from giraffe.web import _track_live_request

    job = {"requests": OrderedDict(), "live_request_count": 0,
           "live_request_summary": {"through_slot": None, "evicted": 0, "statuses": {}},
           "evicted_running": set()}
    _track_live_request(job, {"event": "request_started", "request_slot": 0}, 1)
    assert not job["requests"]
    assert job["live_request_count"] == 0


def test_web_progress_does_not_use_flat_or_unvalidated_request_counts():
    from giraffe.run_wire import public_progress
    event = {"event": "request_completed", "budget_used": 4, "sent": 3,
             "budget_exempt": 1, "attempted": 4, "dropped_offers": 1,
             "request_counts": {"sent": 3}, "request": {"sent": False, "status": "failed"}}
    assert public_progress(event) == {
        "event": "request_completed", "request": {"sent": False, "status": "failed"}}


def test_compact_api_report_keeps_explicit_unsent_record():
    from giraffe.run_wire import api_report
    saved = report(RunConfig.model_validate(config()))
    saved.requests[0].sent = False
    assert api_report(saved)["requests"][0]["sent"] is False


async def test_public_request_evidence_excludes_private_prefill_build(tmp_path):
    from giraffe.models import PrefillBuildEvidence
    from giraffe.report_export import export_payload
    from giraffe.report_stream import load_request

    build = PrefillBuildEvidence.from_fingerprint("b13304-123456789")
    saved = report(RunConfig.model_validate(config(checks=["prefill"])))
    payload = saved.model_dump(mode="json")
    row = payload["requests"][0]
    row.update(check_ids=["prefill"], http_status=200, prefill_build_sha256=build.binding_sha256,
               prefill_build=build.model_dump(),
               prefill={"source": "llamacpp.timings", "scope": "per_request",
                        "duration_ms": 100.0, "processed_tokens": 1024, "cached_tokens": 0})
    run_dir = tmp_path / "prefill-run"
    run_dir.mkdir()
    path = run_dir / "report.json"
    path.write_text(json.dumps(payload))

    restored = load_request(path, row["id"])
    assert restored.prefill_build == build
    assert restored.prefill_build_sha256 == build.binding_sha256
    portable = export_payload(RunReport.model_validate(payload), run_dir, source_sha256="a" * 64)
    assert portable["requests"][row["id"]]["prefill"] == row["prefill"]
    portable_json = json.dumps(portable)
    app = create_app(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://localhost:8787") as client:
        response = await client.get(f"/api/runs/prefill-run/requests/{row['id']}")
    assert response.status_code == 200, response.text
    assert response.json()["prefill"] == row["prefill"]
    for text in (response.text, portable_json):
        assert "prefill_build" not in text
        assert "b13304-123456789" not in text
        assert build.commit_sha256 not in text
        assert build.binding_sha256 not in text


async def test_older_saved_report_preserves_unknown_sent_across_api_detail_download_and_mosaic(tmp_path):
    from giraffe.storage import write_metadata
    from tests.test_ux_results import run_render_checks

    configuration = RunConfig.model_validate(config())
    saved = report(configuration)
    base = saved.requests[0].model_dump(mode="json")
    base.pop("sent", None)
    legacy_row = {**base, "id": "legacy-200", "status": "completed", "valid": True, "http_status": 200}
    sent_row = {**base, "id": "explicit-sent", "status": "completed", "valid": True, "http_status": 200, "sent": True}
    unsent_row = {**base, "id": "explicit-unsent", "status": "failed", "valid": False, "http_status": None, "sent": False}

    run_dir = tmp_path / "older-run"
    run_dir.mkdir()
    payload = saved.model_dump(mode="json")
    payload["requests"] = [legacy_row, sent_row, unsent_row]
    payload["observations"].pop("request_counts", None)
    (run_dir / "report.json").write_text(json.dumps(payload))
    write_metadata(run_dir, {
        "id": "older-run", "state": "completed", "started_at": saved.started_at,
        "finished_at": saved.finished_at, "config": configuration.model_dump(mode="json"),
        "targets": [{"name": "local", "model": "tiny", "url": "http://localhost/v1"}],
    })

    async with browser(tmp_path) as client:
        detail = (await client.get("/api/runs/older-run")).json()
        compact = {row["id"]: row for row in detail["report"]["requests"]}
        assert "sent" not in compact["legacy-200"]
        assert "sent" not in compact["explicit-sent"]
        assert compact["explicit-unsent"]["sent"] is False

        legacy_detail = (await client.get("/api/runs/older-run/requests/legacy-200")).json()
        sent_detail = (await client.get("/api/runs/older-run/requests/explicit-sent")).json()
        unsent_detail = (await client.get("/api/runs/older-run/requests/explicit-unsent")).json()
        assert "sent" not in legacy_detail
        assert sent_detail["sent"] is True
        assert unsent_detail["sent"] is False

        downloaded = (await client.get("/api/runs/older-run/report.json")).json()
        by_id = {row["id"]: row for row in downloaded["requests"]}
        assert "sent" not in by_id["legacy-200"]
        assert by_id["explicit-sent"]["sent"] is True
        assert by_id["explicit-unsent"]["sent"] is False

        # The downloaded page embeds the same compact rows: unknown stays absent, never false.
        from tests.test_report_export import page_payload
        page = page_payload((await client.get("/api/runs/older-run/report.html")).text)
        embedded = {row["id"]: row for row in page["detail"]["report"]["requests"]}
        assert "sent" not in embedded["legacy-200"]
        assert embedded["explicit-unsent"]["sent"] is False


    run_render_checks(
        "state.detail=" + json.dumps(detail) + ";renderDetail();"
        "const legacy=$('.request-mosaic [data-request=\"legacy-200\"]');"
        "const sent=$('.request-mosaic [data-request=\"explicit-sent\"]');"
        "const unsent=$('.request-mosaic [data-request=\"explicit-unsent\"]');"
        "assert(legacy&&sent&&unsent);"
        "assert.doesNotMatch(legacy.getAttribute('aria-label'),/not sent/);"
        "assert.doesNotMatch(sent.getAttribute('aria-label'),/not sent/);"
        "assert.match(unsent.getAttribute('aria-label'),/not sent/);",
        dom=True,
    )


async def test_journal_replay_preserves_unknown_sent_without_fabricating_false(tmp_path):
    from datetime import datetime, timezone
    import socket
    from giraffe.storage import write_metadata

    configuration = RunConfig.model_validate(config(max_requests=4))
    saved = report(configuration)
    base = saved.requests[0].model_dump(mode="json")
    base.pop("sent", None)
    run_dir = tmp_path / "replay-unknown-sent"
    now = datetime.now(timezone.utc).isoformat()
    write_metadata(run_dir, {
        "id": "replay-unknown-sent", "state": "running", "started_at": now,
        "heartbeat_at": now, "owner_pid": os.getpid(), "owner_host": socket.gethostname(),
        "config": configuration.model_dump(mode="json"),
        "targets": [{"name": "local", "model": "tiny", "url": "http://localhost/v1"}],
    })
    lines = [
        {"type": "header", "schema_version": "8", "manifest": {"config": configuration.model_dump(mode="json")}},
        {"type": "record", "budget_request_slot": 0, "record": {**base, "id": "legacy-journal"}},
        {"type": "record", "budget_request_slot": 1, "sent": None, "record": {**base, "id": "null-journal", "sent": None}},
        {"type": "record", "budget_request_slot": 2, "sent": False, "record": {**base, "id": "unsent-journal", "status": "failed", "valid": False, "sent": False}},
    ]
    (run_dir / "evidence.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    async with browser(tmp_path) as client:
        detail = (await client.get("/api/runs/replay-unknown-sent")).json()
    by_id = {row["id"]: row for row in detail["live_requests"]}
    assert "sent" not in by_id["legacy-journal"]
    assert "sent" not in by_id["null-journal"]
    assert by_id["unsent-journal"]["sent"] is False


async def test_web_counts_validate_once_at_ingest_and_not_on_polls(tmp_path, monkeypatch):
    from giraffe import run_wire, web
    ready = threading.Event()
    calls = []
    original = run_wire.known_request_counts
    target = {"sent": 1, "budget_counted": 1, "budget_counted_unsent": 0,
              "budget_exempt": 0, "saved_observations": 0, "budget_exempt_by_reason": {}}
    counts = {**target, "available": True, "complete": True, "targets": {"local": target}}

    def counting(value):
        calls.append(value)
        return original(value)

    async def waiting(configuration, *, progress, stop_event):
        progress({"event": "request_started", "budget_request_slot": 0, "request_counts": counts})
        progress({"event": "progress", "elapsed_seconds": 1})
        progress({"event": "scenario_started", "scenario": "next"})
        progress({"event": "progress", "request_counts": {"available": False}})
        progress({"event": "progress", "request_counts": {
            "available": False, "complete": False, "saved_observations": 0}})
        ready.set()
        await stop_event.wait()
        return report(configuration, cancelled=True)

    monkeypatch.setattr(run_wire, "known_request_counts", counting)
    monkeypatch.setattr(web, "known_request_counts", counting)
    monkeypatch.setattr(web, "run_suite", waiting)
    async with browser(tmp_path) as client:
        identifier = await start(client)
        assert await asyncio.to_thread(ready.wait, 2)
        for _ in range(3):
            detail = (await client.get(f"/api/runs/{identifier}")).json()
            assert detail["progress"]["request_counts"] == counts
            assert all("request_counts" not in event for event in detail["events"])
        delta = (await client.get(f"/api/runs/{identifier}/events?after=0")).json()
        assert delta["progress"]["request_counts"] == counts
        assert all("request_counts" not in event for event in delta["events"])
        assert sum(value is counts for value in calls) == 1
        # The stored normalised copy is not validated again either.
        assert sum(value == counts for value in calls) == 1
        from tests.test_ux_results import run_render_checks

        detail["request_plan"] = {"planned_total": 2}
        run_render_checks("state.detail=" + json.dumps(detail) + ";renderDetail();"
                          "assert.match($('.live-progress').textContent,/1 of ~2 planned requests/);"
                          "assert.doesNotMatch($('.live-progress').textContent,/counts unavailable/);", dom=True)
        await client.post(f"/api/runs/{identifier}/cancel", json={})
        stopped = (await client.get(f"/api/runs/{identifier}/events?after=0")).json()
        assert stopped["progress"]["request_counts"] == counts


async def test_out_of_range_slot_is_rejected_and_logged_once_in_live_and_delta(tmp_path, monkeypatch, caplog):
    from giraffe import web
    ready = threading.Event()

    async def waiting(configuration, *, progress, stop_event):
        for _ in range(2):
            progress({"event": "request_completed", "budget_request_slot": 2,
                      "request": {"id": "invalid", "status": "failed", "sent": False}})
        ready.set()
        await stop_event.wait()
        return report(configuration, cancelled=True)

    monkeypatch.setattr(web, "run_suite", waiting)
    async with browser(tmp_path) as client:
        response = await client.post('/api/runs', json={"config": config(max_requests=2)})
        identifier = response.json()["id"]
        assert await asyncio.to_thread(ready.wait, 2)
        detail = (await client.get(f"/api/runs/{identifier}")).json()
        assert detail["live_requests"] == []
        for _ in range(2):
            delta = (await client.get(f"/api/runs/{identifier}/events?after=0")).json()
            assert delta["records"] == []
        messages = [record.message for record in caplog.records if "slot invariant" in record.message]
        assert sum("(live)" in message for message in messages) == 1
        assert sum("(delta)" in message for message in messages) == 1
        await client.post(f"/api/runs/{identifier}/cancel", json={})
