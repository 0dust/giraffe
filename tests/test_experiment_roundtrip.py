"""Exercise the paired experiment CLI over saved reports from the scored recipe."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from giraffe.cli import main
from tests.sim_endpoint import SimEndpoint, is_completion
from tests.virtual_clock import run_virtual


@pytest.fixture
def save_recipe_report(monkeypatch, tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    pack = examples.parent / "docs" / "experiments" / "support-pack.json"
    cases = json.loads(pack.read_text())["cases"]
    answers = {
        case["messages"][0]["content"]: (
            json.dumps(case["expected"], separators=(",", ":"))
            if case["scorer"] == "json" else case["expected"]
        )
        for case in cases
    }

    class SupportEndpoint(SimEndpoint):
        @staticmethod
        def _answer(prompt):
            return answers.get(prompt, SimEndpoint._answer(prompt))

    def simulated_run(coroutine):
        with monkeypatch.context() as loop_patch:
            return run_virtual(loop_patch, coroutine, exporter=True)

    monkeypatch.chdir(tmp_path)

    def save(name, arm, configure=None, *, skip_preflight=False, real_clock=False):
        chunk_delay = .005 if arm == "off" else .020
        with SupportEndpoint(first_token_delay=.010, chunk_delay=chunk_delay) as endpoint:
            config = yaml.safe_load((examples / f"experiments-speculation-{arm}.yaml").read_text())
            target = config["targets"][0]
            target.update(url=endpoint.url, model="fake-model",
                          metrics_url=endpoint.url.removesuffix("/v1") + "/metrics")
            target["deployment"]["launch_command"][2] = "fake-model"
            if configure is not None:
                configure(config)
            config_path = tmp_path / f"{name}.yaml"
            config_path.write_text(yaml.safe_dump(config))
            options = ["--skip-preflight"] if skip_preflight else []
            with monkeypatch.context() as run_patch:
                if not real_clock:
                    run_patch.setattr(asyncio, "run", simulated_run)
                assert main(["run", *options, "--config", str(config_path), "--request-pack", str(pack),
                             "--output", name, "--no-html", "--quiet"]) == 0
            assert (tmp_path / name / "report.json").is_file()
    return save


def test_scored_recipe_compares_saved_aa_ab_and_ba_reports(save_recipe_report, capsys):
    for name, arm in (
        ("aa-a", "off"), ("aa-b", "off"),
        ("ab-a", "off"), ("ab-b", "on"),
        ("ba-b", "on"), ("ba-a", "off"),
    ):
        save_recipe_report(name, arm)
    capsys.readouterr()

    arguments = ["experiment", "--target", "vllm", "--point",
                 "load_primary_combinations_short_short_constant_r2",
                 "--pair", "AB", "aa-a", "aa-b",
                 "--pair", "AB", "ab-a", "ab-b/report.json",
                 "--pair", "BA", "ba-a", "ba-b"]
    assert main([*arguments, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["summary"]["matched"] == 3
    assert result["summary"]["invalid"] == 0
    assert result["summary"]["orders"]["BA"]["matched"] == 1
    pairs = result["pairs"]
    assert [pair["order"] for pair in pairs] == ["AB", "AB", "BA"]
    assert len({pair[side]["run_id"] for pair in pairs for side in ("a", "b")}) == 6
    for pair in pairs:
        assert pair["status"] == "matched"
        assert pair["baseline"]["status"] == "pass"
        for side in ("a", "b"):
            observation = pair[side]["observation"]
            counts = observation["counts"]
            assert counts["scheduled"] == counts["sent"] == counts["completed"] == 60
            assert counts["valid"] == counts["scored"] == counts["correct"] == 60
            assert observation["goodput"]["value"] == pytest.approx(2)
            assert observation["generation"]["count"] == 60
            assert observation["coverage"]["generation_timing_qualified"] is True
        assert any("Matching workloads" in warning for warning in pair["warnings"])
        assert pair["deltas"]["correct_work_per_second"] == pytest.approx(0)
    assert pairs[0]["deltas"]["completion_p50_ms"] == pytest.approx(0)
    assert pairs[0]["deltas"]["generation_p50_tokens_per_second"] == pytest.approx(0)
    assert pairs[0]["deployment_differences"]["launch_comparison"]["settings"] == []
    for pair in pairs[1:]:
        # The median reply has 10 chunks. Delays of 5 and 20 ms give 200 and 50 tokens/s.
        assert pair["deltas"]["completion_p50_ms"] == pytest.approx(-150)
        assert pair["deltas"]["generation_p50_tokens_per_second"] == pytest.approx(-150)
        settings = pair["deployment_differences"]["launch_comparison"]["settings"]
        assert [(item["flag"], item["change"], item["intended"]) for item in settings] == [
            ("--speculative-config", "added", True)]

    assert main(arguments) == 0
    rendered = capsys.readouterr().out
    assert "3 attempted, 3 matched, 0 invalid" in rendered
    assert "Pair 3 (B then A): matched" in rendered
    assert "Correct, timely answers/s: 2 (measured, 60 correct answers met the limits)" in rendered
    assert "Launch setting --speculative-config" in rendered
    assert "Generation pace (tokens/s)" in rendered


@pytest.mark.parametrize("overlapping", [False, True])
def test_scored_recipe_rejects_changed_same_endpoint_traffic(save_recipe_report, capsys, overlapping):
    def shorten(config):
        config["overlap_models"] = overlapping
        config["load_test"]["schedule"]["duration_seconds"] = 3
        config["load_test"]["pass_criteria"]["min_valid_responses"] = 4

    def add_peer(config):
        shorten(config)
        # In serial mode this peer finishes before the selected target starts.
        config["targets"].insert(0, {**config["targets"][0], "name": "peer"})

    save_recipe_report("a", "off", shorten)
    save_recipe_report("b", "off", add_peer)
    capsys.readouterr()

    assert main(["experiment", "--target", "vllm", "--point",
                 "load_primary_combinations_short_short_constant_r2",
                 "--pair", "AB", "a", "b", "--json"]) == 0
    pair, = json.loads(capsys.readouterr().out)["pairs"]
    assert pair["status"] == "invalid"
    assert pair["deltas"] is None
    assert pair["reasons"] == [
        "Traffic at the selected endpoint differs before or during the Load window."
    ]
    assert pair["a"]["observation"]["counts"]["sent"] == pair["b"]["observation"]["counts"]["sent"] == 6


@pytest.mark.parametrize(("case", "reason"), [
    ("skip", "preflight"),
    ("later-peer", "preflight"),
    ("serial-order", "traffic"),
    ("peer-version", "traffic"),
    ("same-preparation", None),
])
def test_scored_recipe_checks_endpoint_preparation(save_recipe_report, capsys, monkeypatch, case, reason):
    # Route versioned URLs to the simulator without changing the request sent by the client.
    monkeypatch.setattr("tests.sim_endpoint.is_completion",
                        lambda method, path: is_completion(method, path.partition("?")[0]))

    def configure(config, changed):
        config["load_test"]["schedule"]["duration_seconds"] = 3
        config["load_test"]["pass_criteria"]["min_valid_responses"] = 4
        targets = config["targets"]
        selected, = targets
        if case == "later-peer" and changed:
            # Its workload starts too late to matter. Its preflight precedes every workload.
            targets.append(dict(selected, name="later", model="later"))
        elif case == "serial-order":
            order = ("alpha", "beta") if changed else ("beta", "alpha")
            targets[:0] = [dict(selected, name=name, model=name) for name in order]
        elif case in ("peer-version", "same-preparation"):
            version = "2025-01-01-preview" if changed and case == "peer-version" else "2024-02-01"
            targets.insert(0, dict(selected, name="peer", url=selected["url"] + "?api-version=" + version))

    # Isolate serial ordering and peer URLs from preflight differences.
    skip = case not in ("skip", "later-peer")
    save_recipe_report("a", "off", lambda c: configure(c, False), skip_preflight=skip)
    save_recipe_report("b", "on", lambda c: configure(c, True), skip_preflight=skip or case == "skip")
    capsys.readouterr()
    assert main(["experiment", "--target", "vllm", "--point",
                 "load_primary_combinations_short_short_constant_r2",
                 "--pair", "AB", "a", "b", "--json"]) == 0
    pair, = json.loads(capsys.readouterr().out)["pairs"]
    if reason is None:
        assert pair["status"] == "matched", pair["reasons"]
        assert pair["deltas"]["completion_p50_ms"] == pytest.approx(-150)
    else:
        assert pair["status"] == "invalid", pair["deltas"]
        assert any(reason in issue.lower() for issue in pair["reasons"])
        assert pair["deltas"] is pair["group_deltas"] is pair["repeatability"] is None
        assert "api-version" not in json.dumps(pair)


@pytest.mark.realtime(reason="The virtual clock hides elapsed setup time in the probe's remaining timeout.")
def test_scored_recipe_matches_repeated_runs_on_real_clock(save_recipe_report, capsys):
    def shorten(config):
        config["load_test"]["schedule"]["duration_seconds"] = 3
        config["load_test"]["pass_criteria"]["min_valid_responses"] = 4

    for name in ("a", "b"):
        save_recipe_report(name, "off", shorten, real_clock=True)
        report = json.loads(Path(name, "report.json").read_text())
        probe = next(r for r in report["requests"] if r["scenario"] == "performance_evidence_probe")
        assert 0 < probe["request_timeout_seconds"] <= report["manifest"]["config"]["request_timeout_seconds"]
    capsys.readouterr()
    assert main(["experiment", "--target", "vllm", "--point",
                 "load_primary_combinations_short_short_constant_r2",
                 "--pair", "AB", "a", "b", "--json"]) == 0
    pair, = json.loads(capsys.readouterr().out)["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["deltas"]["completed_requests_per_second"] is not None


def test_adjacent_rate_windows_match_across_roundoff(save_recipe_report, capsys):
    def configure(config):
        config["load_test"]["patterns"]["rates"] = [2, 3, 4]
        config["load_test"]["schedule"]["duration_seconds"] = 3
        config["load_test"]["pass_criteria"]["min_valid_responses"] = 4

    save_recipe_report("a", "off", configure)
    save_recipe_report("b", "on", configure)
    capsys.readouterr()
    for rate in (2, 3, 4):
        assert main(["experiment", "--target", "vllm", "--point",
                     f"load_primary_combinations_short_short_constant_r{rate}",
                     "--pair", "AB", "a", "b", "--json"]) == 0
        pair, = json.loads(capsys.readouterr().out)["pairs"]
        assert pair["status"] == "matched", (rate, pair["reasons"])
        assert pair["deltas"]["completion_p50_ms"] == pytest.approx(-150)


@pytest.mark.parametrize("skip_preflight", [False, True])
def test_inference_header_binding_change_blocks_deltas(save_recipe_report, capsys, monkeypatch, skip_preflight):
    def configure(config, ref):
        config["targets"][0]["headers_env"] = {"X-Route": ref}
        config["load_test"]["schedule"]["duration_seconds"] = 3
        config["load_test"]["pass_criteria"]["min_valid_responses"] = 4

    for name, ref in (("a", "ROUTE_A"), ("b", "ROUTE_B")):
        monkeypatch.setenv(ref, f"PRIVATE_VALUE_{name}")
        save_recipe_report(name, "off", lambda c: configure(c, ref), skip_preflight=skip_preflight)
    capsys.readouterr()
    assert main(["experiment", "--target", "vllm", "--point",
                 "load_primary_combinations_short_short_constant_r2",
                 "--pair", "AB", "a", "b", "--json"]) == 0
    output = capsys.readouterr().out
    pair, = json.loads(output)["pairs"]
    assert pair["status"] == "invalid"
    assert any("header" in issue.lower() for issue in pair["reasons"])
    assert pair["deltas"] is pair["group_deltas"] is pair["repeatability"] is None
    assert "PRIVATE_VALUE" not in output and "ROUTE_" not in output


def test_custom_headers_override_defaults_in_requests_and_comparison(save_recipe_report, capsys, monkeypatch):
    import httpx

    sent = []
    send = httpx.AsyncClient.send

    async def capture(client, request, **kwargs):
        if request.url.path.endswith("/chat/completions"):
            sent.append((request.headers.get_list("authorization"), request.headers.get_list("accept")))
        return await send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", capture)
    monkeypatch.setenv("PRIVATE_AUTH", "custom-auth")
    monkeypatch.setenv("PRIVATE_ACCEPT", "application/json")
    for name, auth, accept in (("a", "Authorization", "Accept"), ("b", "authorization", "aCCEPT")):
        def configure(config):
            config["targets"][0].update(api_key_env=f"UNUSED_{name}",
                                        headers_env={auth: "PRIVATE_AUTH", accept: "PRIVATE_ACCEPT"})
            config["load_test"]["schedule"]["duration_seconds"] = 3
            config["load_test"]["pass_criteria"]["min_valid_responses"] = 4

        if name == "a":
            monkeypatch.setenv("UNUSED_a", "ignored")
        else:
            monkeypatch.delenv("UNUSED_b", raising=False)
        sent.clear()
        save_recipe_report(name, "off", configure)
        assert sent and all(row == (["custom-auth"], ["application/json"]) for row in sent), sent

    capsys.readouterr()
    assert main(["experiment", "--target", "vllm", "--point",
                 "load_primary_combinations_short_short_constant_r2",
                 "--pair", "AB", "a", "b", "--json"]) == 0
    output = capsys.readouterr().out
    pair, = json.loads(output)["pairs"]
    assert pair["status"] == "matched", pair["reasons"]
    assert pair["deltas"]["completion_p50_ms"] == pytest.approx(0)
    assert "PRIVATE_" not in output and "custom-auth" not in output
