"""The speculative decoding requested at launch is compared with the server's own metrics."""
import asyncio
import json
import re

import pytest

from giraffe import clock, deployment, runner, states, telemetry
from giraffe.availability import LIMITS, NO_ACTION_OK
from giraffe.ci_output import write_summary_md
from giraffe.cli import main
from giraffe.models import RunConfig, Target
from giraffe.performance import build_performance, refresh_performance
from giraffe.speculation import NOT_COMPARED, RECORD_REQUEST, SHARED_TRAFFIC
from giraffe.summary_model import build_run_summary
from tests.sim_endpoint import SimEndpoint
from tests.summary_fixtures import render_summary
from tests.test_performance import record, report, summary
from tests.test_runner import FakeClient, config as runner_config
from tests.test_ux_results import run_render_checks
from tests.test_workloads import config as endpoint_config
from tests.virtual_clock import run_virtual

ROW = "spec_decode_request"
MISSING = "No readable speculative-decoding request is recorded for this server."
UNREADABLE = ("no single readable value, so the request is unknown. "
              "Giraffe reads the methods draft_model, eagle, eagle3, mtp, ngram.")
CHANGED = "changed during the run or differs between sources"
NO_ACTIVITY = "but the server reported no speculative activity."
NO_DRAFTS = "but the server proposed no drafts while it generated"
INEXACT = "were redacted or could not be read exactly"
NO_GENERATION = "no usable record of the same engines generating tokens in the same intervals"


def launch(method="ngram", count=3, **extra):
    return ["vllm", "serve", "m", "--speculative-config",
            json.dumps({"method": method, "num_speculative_tokens": count, **extra})]


REDACTED = launch("eagle3", model="/models/draft")
EXTENSION = {"extension": {"requested_speculative_config": {"method": "eagle3", "num_speculative_tokens": 3}}}


def settings(command=None, *, name="t", profile="unknown", **metadata):
    target = Target(name=name, model="m", url="http://localhost:8000/v1", metrics_profile=profile,
                    deployment={**({"launch_command": command} if command else {}), **metadata})
    return target, RunConfig(targets=[target])


async def saved_deployment(command=None, **metadata):
    target, config = settings(command, **metadata)
    return await deployment.snapshot(target, config, clock.monotonic() + 5, asyncio.Event())


def spec(drafts, proposed, accepted, *, start=None):
    created = "" if start is None else f" {start}"
    return "".join(f'vllm:spec_decode_{name}_total{{engine="0"}} {value}{created}\n' for name, value in (
        ("num_drafts", drafts), ("num_draft_tokens", proposed), ("num_accepted_tokens", accepted)))


def scrape(index, body="", *, generated=None, running=True, profile="unknown", cap=128):
    target, config = settings(profile=profile)
    config = config.model_copy(update={"metrics_max_series": cap})
    generated = index * 500 if generated is None else generated
    body = (('vllm:num_requests_running{engine="0"} 1\n' if running else "")
            + (f'vllm:generation_tokens_total{{engine="0"}} {generated}\n' if generated is not False else "") + body)
    return telemetry.parse(body, target, config) | {
        "elapsed_seconds": index * 10, "collected_at": f"2026-12-26T00:00:{index * 10:02d}+00:00", "phase": "load"}


def scrapes(*bodies, **kwargs):
    return [scrape(index, body, **kwargs) for index, body in enumerate(bodies)]


def sglang(length):
    body = "sglang:num_running_reqs 1\n" + (f"sglang:spec_accept_length {length}\nsglang:spec_accept_rate 0.5\n"
                                            if length is not None else "")
    return scrapes(body, body, running=False, generated=False)


def failed(status, reason=None, index=1):
    return {"status": status, "reason": reason, "samples": [], "elapsed_seconds": index * 10, "profile": "unknown"}


def saved(recorded, snapshots, **others):
    observations = {name: {"deployment": dep, "serving_telemetry": {"snapshots": snaps}}
                    for name, (dep, snaps) in {"t": (recorded, snapshots), **others}.items()}
    return report([record()], observations={"targets": observations},
                  config={"targets": [{"name": name} for name in observations]})


def observed(value, target="t"):
    data = build_performance(value, target=target)["targets"][0]
    rows = data["summaries"][data["default_window"]]["sections"]["server"]
    ids = [row["id"] for row in rows]
    assert ids.index(ROW) + 1 == ids.index("spec_decode_drafts")
    row = rows[ids.index(ROW)]
    states.check_metric_state(row["state"], row["value"])
    if row["value"] is None:
        assert row["cause"] and row["reason"] and len(row["reason"]) <= LIMITS["reason"]
        assert row["action"] or row["cause"] in NO_ACTION_OK
        assert len(row["action"] or "") <= LIMITS["action"]
    else:
        assert row["cause"] is row["detail"] is row["action"] is None
        assert row["reason"].endswith(SHARED_TRAFFIC)
    return row


def spoken(value, target="t"):
    return build_run_summary(value).speculation.get(target)


ZERO = spec(0, 0, 0)


def generated(labels, value):
    return f"vllm:generation_tokens_total{{{labels}}} {value}\n"


def engine_one(generated, drafts=""):
    return (drafts + f'vllm:generation_tokens_total{{engine="0"}} {generated}\n').replace('engine="0"', 'engine="1"')


@pytest.mark.parametrize("command,snapshots,value,needles", [
    (launch(), scrapes("", ""), "No activity reported", ["(ngram, 3 tokens per draft)", NO_ACTIVITY]),
    (launch(), scrapes(""), "No activity reported", [NO_ACTIVITY]),
    (launch(), [*scrapes(""), failed(states.TELEMETRY_CONNECTION_FAILURE)], "No activity reported", [NO_ACTIVITY]),
    (launch(count=1), scrapes(ZERO, ZERO), "No drafts proposed", ["1 token per draft", NO_DRAFTS + " 500 tokens."]),
    (launch(), [scrape(0, ZERO), scrape(1, ZERO, generated=5000)], "No drafts proposed", [NO_DRAFTS + " 5,000 tokens."]),
    (launch(), scrapes(ZERO + engine_one(0, ZERO), ZERO + engine_one(500, ZERO), generated=0), "No drafts proposed",
     [NO_DRAFTS + " 500 tokens."]),
    (launch("eagle3"), scrapes(ZERO, spec(100, 300, 93)), "Active",
     ["Requested at launch: eagle3, 3 tokens per draft.",
      "3 tokens per draft on average, which matches the request. It accepted 31% of proposed tokens. A low acceptance rate limits any speed-up."]),
    (launch("eagle3"), scrapes(ZERO, spec(100, 100, 40)), "Proposal length differs",
     ["proposed 1 token per draft on average, which does not match the request.", "accepted 40%",
      "Structured output and token limits can shorten proposals."]),
    (launch("eagle3"), scrapes(ZERO, spec(100, 250, 40)), "Proposal length differs", ["2.5 tokens"]),
    (launch("eagle3"), scrapes(ZERO, spec(100, 251, 40)), "Active", ["2.51 tokens", "can shorten proposals"]),
    (launch("eagle3"), scrapes(ZERO, spec(100, 349, 40)), "Active", ["3.49 tokens per draft on average. It"]),
    (launch(), scrapes(ZERO, spec(100, 350, 40)), "Proposal length differs", ["3.5 tokens"]),
    (launch(), scrapes(ZERO, spec(100, 120, 40)), "Active", ["1.2 tokens per draft on average.", "short n-gram match"]),
    (launch("eagle3"), sglang(2.5), "Activity reported", ["2.5 tokens per forward pass", "may predate this run"]),
])
async def test_measured_outcomes(command, snapshots, value, needles):
    result = saved(await saved_deployment(command), snapshots)
    row = observed(result)
    assert (row["value"], row["state"]) == (value, "measured")
    assert all(needle in row["reason"] for needle in needles), row["reason"]
    assert spoken(result) == row["reason"]


BAD = 'vllm:spec_decode_num_drafts_total{engine="0"} nope\n'
STALE = spec(0, 0, 0, start=1000)
DUPLICATE = 'vllm:generation_tokens_total{engine="0"} 7\n'
GPU = 'DCGM_FI_DEV_GPU_UTIL{gpu="0"} 5\n'
ROUTER = 'vllm:current_qps{server="http://a"} 3\n'  # beside running requests, but no engine counters
LEGACY = 'vllm:gpu_cache_usage_perc{engine="0"} 0.5\n'
DENIED = "Metrics endpoint http://localhost:8000/metrics denied access (HTTP 401)."
ABSENT = "Metrics endpoint http://localhost:8000/metrics returned HTTP 404."


@pytest.mark.parametrize("snapshots,state,reason", [
    (scrapes(ZERO, ZERO, generated=False), "insufficient_evidence", NO_GENERATION),
    (scrapes(ZERO, ZERO, generated=7), "insufficient_evidence", NO_GENERATION),
    (scrapes(ZERO + engine_one(0), ZERO + engine_one(500), generated=False), "insufficient_evidence", NO_GENERATION),
    (scrapes(ZERO + engine_one(0), ZERO + engine_one(500), generated=0), "insufficient_evidence", NO_GENERATION),
    ([scrape(0, ZERO), scrape(1, ZERO, generated=0.001)], "insufficient_evidence", NO_GENERATION),
    ([scrape(0, ZERO), scrape(1, ZERO), scrape(2, ZERO, generated=False)], "insufficient_evidence", NO_GENERATION),
    ([scrape(index, ZERO, generated=count) for index, count in enumerate((100, 900, 50, 700))],
     "insufficient_evidence", NO_GENERATION),
    ([scrape(0, ZERO), scrape(1, ZERO), failed("connection_failure", index=2), scrape(3, spec(9, 27, 9)),
      scrape(4, spec(9, 27, 9))], "insufficient_evidence", "changed outside them"),
    ([scrape(0, spec(9, 27, 9)), scrape(1, ZERO), scrape(2, ZERO)], "insufficient_evidence", "changed outside them"),
    ([scrape(0, ZERO), scrape(1, ZERO), scrape(2, "".join(spec(9, 30, 18).splitlines(True)[1:]))],
     "insufficient_evidence", "changed outside them"),
    ([scrape(index, ZERO + generated(f'engine="0", replica = "{replica}"', index * 500), generated=False)
      for index, replica in enumerate("ab")], "insufficient_evidence", INEXACT),
    ([scrape(index, ZERO + generated('engine="1",engine="0"', index * 500), generated=False) for index in range(2)],
     "insufficient_evidence", INEXACT),
    ([scrape(index, ZERO.replace('engine="0"', 'engine="0",env="dev"') + generated('engine="0",env="prod"', index * 500),
             generated=False) for index in range(2)], "insufficient_evidence", INEXACT),
    ([scrape(index, (ZERO + generated('engine="0"', index * 500)).replace('engine="0"', 'engine="0",model_name="org/sk-llm-7b"'),
             generated=False) for index in range(2)], "insufficient_evidence", INEXACT),
    (scrapes(*(spec(count, count, 0).replace('engine="0"', 'engine="0",env="dev"') for count in (0, 100))),
     "insufficient_evidence", INEXACT),
    ([scrape(0, ZERO), scrape(1, ZERO), *(scrape(index, ZERO + engine_one(500, spec(9, 27, 9))) for index in (2, 3))],
     "insufficient_evidence", "changed outside them"),
    ([scrape(0, ZERO + engine_one(0, ZERO)), scrape(1, ZERO + engine_one(.5, ZERO), generated=.5)],
     "insufficient_evidence", NO_GENERATION),
    ([scrape(index, ZERO, generated=count) for index, count in enumerate((0, .5, 1))],
     "insufficient_evidence", NO_GENERATION),
    (scrapes("", "", generated=.5), "insufficient_evidence", "No fresh coherent"),
    (scrapes("", "", generated=-5), "insufficient_evidence", "No fresh coherent"),
    (scrapes(DUPLICATE, DUPLICATE), "insufficient_evidence", "No fresh coherent"),
    (scrapes(ZERO), "insufficient_evidence", "No fresh coherent"),
    (scrapes(BAD, BAD), "insufficient_evidence", "No fresh coherent"),
    (scrapes(STALE, STALE), "insufficient_evidence", ""),
    (scrapes(ZERO, ZERO, cap=2), "insufficient_evidence", "No fresh coherent"),
    (scrapes(GPU, GPU, running=False, generated=False, profile="vllm-v1"), "insufficient_evidence", "No fresh coherent"),
    (scrapes(GPU, GPU, running=False, generated=False), "not_supported", "only for the vllm-v1 profile"),
    (scrapes(ROUTER, ROUTER, generated=False), "insufficient_evidence", "No fresh coherent"),
    (scrapes(LEGACY, LEGACY), "not_supported", "only for the vllm-v1 profile"),
    ([], "not_collected", "no runtime metrics discovery"),
    ([failed(states.TELEMETRY_AUTHENTICATION_DENIED, DENIED)], "not_collected", "denied access"),
    ([failed(states.TELEMETRY_ENDPOINT_ABSENT, ABSENT)], "not_collected", "HTTP 404"),
    (sglang(None), "insufficient_evidence", "No valid SGLang gauge"),
    (sglang(0), "insufficient_evidence", "does not distinguish speculation that is off"),
])
async def test_evidence_that_cannot_answer_is_never_called_inactive(snapshots, state, reason):
    result = saved(await saved_deployment(launch()), snapshots)
    row = observed(result)
    assert (row["value"], row["state"]) == (None, state)
    assert reason in row["reason"]
    assert spoken(result).startswith(f"{NOT_COMPARED} {row['reason']}")


READABLE = launch("eagle3")
SHORT = ["-sc", READABLE[4]]
OTHER = ["-sc", launch("eagle3", 1)[4]]
DOCKER = ["docker", "run", "vllm/vllm-openai", "--model", "m"]
HUGE = 10**310
DECLARED_MODEL = {"extension": {"requested_speculative_config": {  # the extra key makes it unreadable
    "method": "eagle3", "num_speculative_tokens": 3, "model": "org/draft"}}}
QUOTED = "vllm serve m --speculative-config '{\"method\": \"ngram\", \"num_speculative_tokens\": 3}'"


@pytest.mark.parametrize("command,metadata,value,needle", [
    (None, {}, None, MISSING),
    (["vllm", "serve", "m", "--port", "8000"], {}, None, MISSING),
    (None, {"extension": {"requested_speculative_config": None}}, None, MISSING),
    (REDACTED, {}, None, UNREADABLE),
    (launch("ngram", prompt_lookup_max=4), {}, None, UNREADABLE),
    (["vllm", "serve", "m", "--spec-method", "ngram"], {}, None, UNREADABLE),
    (["vllm", "serve", "m", "--speculative_config", "{}"], {}, None, UNREADABLE),
    (launch("eagle3", 5), EXTENSION, None, UNREADABLE),
    (None, {"extension": {"requested_speculative_config": {"method": "suffix", "num_speculative_tokens": 3}}}, None, UNREADABLE),
    (READABLE + REDACTED[3:], {}, None, UNREADABLE),
    (REDACTED + READABLE[3:], {}, None, UNREADABLE),
    (READABLE + ["--speculative-config.num_speculative_tokens", "1"], {}, None, UNREADABLE),
    (READABLE + ["--speculative_config.num_speculative_tokens=1"], {}, None, UNREADABLE),
    (READABLE + OTHER, {}, None, UNREADABLE),
    (READABLE + ["--speculative", OTHER[1]], {}, None, UNREADABLE),
    (READABLE[:3] + OTHER + READABLE[3:], {}, None, UNREADABLE),
    (READABLE + ["=".join(OTHER)], {}, None, UNREADABLE),
    (READABLE + ["-sc.num_speculative_tokens", "3"], {}, None, UNREADABLE),
    (DOCKER + READABLE[3:] + OTHER, {}, None, UNREADABLE),
    (READABLE[:3] + ["-sc", REDACTED[4]], {}, None, UNREADABLE),
    (launch("eagle3", HUGE), {}, None, UNREADABLE),
    (None, {"extension": {"requested_speculative_config": {"method": "eagle3", "num_speculative_tokens": HUGE}}},
     None, UNREADABLE),
    (READABLE, DECLARED_MODEL, None, UNREADABLE),
    (launch("ngram") + REDACTED[3:], EXTENSION, "No activity reported", "eagle3, 3 tokens"),
    (REDACTED + launch("ngram")[3:], EXTENSION, "No activity reported", "eagle3, 3 tokens"),
    (launch("ngram") + ["--speculative-config.method", "eagle3"], EXTENSION, "No activity reported", "eagle3, 3 tokens"),
    (launch("ngram") + ["--speculative_config.method=eagle3"], EXTENSION, "No activity reported", "eagle3, 3 tokens"),
    (READABLE + READABLE[3:], {}, "No activity reported", "eagle3, 3 tokens"),
    (READABLE[:3] + SHORT, {}, "No activity reported", "eagle3, 3 tokens"),
    (READABLE[:3] + ["--enforce-eager"] + SHORT, {}, "No activity reported", "eagle3, 3 tokens"),
    (READABLE + SHORT, {}, "No activity reported", "eagle3, 3 tokens"),
    (READABLE + ["--spec-model", "X"], {}, "No activity reported", "eagle3, 3 tokens"),
    (REDACTED, EXTENSION, "No activity reported", "eagle3, 3 tokens"),
    (None, EXTENSION, "No activity reported", "eagle3, 3 tokens"),
    (launch("eagle3"), EXTENSION, "No activity reported", "eagle3, 3 tokens"),
    (QUOTED, {}, "No activity reported", "ngram, 3 tokens"),
    (None, {"serving": {"launch_arguments": QUOTED}}, "No activity reported", "ngram, 3 tokens"),
])
async def test_only_one_readable_request_is_compared(command, metadata, value, needle):
    result = saved(await saved_deployment(command, **metadata), scrapes("", ""))
    row = observed(result)
    assert row["value"] == value and needle in row["reason"]
    assert "/models/draft" not in json.dumps([result.performance, result.observations])
    if value is None:
        assert (row["state"], row["cause"]) == ("not_collected", "not_configured")
        assert RECORD_REQUEST in row["action"]
        assert (spoken(result) is None) == (needle == MISSING)


async def test_missing_activity_is_partial_when_a_scrape_failed():
    recorded = await saved_deployment(launch())
    lost = [*scrapes(""), failed(states.TELEMETRY_CONNECTION_FAILURE)]
    for snapshots, partial in ((lost, True), (scrapes("", ""), False)):
        row = observed(saved(recorded, snapshots))
        assert (row["value"], row["partial"]) == ("No activity reported", partial)


@pytest.mark.parametrize("snapshots,samples,covered", [
    ([scrape(0, ZERO), scrape(1, ZERO), scrape(2, ZERO, generated=False)], 1, "10 s covered"),
    (scrapes(ZERO, ZERO, ZERO, generated=7), 2, "20 s covered"),
])
async def test_missing_generation_shows_the_coverage_of_the_generated_tokens(snapshots, samples, covered):
    row = observed(saved(await saved_deployment(launch()), snapshots))
    assert NO_GENERATION in row["reason"]
    assert (row["sample_count"], row["eligible_count"], row["partial"]) == (samples, 2, samples < 2)
    assert row["display_note"].startswith(f"{samples} / 2 telemetry intervals") and covered in row["display_note"]


@pytest.mark.parametrize("labels", ['engine="0"', 'engine="0","replica"="a"', 'engine = "0"', 'engine="0",env="prod"',
                                    'engine="0",path="C:\\models"', 'engine="1",engine="0"'])
def test_unusual_labels_do_not_cost_the_server_token_throughput(labels):
    snapshots = [scrape(index, generated(labels, index * 500), generated=False) for index in range(2)]
    derived = telemetry.derive_server_metrics({"snapshots": snapshots})
    assert derived["server_generated_tokens_per_second"]["value"] == 50


async def test_saved_drafts_without_generated_tokens_need_a_rerun():
    snapshots = scrapes(ZERO, ZERO)
    derived = telemetry.derive_server_metrics({"snapshots": snapshots})
    assert derived["spec_decode_drafts"]["details"].pop("generated_tokens") == 500
    del derived["spec_decode_drafts"]["details"]["generation_coverage"]
    value = saved(await saved_deployment(launch()), snapshots)
    value.observations["targets"]["t"]["serving_telemetry"]["derived"] = derived
    refresh_performance(value, force=True)
    row = observed(value)
    assert row["value"] is None
    assert (row["sample_count"], row["eligible_count"], row["partial"]) == (0, 1, True)
    assert row["display_note"].startswith("0 / 1 telemetry intervals")
    assert NO_GENERATION in spoken(value)


def test_generated_tokens_cover_only_the_accepted_draft_intervals():
    snapshots = [scrape(0, ZERO), scrape(1, ZERO), scrape(2, ""), scrape(3, ZERO), scrape(4, ZERO)]
    drafts = telemetry.derive_server_metrics({"snapshots": snapshots})["spec_decode_drafts"]
    assert drafts["sample_count"] == 2 and drafts["details"]["generated_tokens"] == 1000


async def test_each_target_uses_its_own_request_and_metrics():
    asked, plain = await saved_deployment(launch("eagle3")), await saved_deployment(None)
    value = saved(plain, scrapes("", ""), u=(asked, scrapes(ZERO, spec(100, 100, 40))))
    assert observed(value)["reason"] == MISSING
    assert observed(value, "u")["value"] == "Proposal length differs"
    assert list(build_run_summary(value).speculation) == ["u"]


class ChangingEndpoint(SimEndpoint):
    """Counts one proposed token per draft, and answers the first collector read with one export and later reads with another.

    Each metrics read first calls scraped, so a test can edit a file mid-run.
    """
    exports = ({}, {})
    scraped = staticmethod(lambda: None)
    metrics_text = property(lambda self: self.scraped() or scrape_text(self.metrics_reads), lambda self, value: None)
    discovery_export = property(lambda self: self.exports[self.collector_reads > 1], lambda self, value: None)


def scrape_text(read):
    return ('vllm:num_requests_running{engine="0"} 1\n' + generated('engine="0"', read * 50)
            + spec(read * 10, read * 10, read * 6))


def asking(count):
    return {"extension": {"requested_speculative_config": {"method": "eagle3", "num_speculative_tokens": count}}}


VERSIONED = EXTENSION | {"runtime": {"version": "0.30.0"}}
THREE, ONE = ({"launch_command": launch("eagle3", count)} for count in (3, 1))
NO_OPTION, HIDDEN = {"launch_command": ["vllm", "serve", "m"]}, {"launch_command": REDACTED}
SPEC_ONLY = {"launch_command": ["vllm", "serve", "m", "--spec-method", "eagle3", "--spec-tokens", "1"]}
COLLECTOR_FAILED = None  # not an object, so the collector is recorded as unavailable


def check_changing_run(monkeypatch, endpoint, reason, **metadata):
    target = Target(name="local", model="fake-model", url=endpoint.url, metrics_profile="vllm-v1",
                    metrics_url=endpoint.url.removesuffix("/v1") + "/metrics", deployment=metadata)
    config = endpoint_config(endpoint, targets=[target], metrics=True, metrics_interval_seconds=.1,
                             gpu_min_observation_seconds=0)
    row = observed(run_virtual(monkeypatch, runner.run_suite(config), exporter=True), "local")
    assert row["value"] == (None if reason else "Proposal length differs"), row["reason"]
    assert (reason or "") in row["reason"]


@pytest.mark.parametrize("first,later,metadata,reason", [
    (EXTENSION, asking(1), {}, CHANGED),
    (THREE, ONE, {}, CHANGED),
    (EXTENSION, {}, {}, CHANGED),
    (THREE, NO_OPTION, {}, CHANGED),
    (COLLECTOR_FAILED, asking(1), EXTENSION, CHANGED),
    (THREE, {"launch_command": [*launch("eagle3"), "--port", "8001"]}, {}, None),
    (VERSIONED, COLLECTOR_FAILED, {"discovery": "vllm"}, None),
    (THREE, NO_OPTION, THREE, CHANGED),
    (NO_OPTION, THREE, THREE, CHANGED),
    (THREE, ONE, EXTENSION | HIDDEN, CHANGED),
    (ONE, ONE, EXTENSION | HIDDEN, UNREADABLE),
    (COLLECTOR_FAILED, HIDDEN, THREE, CHANGED),
    (asking(1) | HIDDEN, asking(1) | HIDDEN, THREE, UNREADABLE),
    (EXTENSION | HIDDEN, EXTENSION | HIDDEN, ONE, UNREADABLE),
    (EXTENSION | HIDDEN, EXTENSION | HIDDEN, THREE, None),
    (THREE, THREE, SPEC_ONLY, UNREADABLE),
], ids=["extension", "command", "extension-omitted", "option-omitted", "first-read-failed", "unrelated-option", "outage",
        "omitted-with-local", "added-with-local", "changed-with-redacted-local", "contradicts-local", "redacted-after-outage",
        "declares-less-than-local", "declares-more-than-local", "declares-the-same-as-local", "spec-options-only-local"])
def test_a_request_that_changes_during_the_run_is_not_compared(monkeypatch, first, later, metadata, reason):
    with ChangingEndpoint(first_token_delay=.03) as endpoint:
        endpoint.exports = (first, later)
        check_changing_run(monkeypatch, endpoint, reason, **metadata,
                           collector_url=endpoint.url.removesuffix("/v1") + "/configuration")
    assert endpoint.collector_reads > 1


@pytest.mark.parametrize("edited", [True, False], ids=["edited", "deleted"])
def test_a_metadata_file_that_changes_during_the_run(monkeypatch, tmp_path, edited):
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(THREE))

    def change():
        if edited:
            path.write_text(json.dumps(ONE))
        else:
            path.unlink(missing_ok=True)

    with ChangingEndpoint(first_token_delay=.03) as endpoint:
        endpoint.scraped = change
        check_changing_run(monkeypatch, endpoint, CHANGED if edited else None, discovery="vllm", metadata_file=str(path))
    assert endpoint.metrics_reads > 1


def flat(text):
    return " ".join(text.split())


async def test_every_surface_shows_the_same_words(tmp_path):
    value = saved(await saved_deployment(launch("eagle3")), scrapes(ZERO, spec(100, 100, 40)))
    row = observed(value)
    assert row["reason"] in flat(render_summary(value)[0].split("Serving telemetry\n")[1])
    path = tmp_path / "summary.md"
    write_summary_md(value, path)
    markdown = re.sub(r"\\(.)", r"\1", path.read_text())
    assert f"- {row['reason']}" in markdown.split("### Serving telemetry")[1]
    run_render_checks("const rows=" + json.dumps(summary(value)["sections"]["server"]) + ";const reason="
                      + json.dumps(row["reason"]) + r""";
document.querySelector('#main').innerHTML=performanceMetricTable(rows);
const text=$('#main').textContent;
assert.ok(text.includes('Speculative decoding, requested and observed'));
assert.ok(text.includes('Proposal length differs')&&text.includes(reason));
""", dom=True)


async def test_summaries_stay_silent_without_a_request_or_telemetry():
    plain, asked = await saved_deployment(None), await saved_deployment(launch())
    assert "peculative" not in render_summary(saved(plain, scrapes("", "")))[0].split("Serving telemetry")[1]
    text = render_summary(saved(asked, []))[0]
    assert "Serving telemetry" not in text and NOT_COMPARED not in flat(text)


def test_the_request_changes_no_check_verdict_warning_or_exit_code(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LLMClient", FakeClient)

    async def scraped(run, target, phase, **kwargs):
        return scrape(0) | {"elapsed_seconds": clock.monotonic() - run.start, "phase": phase}

    async def prepare(*args):
        pass

    monkeypatch.setattr(telemetry, "scrape", scraped)
    monkeypatch.setattr("giraffe.local_tokenizer.ensure_tokenizers", prepare)
    outcomes = []
    for name, command in (("plain", None), ("asked", launch())):
        target = Target(name="service", model="local", url="http://localhost:1234",
                        deployment={"launch_command": command} if command else {})
        value = run_virtual(monkeypatch, runner.run_suite(runner_config(targets=[target])), exporter=True)
        assert (spoken(value, "service") is not None) == bool(command)

        async def finished(*args, value=value, **kwargs):
            return value

        monkeypatch.setattr("giraffe.cli._run", finished)
        exit_code = main(["run", "--url", "http://local/v1", "--model", "tiny", "--checks", "serving",
                          "--skip-preflight", "--output", str(tmp_path / name), "--json"])
        outcomes.append((value.overall, value.warnings, exit_code, [
            (check.id, check.status, check.required, check.summary, check.reasons) for check in value.checks]))
    assert outcomes[0] == outcomes[1]
