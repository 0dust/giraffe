"""vLLM's server-wide prefill rate: one labelled row per length, or the reason there is none."""

import json

import pytest

from giraffe import telemetry
from giraffe.models import RunConfig, RunReport
from giraffe.prefill import server_wide_row
from giraffe.reporting import compare_baseline
from giraffe.run_wire import api_report
from giraffe.runner import run_suite
from tests.sim_endpoint import SimEndpoint
from tests.test_prefill import LLAMACPP, lengths, terminal_lines
from tests.test_prefill_comparison import set_prefill_nonces
from tests.test_ux_results import run_render_checks
from tests.test_workloads import check, config
from tests.virtual_clock import run_virtual

pytestmark = pytest.mark.usefixtures("local_tokenizer")
MS_PER_TOKEN = .05


class VLLMEndpoint(SimEndpoint):
    """Counts each finished request as vLLM does. Tests adjust ``add`` or ``render`` for one fault."""

    def __init__(self, add=None, render=None, **kwargs):
        self.add, self.render = add, render
        self.totals = dict.fromkeys(("tokens", "token_count", "seconds", "time_count", "local"), 0)
        super().__init__(timings={"engine": "vllm", "preamble": 30, "ms_per_token": MS_PER_TOKEN}, **kwargs)

    def _prefill_timings(self, prompt):
        response = super()._prefill_timings(prompt)
        timings = response["timings"]
        change = {"tokens": timings["prompt_n"], "token_count": 1, "seconds": timings["prompt_ms"] / 1000,
                  "time_count": 1, "local": timings["prompt_n"]}
        if self.add:
            self.add(change, timings)
        for key, value in change.items():
            self.totals[key] += value
        return response

    @property
    def metrics_text(self):
        labels = 'engine="0",model_name="m"'
        text = (f'vllm:num_requests_running{{{labels}}} 0\n'
                f'vllm:request_prefill_kv_computed_tokens_sum{{{labels}}} {self.totals["tokens"]}\n'
                f'vllm:request_prefill_kv_computed_tokens_count{{{labels}}} {self.totals["token_count"]}\n'
                f'vllm:request_prefill_time_seconds_sum{{{labels}}} {self.totals["seconds"]}\n'
                f'vllm:request_prefill_time_seconds_count{{{labels}}} {self.totals["time_count"]}\n'
                f'vllm:prompt_tokens_by_source_total{{{labels},source="local_compute"}} {self.totals["local"]}\n'
                f'vllm:prompt_tokens_by_source_total{{{labels},source="local_cache_hit"}} 7\n')
        return self.render(self, text) if self.render else text

    @metrics_text.setter
    def metrics_text(self, _):
        pass


def run(monkeypatch, *, settings=None, target=None, status=200, **faults):
    async def scenario():
        with VLLMEndpoint(**faults) as endpoint:
            endpoint.metrics_status = status
            values = config(endpoint, checks=["prefill"], prefill={
                "input_tokens": [1024, 2048], "cold_repeats": 3, **(settings or {})}).model_dump(mode="json")
            values["targets"][0].update(target or {})
            return await run_suite(RunConfig.model_validate(values))

    return run_virtual(monkeypatch, scenario(), exporter=True)


def rows(report):
    return {length: entry.get("server_wide") for length, entry in lengths(report).items()}


DECLARED = {"deployment": {"runtime": {"engine": "vllm"}}}


def test_each_length_gets_a_labelled_server_wide_rate(monkeypatch):
    report = run(monkeypatch)
    for length, entry in lengths(report).items():
        cold = [r for r in report.requests if r.scenario == f"prefill_cold_{length}"]
        row = entry["server_wide"]
        computed = sum(r.input_tokens - r.cached_prompt_tokens for r in cold)
        assert (row["state"], row["source"], row["scope"], row["reason"]) == ("measured", "vllm.metrics", "server_wide", None)
        # The setup request, the other length and the exact repeat stay out.
        assert (row["requests"], row["computed_tokens"]) == (3, computed)
        assert row["prefill_seconds"] == pytest.approx(computed * MS_PER_TOKEN / 1000)
        assert row["tokens_per_second"] == pytest.approx(1000 / MS_PER_TOKEN)
        # It never becomes a sample.
        for condition in entry["conditions"].values():
            assert (condition["state"], condition["n"], condition["source"]) == ("unavailable", 0, None)
            assert set(condition["excluded"]) == {"no_engine_timing"}
    assert check(report, "prefill").status == "inconclusive"


def test_older_vllm_without_the_source_counter_still_has_a_rate(monkeypatch):
    def before_0_16(endpoint, text):
        return "".join(line for line in text.splitlines(True) if "by_source" not in line)

    assert {row["state"] for row in rows(run(monkeypatch, render=before_0_16)).values()} == {"measured"}


def foreign_request(change, timings):
    if timings["prompt_n"] > 1500:
        change.update(tokens=change["tokens"] + 40, local=change["local"] + 40, seconds=change["seconds"] + .001,
                      token_count=2, time_count=2)


def unfinished_foreign_request(change, timings):
    if timings["prompt_n"] > 1500:
        change["local"] += 40


def other_replica(change, timings):
    if timings["prompt_n"] > 1500:
        change.update(dict.fromkeys(change, 0))


def decode_worker(change, timings):
    # Async KV loading leaves one token of work, while the histogram reports the prefill worker's cached count.
    if timings["prompt_n"] > 1500:
        change.update(local=1, seconds=.002)


def untimed(change, timings):
    if timings["prompt_n"] > 1500:
        change["time_count"] = 0


def slower_than_the_client_saw(change, timings):
    if timings["prompt_n"] > 1500:
        change["seconds"] *= 50


def cached(change, timings):
    if timings["prompt_n"] > 1500:
        change.update(tokens=change["tokens"] // 2, local=change["tokens"] // 2)


@pytest.mark.parametrize(("fault", "reason"), [
    (foreign_request, "vLLM recorded 6 finished requests while Giraffe sent 3. Other requests finished on this server."),
    (unfinished_foreign_request, "vLLM's computed-token histogram and counter disagree."),
    (other_replica, "vLLM recorded no usable prefill work for this length."),
    (decode_worker, "vLLM's computed-token histogram and counter disagree."),
    (untimed, "vLLM's prefill time and token histograms cover different requests."),
    (slower_than_the_client_saw, "vLLM's prefill time exceeds the time Giraffe measured for these requests."),
    (cached, "so these prompts were not cold."),
])
def test_counters_that_cover_other_work_withhold_only_that_length(monkeypatch, fault, reason):
    server_wide = rows(run(monkeypatch, add=fault))
    assert server_wide[1024]["state"] == "measured"
    assert server_wide[2048]["state"] == "unavailable"
    assert reason in server_wide[2048]["reason"]
    assert "tokens_per_second" not in server_wide[2048]


def test_partly_covered_requests_are_unavailable(monkeypatch):
    seen = []

    def load_balanced(change, timings):
        seen.append(None)
        if len(seen) % 2:
            change.update(dict.fromkeys(change, 0))

    for row in rows(run(monkeypatch, add=load_balanced, settings={"cold_repeats": 4})).values():
        assert row["reason"] == ("vLLM recorded 2 finished requests while Giraffe sent 4. "
                                 "The metrics endpoint does not cover every request.")


def restarted(endpoint, text):
    # The counters restart from zero during the second length.
    return text if endpoint.totals["tokens"] < 5000 else text.replace(f' {endpoint.totals["tokens"]}\n', " 1\n")


def replaced_series(endpoint, text):
    return text if endpoint.totals["tokens"] < 5000 else text.replace('engine="0"', 'engine="1"')


@pytest.mark.parametrize("render", [restarted, replaced_series])
def test_reset_or_replaced_series_are_unavailable(monkeypatch, render):
    server_wide = rows(run(monkeypatch, render=render))
    assert server_wide[1024]["state"] == "measured"
    assert server_wide[2048]["reason"] == "vLLM's prefill counters were reset or changed series during the measurement."


@pytest.mark.parametrize("render", [
    lambda _, text: text + text,
    lambda endpoint, text: text.replace(f'_tokens_sum{{engine="0",model_name="m"}} {endpoint.totals["tokens"]}',
                                        '_tokens_sum{engine="0",model_name="m"} 1e999'),
])
def test_duplicate_or_infinite_series_are_unavailable(monkeypatch, render):
    for row in rows(run(monkeypatch, render=render)).values():
        assert row["reason"] == "The metrics endpoint returned duplicate or invalid vLLM prefill series."


@pytest.mark.parametrize("missing", ["request_prefill_kv_computed", "request_prefill_time"])
def test_missing_histogram_is_unavailable_with_the_version_needed(monkeypatch, missing):
    report = run(monkeypatch, render=lambda _, text: "".join(
        line for line in text.splitlines(True) if missing not in line))
    for row in rows(report).values():
        assert row["state"] == "unavailable"
        assert "vLLM 0.13.0 or later with statistics logging on" in row["reason"]


def test_declared_vllm_without_metrics_keeps_an_unavailable_row(monkeypatch):
    for row in rows(run(monkeypatch, target=DECLARED, status=404)).values():
        assert row["state"] == "unavailable"
        assert "HTTP 404" in row["reason"]


def test_unidentified_server_gets_no_row(monkeypatch):
    assert set(rows(run(monkeypatch, status=404)).values()) == {None}


def test_other_engines_get_no_row_or_extra_read(monkeypatch):
    async def forbidden(run, target):
        raise AssertionError("read vLLM counters for another engine")

    monkeypatch.setattr("giraffe.prefill.read_vllm_prefill", forbidden)

    async def scenario():
        with SimEndpoint(timings=LLAMACPP) as endpoint:
            return await run_suite(config(endpoint, checks=["prefill"],
                                          prefill={"input_tokens": [1024], "cold_repeats": 2}))

    report = run_virtual(monkeypatch, scenario(), exporter=True)
    assert "server_wide" not in lengths(report)[1024]
    assert "prefill_server_wide" not in report.observations["targets"][report.checks[0].target]


def test_a_later_failed_scrape_does_not_hide_the_row(monkeypatch):
    original = telemetry._remember_discovery

    def forgetful(run, target, result):
        original(run, target, result)
        run.observations[target.name]["runtime_metrics_discovery"]["profile"] = "unknown"
        return result

    monkeypatch.setattr(telemetry, "_remember_discovery", forgetful)
    assert {row["state"] for row in rows(run(monkeypatch)).values()} == {"measured"}


def test_lengths_that_were_not_sent_keep_a_row_and_reason(monkeypatch):
    report = run(monkeypatch, target={"deployment": {"runtime": {"engine": "vllm"}, "serving": {"context_limit": 1500}}})
    entries = lengths(report)
    assert entries[1024]["server_wide"]["state"] == "measured"
    assert entries[2048]["server_wide"] == {
        "state": "unavailable", "source": "vllm.metrics", "scope": "server_wide",
        "reason": entries[2048]["conditions"]["cold"]["reason"]}
    assert "exceed the 1,500-token context window" in entries[2048]["server_wide"]["reason"]


def test_run_that_stops_inside_a_length_leaves_every_row_explained(monkeypatch):
    async def scenario():
        long_prompts = []

        def fail_second_long_prompt(payload):
            long_prompts.extend([1] if len(payload["messages"][-1]["content"]) > 6000 else [])
            endpoint.mode = "http_error" if len(long_prompts) == 2 else "healthy"
            return 0

        with VLLMEndpoint(response_delay=fail_second_long_prompt) as endpoint:
            return await run_suite(config(endpoint, checks=["prefill"], stop_after_errors=1, prefill={
                "input_tokens": [1024, 2048, 4096], "cold_repeats": 3}))

    server_wide = rows(run_virtual(monkeypatch, scenario(), exporter=True))
    assert [row["state"] for row in server_wide.values()] == ["measured", "unavailable", "unavailable"]
    assert server_wide[2048]["reason"] == "The run stopped before this length finished."
    assert server_wide[4096]["reason"] == "The run stopped before this length."


def test_server_wide_rates_are_never_compared(monkeypatch):
    set_prefill_nonces(monkeypatch, 12)
    baseline, current = run(monkeypatch), run(monkeypatch)
    comparison = compare_baseline(current, baseline)
    for row in comparison.baseline["targets"][0]["prefill_rates"]:
        assert (row["matched"], row["tokens_per_second"]) == (0, None)
        assert row["exclusions"] == {"prefill_evidence_unavailable": 3}


@pytest.mark.realtime(reason="renders the server-wide row in a Node subprocess")
def test_terminal_and_browser_show_the_scope_and_withhold_altered_rows(monkeypatch):
    report = run(monkeypatch)
    entry = check(report, "prefill").metrics["prefill"]["lengths"][1]
    entry["server_wide"]["tokens_per_second"] = 12345.0
    report = RunReport.model_validate_json(report.model_dump_json())
    good = rows(report)[1024]

    _, lines = terminal_lines(report)
    reason = "Saved prompt processing evidence is inconsistent. Rerun the check."
    assert (0, f"Server-wide · 1,024 tokens: 20,000 tok/s · {good['computed_tokens']:,} new tokens in 0.15 s "
               "over 3 unique prompts · vLLM metrics") in lines
    assert (0, f"Server-wide · 2,048 tokens: Unavailable · {reason}") in lines

    display = next(row for row in api_report(report)["checks"] if row["id"] == "prefill")
    run_render_checks(r"""
const saved = %s, html = renderCheck(saved, report([saved]));
assert.match(html, /<td>1,024 tokens<\/td><td>Server-wide<\/td><td>20,000 tok\/s/);
assert.match(html, /Pooled over 3 unique prompts/);
assert.match(html, /<td>2,048 tokens<\/td><td>Server-wide<\/td><td>Unavailable/);
assert.match(html, /vLLM metrics · server-wide/);
assert.ok(html.includes(%s));
assert.ok(!html.includes('12,345 tok/s'));
""" % (json.dumps(display), json.dumps(reason)))


@pytest.mark.parametrize("change", [
    {"requests": "3"}, {"computed_tokens": None}, {"prefill_seconds": 10**400}, {"prefill_seconds": float("nan")}, {}])
def test_unusable_saved_counters_are_unavailable(change):
    reading = {"requests": 3, "computed_tokens": 3000, "prefill_seconds": 1.0} | change if change else {}
    assert server_wide_row(reading, [], 3)["state"] == "unavailable"
