"""vLLM's server-wide prefill rate: one labelled row per length, or the reason there is none."""

import asyncio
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
        labels = 'engine="0",model_name="fake-model"'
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


def responses_report_a_cache_hit(change, timings):
    if timings["prompt_n"] > 1500:
        timings.update(cache_n=timings["prompt_n"] - 1, prompt_n=1)


def test_cached_counts_in_responses_must_match_the_metrics(monkeypatch):
    server_wide = rows(run(monkeypatch, add=responses_report_a_cache_hit))
    assert server_wide[1024]["state"] == "measured"
    assert server_wide[2048]["reason"] == CONTRADICTED.format("0")


CONTRADICTED = "vLLM's metrics count {} cached prompt tokens, which does not match the cached counts in its responses."


# Three prompts of 1,000 tokens each. None is a response that omits its cached count.
@pytest.mark.parametrize(("reported", "cached", "measured"), [
    ((0, 0, 0), 0, True),
    ((100, 100, 50), 250, True),
    ((100, 100, 50), 249, False),
    ((100, 100, 50), 251, False),
    ((None, None, None), 0, True),
    ((None, None, None), 300, True),
    # vLLM 0.16 to 0.20 omit a cached count of zero.
    ((100, None, None), 100, True),
    ((100, None, None), 99, False),
    ((0, 0, None), 300, True),
])
def test_cached_counts_are_bounded_on_both_sides(monkeypatch, reported, cached, measured):
    row = cached_row(monkeypatch, [1000] * 3, reported, cached)
    assert (row["state"] == "measured") is measured
    if not measured:
        assert row["reason"] == CONTRADICTED.format(f"{cached:,}")


@pytest.mark.parametrize(("cached", "measured"), [(1643, True), (1644, False), (1899, False)])
def test_responses_without_a_cached_count_cannot_explain_more_than_their_prompts(monkeypatch, cached, measured):
    row = cached_row(monkeypatch, [1054] * 20, [31] * 19 + [None], cached)
    assert (row["state"] == "measured") is measured


@pytest.mark.parametrize(("count", "measured"), [(1000, True), (1001, False)])
def test_a_cached_count_above_its_own_prompt_is_impossible(monkeypatch, count, measured):
    row = cached_row(monkeypatch, [1000] * 20, [count] + [0] * 19, count)
    assert (row["state"] == "measured") is measured


def cached_row(monkeypatch, inputs, reported, cached):
    record = next(r for r in run(monkeypatch).requests if r.scenario == "prefill_cold_1024")
    records = [record.model_copy(update={"input_tokens": tokens, "cached_prompt_tokens": count})
               for tokens, count in zip(inputs, reported, strict=True)]
    reading = {"model": record.observed_model, "requests": len(records), "computed_tokens": sum(inputs) - cached, "prefill_seconds": .01}
    return server_wide_row(reading, records, len(records))


def restarted(endpoint, text):
    # The counters restart from zero during the second length.
    return text if endpoint.totals["tokens"] < 5000 else text.replace(f' {endpoint.totals["tokens"]}\n', " 1\n")


def replaced_series(endpoint, text):
    return text if endpoint.totals["tokens"] < 5000 else text.replace('engine="0"', 'engine="1"')


@pytest.mark.parametrize("render", [restarted, replaced_series])
def test_reset_or_replaced_series_are_unavailable(monkeypatch, render):
    server_wide = rows(run(monkeypatch, render=render))
    assert server_wide[1024]["state"] == "measured"
    assert server_wide[2048]["reason"] == DIFFERENT_ENGINES


DIFFERENT_ENGINES = "vLLM's prefill counters were reset, duplicated or covered different engines during the measurement."
INVALID = "The metrics endpoint returned invalid vLLM prefill series."


def lines(change):
    """Render the metrics text with ``change`` applied to each line; None drops the line."""
    return lambda _, text: "".join(new for line in text.splitlines(True) if (new := change(line)) is not None)


def value(name, new):
    return lines(lambda line: f"{line.rsplit(' ', 1)[0]} {new}\n" if name in line else line)


def without_source_counter(_, text):
    return lines(lambda line: None if "by_source" in line else line)(_, text)


@pytest.mark.parametrize(("render", "reason"), [
    (lambda _, text: text + text, DIFFERENT_ENGINES),
    (value("computed_tokens_sum", "1e999"), INVALID),
    (value("computed_tokens_sum", "1e308"), INVALID),
    (value("computed_tokens_count", "3.75"), INVALID),
    (value("computed_tokens_count", "-1"), INVALID),
    (value("time_seconds_sum", "NaN"), INVALID),
    (value('source="local_compute"', "NaN"), INVALID),
    (lines(lambda line: line.replace('engine="0",', 'engine="0",,') if "local_compute" in line else line), INVALID),
    # Another engine's tokens cannot be divided by this one's time.
    (lines(lambda line: line.replace('engine="0"', 'engine="1"') if "prefill_time" in line else line), DIFFERENT_ENGINES),
    (lines(lambda line: line.replace('engine="0"', 'engine="1"') if "local_compute" in line else line), DIFFERENT_ENGINES),
])
def test_unusable_series_are_unavailable(monkeypatch, render, reason):
    for row in rows(run(monkeypatch, render=render)).values():
        assert row["state"] == "unavailable"
        assert row["reason"].endswith(reason)


def drop_local(line):
    return None if 'source="local_compute"' in line else line


def only_declared(endpoint, text):
    return "# TYPE vllm:prompt_tokens_by_source_total counter\n" + without_source_counter(endpoint, text)


@pytest.mark.parametrize("render", [without_source_counter, only_declared, lines(drop_local)])
def test_without_a_local_token_count_a_decode_worker_cannot_show_a_rate(monkeypatch, render):
    original, reads = telemetry._parse_vllm_prefill, []

    def parse(*args, **kwargs):
        reads.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(telemetry, "_parse_vllm_prefill", parse)
    for row in rows(run(monkeypatch, add=decode_worker, render=render)).values():
        assert row["state"] == "unavailable"
        assert "vLLM 0.16.0 or later with statistics logging on" in row["reason"]
    assert len(reads) == 1


def test_a_local_token_count_that_disappears_is_unavailable(monkeypatch):
    def vanishing(endpoint, text):
        return text if endpoint.totals["tokens"] < 5000 else without_source_counter(endpoint, text)

    server_wide = rows(run(monkeypatch, render=vanishing))
    assert server_wide[1024]["state"] == "measured"
    assert "count of locally computed prompt tokens" in server_wide[2048]["reason"]


def second_engine(endpoint, text, tokens=0, requests=0, seconds=0):
    labels = 'engine="1",model_name="fake-model"'
    return text + "".join(
        f"vllm:request_prefill_{name}{{{labels}}} {amount}\n" for name, amount in (
            ("kv_computed_tokens_sum", tokens), ("kv_computed_tokens_count", requests),
            ("time_seconds_sum", seconds), ("time_seconds_count", requests),
        )) + f'vllm:prompt_tokens_by_source_total{{{labels},source="local_compute"}} {tokens}\n'


def test_fresh_timestamps_and_an_idle_second_engine_keep_the_rate(monkeypatch):
    def fresh(endpoint, text):
        now = int(telemetry.time.time() * 1000)
        return "".join(f"{line} {now}\n" for line in second_engine(endpoint, text).splitlines())

    assert {row["state"] for row in rows(run(monkeypatch, render=fresh)).values()} == {"measured"}


@pytest.mark.parametrize("offset", [-20, -1, 1, 20])
def test_counters_timestamped_outside_the_read_are_unavailable(monkeypatch, offset):
    # A caching exporter serves counters from before these prompts. A clock running ahead proves nothing either.
    def shifted(endpoint, text):
        stamp = int((telemetry.time.time() + offset) * 1000)
        return "".join(f"{line} {stamp}\n" for line in text.splitlines())

    for row in rows(run(monkeypatch, render=shifted)).values():
        assert row["state"] == "unavailable"
        assert "timestamped outside Giraffe's read" in row["reason"]


LABELS = 'engine="0",model_name="fake-model"'
STARTED = ["process_start_time_seconds", f"vllm:request_prefill_time_seconds_created{{{LABELS}}}",
           f"vllm:request_prefill_kv_computed_tokens_created{{{LABELS}}}",
           f'vllm:prompt_tokens_by_source_created{{{LABELS},source="local_compute"}}']


def test_one_server_process_keeps_the_rate(monkeypatch):
    started = "".join(f"{series} 1.798312291860405e+09\n" for series in STARTED)
    server_wide = rows(run(monkeypatch, render=lambda _, text: text + started))
    assert {row["state"] for row in server_wide.values()} == {"measured"}


@pytest.mark.parametrize("series", STARTED)
@pytest.mark.parametrize("later", [" 1.7983122919e+09", None])
def test_reads_from_different_server_processes_are_unavailable(monkeypatch, series, later):
    # The other process's counters fit this run, so only its start time tells them apart.
    def render(endpoint, text):
        when = " 1.7983e+09" if endpoint.totals["tokens"] < 5000 else later
        return text + f"{series}{when}\n" if when else text

    server_wide = rows(run(monkeypatch, render=render))
    assert server_wide[1024]["state"] == "measured"
    assert server_wide[2048]["reason"].startswith("vLLM's metrics came from different server processes")


@pytest.mark.parametrize(("label", "model"), [('model_name="other"', "other"), ('replica="a"', "unknown")])
def test_metrics_for_another_model_are_unavailable(monkeypatch, label, model):
    render = lines(lambda line: line.replace('model_name="fake-model"', label))
    for row in rows(run(monkeypatch, render=render)).values():
        assert row["state"] == "unavailable"
        assert row["reason"].startswith(f"vLLM's metrics are for model {model}, but the responses name fake-model.")


@pytest.mark.parametrize("names", [(None,) * 3, ("fake-model", "fake-model", "other")])
def test_every_response_must_name_the_metrics_model(monkeypatch, names):
    records = [r for r in run(monkeypatch).requests if r.scenario == "prefill_cold_1024"]
    tokens = sum(record.input_tokens - record.cached_prompt_tokens for record in records)
    reading = {"model": "fake-model", "requests": 3, "computed_tokens": tokens, "prefill_seconds": .01}
    assert server_wide_row(reading, records, 3)["state"] == "measured"
    records = [record.model_copy(update={"observed_model": name}) for record, name in zip(records, names, strict=True)]
    assert server_wide_row(reading, records, 3)["reason"] == "Not every response names the model in vLLM's metrics."


@pytest.mark.parametrize(("model", "label", "state"), [
    # The last three pairs differ, but look the same once redacted or while still escaped.
    ("company/sk-7B", "company/sk-7B", "measured"),
    ('My "Model"', r'My \"Model\"', "measured"),
    ("a\\b", r"a\\b", "measured"),
    ("company/sk-7B", "company/sk-72B", "unavailable"),
    ("[redacted]", "sk-72B", "unavailable"),
    (r"a\\b", r"a\\b", "unavailable"),
])
def test_only_the_exact_model_name_matches(monkeypatch, model, label, state):
    report = run(monkeypatch, target={"model": model}, render=lines(lambda line: line.replace("fake-model", label)))
    restored = RunReport.model_validate_json(report.model_dump_json())
    for shown_rows in (rows(report), shown(restored)):
        assert [row["state"] for row in shown_rows.values()] == [state] * 2
    assert "sk-72B" not in report.model_dump_json()


def test_requests_counted_for_several_models_are_unavailable(monkeypatch):
    # A gateway can publish several models' counters together, and their totals cannot be matched to responses.
    def render(endpoint, text):
        done = endpoint.totals["token_count"] // 3
        return second_engine(endpoint, text, tokens=done * 9, requests=done, seconds=done / 1000).replace(
            'engine="1",model_name="fake-model"', 'engine="1",model_name="other"')

    for row in rows(run(monkeypatch, render=render)).values():
        assert row["reason"] == "vLLM's metrics count requests for several models."


def test_an_idle_second_model_keeps_the_rate(monkeypatch):
    def render(endpoint, text):
        return second_engine(endpoint, text).replace('engine="1",model_name="fake-model"', 'engine="1",model_name="other"')

    assert {row["state"] for row in rows(run(monkeypatch, render=render)).values()} == {"measured"}


def test_tokens_without_a_request_are_unavailable(monkeypatch):
    def growing(endpoint, text):
        return second_engine(endpoint, text, tokens=endpoint.totals["tokens"] // 100)

    for row in rows(run(monkeypatch, render=growing)).values():
        assert row["reason"] == "vLLM's prefill time and token histograms cover different requests."


@pytest.mark.parametrize("timed", [True, False])
def test_every_engine_that_computed_tokens_needs_prefill_time(monkeypatch, timed):
    other = {"tokens": 0, "requests": 0, "seconds": 0}
    seen = []

    def alternate(change, timings):
        seen.append(None)
        if len(seen) % 2:
            other["tokens"] += change["tokens"]
            other["requests"] += 1
            other["seconds"] += change["seconds"] if timed else 0
            change.update(dict.fromkeys(change, 0))

    server_wide = rows(run(monkeypatch, add=alternate, render=lambda endpoint, text: second_engine(endpoint, text, **other)))
    for row in server_wide.values():
        if timed:
            assert row["tokens_per_second"] == pytest.approx(1000 / MS_PER_TOKEN)
        else:
            assert row["reason"] == "vLLM recorded computed tokens without any prefill time."


def test_a_rate_too_large_to_represent_is_unavailable(monkeypatch):
    for row in rows(run(monkeypatch, add=lambda change, _: change.update(seconds=1e-310))).values():
        assert (row["state"], row["reason"]) == ("unavailable", "vLLM recorded no usable prefill work for this length.")


def test_one_failed_read_ends_the_reads_so_requests_keep_their_time(monkeypatch):
    original, timeouts = telemetry.read_runtime_metrics, []

    async def hanging(config, target, url, timeout, parse_body):
        if getattr(parse_body, "func", None) is not telemetry._parse_vllm_prefill:
            return await original(config, target, url, timeout, parse_body)
        timeouts.append(timeout)
        await asyncio.sleep(timeout)
        return {"status": "connection_failure", "reason": "Statistics unavailable (TimeoutError)."}

    monkeypatch.setattr(telemetry, "read_runtime_metrics", hanging)

    async def scenario():
        with VLLMEndpoint() as endpoint:
            return await run_suite(config(
                endpoint, checks=["prefill"], max_duration_seconds=5, metrics_timeout_seconds=2,
                prefill={"input_tokens": [1024, 2048], "cold_repeats": 3}))

    report = run_virtual(monkeypatch, scenario(), exporter=True)
    assert timeouts == [2]
    # Every unique prompt and exact repeat still ran.
    assert [r.status for r in report.requests if "prefill" in r.check_ids].count("completed") == 8
    server_wide = rows(report)
    assert server_wide[1024]["reason"] == "Statistics unavailable (TimeoutError)."
    assert server_wide[2048]["reason"] == ("Giraffe stopped reading vLLM's metrics after a failed read. "
                                           "Statistics unavailable (TimeoutError).")


@pytest.mark.parametrize("missing", ["request_prefill_kv_computed", "request_prefill_time", "local_compute"])
def test_missing_counter_is_unavailable_with_the_version_needed(monkeypatch, missing):
    report = run(monkeypatch, render=lines(lambda line: None if missing in line else line))
    for row in rows(report).values():
        assert row["state"] == "unavailable"
        assert "vLLM 0.16.0 or later with statistics logging on" in row["reason"]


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
    # The altered row is consistent with itself, but not with the counters Giraffe read.
    entry["server_wide"]["prefill_seconds"] /= 2
    entry["server_wide"]["tokens_per_second"] *= 2
    report = RunReport.model_validate_json(report.model_dump_json())
    good = rows(report)[1024]

    _, lines = terminal_lines(report)
    reason = "Saved prompt processing evidence is inconsistent. Rerun the check."
    assert (0, f"Server-wide · 1,024 tokens: 20,000 tok/s pooled · {good['computed_tokens']:,} new tokens in 0.15 s "
               "over 3 unique prompts · vLLM metrics") in lines
    assert (0, f"Server-wide · 2,048 tokens: Unavailable · {reason}") in lines

    display = next(row for row in api_report(report)["checks"] if row["id"] == "prefill")
    run_render_checks(r"""
const saved = %s, html = renderCheck(saved, report([saved]));
assert.match(html, /<td>1,024 tokens<\/td><td>Server-wide<\/td><td>20,000 tok\/s pooled/);
assert.match(html, /<th>Prefill tok\/s<\/th>/);
assert.match(html, /Pooled over 3 unique prompts/);
assert.match(html, /<td>2,048 tokens<\/td><td>Server-wide<\/td><td>Unavailable/);
assert.match(html, /vLLM metrics · server-wide/);
assert.ok(html.includes(%s));
assert.ok(!html.includes('40,000 tok/s'));
""" % (json.dumps(display), json.dumps(reason)))


def test_saved_rates_need_the_requests_they_were_measured_on(monkeypatch):
    report = json.loads(run(monkeypatch).model_dump_json())
    first, second = [i for i, r in enumerate(report["requests"]) if r["scenario"] == "prefill_cold_1024"][-2:]
    report["requests"][second] = report["requests"][first]
    entries = shown(RunReport.model_validate(report))
    assert entries[1024]["reason"] == "Saved prompt processing evidence is inconsistent. Rerun the check."
    assert entries[2048]["state"] == "measured"


def shown(report):
    display = next(row for row in api_report(report)["checks"] if row["id"] == "prefill")
    return {entry["requested_input_tokens"]: entry["server_wide"] for entry in display["metrics"]["prefill"]["lengths"]}


@pytest.mark.parametrize("change", [
    {"requests": "3"}, {"computed_tokens": None}, {"prefill_seconds": 10**400}, {"prefill_seconds": float("nan")}, {}])
def test_unusable_saved_counters_are_unavailable(change):
    reading = {"requests": 3, "computed_tokens": 3000, "prefill_seconds": 1.0} | change if change else {}
    assert server_wide_row(reading, [], 3)["state"] == "unavailable"


@pytest.mark.parametrize("damaged", [5, [{}], {"1024": [{}], "2048": 5}, {"1024": {"reason": [5]}, "2048": {"requests": []}}])
def test_damaged_saved_counters_withhold_only_the_rate(monkeypatch, damaged):
    report = run(monkeypatch)
    report.observations["targets"][report.checks[0].target]["prefill_server_wide"] = damaged
    report = RunReport.model_validate_json(report.model_dump_json())
    display = next(row for row in api_report(report)["checks"] if row["id"] == "prefill")
    for entry in display["metrics"]["prefill"]["lengths"]:
        assert entry["server_wide"]["state"] == "unavailable"
        assert entry["conditions"]["cold"]["planned"] == 3
    _, lines = terminal_lines(report)
    assert (0, "Server-wide · 1,024 tokens: Unavailable · Saved prompt processing evidence is inconsistent. "
               "Rerun the check.") in lines
