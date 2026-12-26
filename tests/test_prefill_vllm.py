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
    assert {row["state"] for row in rows(run(monkeypatch, render=without_source_counter)).values()} == {"measured"}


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
    assert "vLLM's metrics count 0 cached prompt tokens while its responses report" in server_wide[2048]["reason"]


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
    (lines(lambda line: line.replace("\n", " 1609459200000\n")),
     "The metrics endpoint returned stale vLLM prefill series."),
])
def test_unusable_series_are_unavailable(monkeypatch, render, reason):
    for row in rows(run(monkeypatch, render=render)).values():
        assert row["state"] == "unavailable"
        assert row["reason"].endswith(reason)


UNVERIFIED = ("vLLM's count of locally computed prompt tokens is missing from a metrics read, "
              "so its token histogram cannot be checked.")


def with_line(line):
    return lambda endpoint, text: f"{line}\n" + without_source_counter(endpoint, text)


@pytest.mark.parametrize("render", [
    lines(lambda line: None if 'source="local_compute"' in line else line),
    with_line("# TYPE vllm:prompt_tokens_by_source_total counter"),
    # OpenMetrics declares the family without the sample's suffix.
    with_line("# TYPE vllm:prompt_tokens_by_source counter"),
    with_line("# HELP vllm:prompt_tokens_by_source"),
])
def test_a_decode_worker_cannot_hide_behind_a_missing_local_counter(monkeypatch, render):
    for row in rows(run(monkeypatch, add=decode_worker, render=render)).values():
        assert row["reason"].endswith(UNVERIFIED)


@pytest.mark.parametrize("line", [
    "# HELP vllm:other See vllm:prompt_tokens_by_source_total for sources.",
    'other_metric{note="vllm:prompt_tokens_by_source_total"} 1',
    "# TYPE vllm:prompt_tokens_by_source_and_tier counter",
])
def test_mentioning_the_source_counter_does_not_require_it(monkeypatch, line):
    assert {row["state"] for row in rows(run(monkeypatch, render=with_line(line))).values()} == {"measured"}


def own_reads(monkeypatch, shown, *, background=False):
    """Show the source counter only in these reads by the check, and in every background scrape if asked."""
    original, latest, reads = telemetry._parse_vllm_prefill, {}, []

    def render(endpoint, text):
        latest.update(shown=text, hidden=without_source_counter(endpoint, text))
        return latest["shown" if background else "hidden"]

    def parse(body, target, config):
        reads.append(None)
        return original(latest["shown" if len(reads) - 1 in shown else "hidden"].encode(), target, config)

    monkeypatch.setattr(telemetry, "_parse_vllm_prefill", parse)
    return render, reads


# The check reads twice per length: before and after its unique prompts.
@pytest.mark.parametrize(("shown", "reasons", "count"), [
    ((), [None, None], 4),
    ((0, 1, 2, 3), [None, None], 4),
    ((0,), [UNVERIFIED, UNVERIFIED], 2),
    ((0, 1), [None, UNVERIFIED], 3),
    ((0, 1, 2), [None, UNVERIFIED], 4),
    ((2, 3), [UNVERIFIED, None], 4),
    ((3,), [UNVERIFIED, UNVERIFIED], 4),
])
def test_one_sight_of_the_source_counter_makes_every_length_need_it(monkeypatch, shown, reasons, count):
    render, reads = own_reads(monkeypatch, shown)
    server_wide = rows(run(monkeypatch, render=render))
    for row, reason in zip(server_wide.values(), reasons, strict=True):
        assert row["state"] == ("unavailable" if reason else "measured")
        assert (row["reason"] or "").endswith(reason or "")
    # An unverifiable read ends the reads.
    assert len(reads) == count


def test_the_source_counter_in_background_telemetry_counts(monkeypatch):
    render, reads = own_reads(monkeypatch, (), background=True)
    report = run(monkeypatch, add=decode_worker, render=render)
    assert all(row["reason"].endswith(UNVERIFIED) for row in rows(report).values())
    assert len(reads) == 1


def test_an_opening_read_counts_when_its_length_never_finishes(monkeypatch):
    render, _ = own_reads(monkeypatch, (2,))

    async def scenario():
        def fail_long_prompts(payload):
            endpoint.mode = "http_error" if len(payload["messages"][-1]["content"]) > 6000 else "healthy"
            return 0

        with VLLMEndpoint(response_delay=fail_long_prompts, render=render) as endpoint:
            return await run_suite(config(endpoint, checks=["prefill"], stop_after_errors=1, prefill={
                "input_tokens": [1024, 2048], "cold_repeats": 3}))

    report = run_virtual(monkeypatch, scenario(), exporter=True)
    assert rows(report)[1024]["reason"] == UNVERIFIED
    assert rows(report)[2048]["reason"] == "The run stopped before this length finished."


def test_evidence_after_the_measurement_withholds_a_saved_rate(monkeypatch):
    render, _ = own_reads(monkeypatch, ())
    report = run(monkeypatch, render=render)
    observation = report.observations["targets"][report.checks[0].target]
    observation["serving_telemetry"]["snapshots"][-1]["samples"].append({"family": "prompt_tokens_by_source"})
    _, lines = terminal_lines(RunReport.model_validate_json(report.model_dump_json()))
    assert (0, "Server-wide · 1,024 tokens: Unavailable · Saved prompt processing evidence is inconsistent. "
               "Rerun the check.") in lines


def second_engine(endpoint, text, tokens=0, requests=0, seconds=0):
    return without_source_counter(endpoint, text) + "".join(
        f'vllm:request_prefill_{name}{{engine="1",model_name="m"}} {amount}\n' for name, amount in (
            ("kv_computed_tokens_sum", tokens), ("kv_computed_tokens_count", requests),
            ("time_seconds_sum", seconds), ("time_seconds_count", requests)))


def test_fresh_timestamps_and_an_idle_second_engine_keep_the_rate(monkeypatch):
    def fresh(endpoint, text):
        now = int(telemetry.time.time() * 1000)
        return "".join(f"{line} {now}\n" for line in second_engine(endpoint, text).splitlines())

    assert {row["state"] for row in rows(run(monkeypatch, render=fresh)).values()} == {"measured"}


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
        if parse_body is not telemetry._parse_vllm_prefill:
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


@pytest.mark.parametrize("missing", ["request_prefill_kv_computed", "request_prefill_time"])
def test_missing_histogram_is_unavailable_with_the_version_needed(monkeypatch, missing):
    report = run(monkeypatch, render=lines(lambda line: None if missing in line else line))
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


@pytest.mark.parametrize("change", [
    {"requests": "3"}, {"computed_tokens": None}, {"prefill_seconds": 10**400}, {"prefill_seconds": float("nan")}, {}])
def test_unusable_saved_counters_are_unavailable(change):
    reading = {"requests": 3, "computed_tokens": 3000, "prefill_seconds": 1.0} | change if change else {}
    assert server_wide_row(reading, [], 3, reports_sources=False)["state"] == "unavailable"
