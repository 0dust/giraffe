"""Deterministic report corpus for the explanation snapshot gate.

Every builder returns real reports: run_suite (or the multi-user executor) over the in-memory
clients or SimEndpoint on the virtual clock, journal recovery through ``recover_evidence``, or
the report helpers for record shapes a run cannot reach cheaply (a 65,537-read reply). The code
uses only API that also exists on origin/main, so the same corpus can be replayed against main.
"""

import asyncio
import contextlib
import tempfile
import types
from pathlib import Path

import pytest

from giraffe.models import CHECK_NAMES, RequestRecord, RunReport, Target
from giraffe.performance import build_performance
from giraffe.timing import TimingHealth


# --- report helpers (inlined so origin/main runs the same inputs) ---------------------------------

def record(identifier="a", start=0, end=1000, **updates):
    values = dict(id=identifier, target="t", fixture_id="test", scenario="generation", check_ids=["generation"],
                  started_at="2026-01-01T00:00:00Z", status="completed", valid=True,
                  dispatch_ms=start, completed_ms=end, elapsed_ms=end - start)
    values.update(updates)
    return RequestRecord(**values)


def report(records, *, config=None, **extra):
    extra["observations"] = {"client_timing_health": TimingHealth(0).snapshot(), **extra.get("observations", {})}
    return RunReport(run_id="test", started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:05Z",
                     overall="inconclusive", manifest={"config": config or {"targets": [{"name": "t"}]}},
                     requests=records, **extra)


def all_checks(value):
    value.manifest["effective_checks"] = {name: {} for name in CHECK_NAMES}
    return value


DEFAULT_CHECKS = ("access", "serving", "correctness", "first_output")
PACE_BASE = dict(stream=True, timing_schema=1, answer_reads=2, first_output_ms=10, last_output_ms=100, output_tokens=10,
                 completion_tokens=10, first_read_output_tokens=1, last_read_output_tokens=10)
TRUNC = dict(last_output_ms=None, answer_reads=0, read_timestamps_truncated=True, answer_chars=70000, output="x")


def issue_report(*, selected=DEFAULT_CHECKS, **updates):
    values = dict(stream=True, timing_schema=1, first_output_ms=10, answer_reads=1,
                  completion_tokens=None, output_tokens=None, input_tokens=None)
    values.update(updates)
    records = [record(str(i), start=i * 1000, end=i * 1000 + 100, scenario="correctness_c1",
                      check_ids=["correctness", "first_output"], **values) for i in range(5)]
    value = report(records, config={"targets": [{"name": "t"}], "checks": list(selected), "stream": values.get("stream", True)})
    value.manifest["effective_checks"] = {check: {} for check in selected}
    return value


def identity_report(check="load", pattern="concurrent", completion="late"):
    end = 1500 if completion == "late" else 500
    r = record(check_ids=[check], scenario=f"{check}_c1", stream=True, timing_schema=1, end=end, first_output_ms=10,
               scheduled_ms=0 if pattern == "constant" else None,
               load_point=({"point_id": "load_c1", "source": "primary", "pattern": pattern} if check == "load" else None),
               workload={"pattern": pattern} if check == "load" else {})
    transitions = [dict(stage_id="send", kind="arrival_rate" if pattern == "constant" else "concurrency", start_ms=0, end_ms=1000,
                        check_id=check, **({"intended_rate_rps": 1} if pattern == "constant" else {"intended_concurrency": 1})),
                   dict(stage_id="drain", kind="drain", start_ms=1000, end_ms=2000, check_id=check)]
    return all_checks(report([r], config={"targets": [{"name": "t"}], "checks": list(CHECK_NAMES)},
                             observations={"targets": {"t": {"schedule_transitions": transitions}}}))


def load_rows(target, shape, offset, ends, **extra):
    timing = dict(check_ids=["load"], scenario=f"load_{shape}", stream=True, timing_schema=1, first_output_ms=10,
                  client_preparation_ms=1, client_wait_ms=2, dispatch_lag_ms=3, traffic_class=shape,
                  load_point={"point_id": f"load_{shape}", "source": "primary", "pattern": "constant", "shape": shape},
                  workload={"pattern": "constant"})
    timing.update(extra)
    return [record(f"{target}-{shape}-{i}", target=target, start=offset + s, end=offset + e, scheduled_ms=offset + s, **timing)
            for i, (s, e) in enumerate(ends)]


def recovered(records, config=None):
    from giraffe.evidence import EvidenceWriter, recover_evidence
    config = config or {"targets": [{"name": "t"}], "checks": ["generation"], "stream": True}
    with tempfile.TemporaryDirectory() as directory:
        writer = EvidenceWriter(Path(directory), {"config": config}, run_id="pending")
        for r in records:
            writer.record_finished(r.model_copy(update={"sent": True}))
        writer.close()
        return recover_evidence(Path(directory), {"run_id": "pending"})


# --- real runs on the virtual clock ---------------------------------------------------------------

@contextlib.contextmanager
def _patched():
    with pytest.MonkeyPatch.context() as mp:
        # One fixed timeline: no seeded schedule permutation or endpoint jitter.
        mp.delenv("GIRAFFE_SCHEDULE_SEED", raising=False)
        mp.delenv("GIRAFFE_SIM_JITTER_SEED", raising=False)
        yield mp


def virtual(make, client=None):
    from giraffe import clock, runner
    from tests.virtual_clock import run_virtual
    with _patched() as mp:
        if client is not None:
            mp.setattr(runner, "LLMClient", client)
            # The in-memory load Client times itself; put it on the run's virtual clock.
            mp.setattr("tests.test_concurrent_load.time", types.SimpleNamespace(monotonic=clock.monotonic))
        return run_virtual(mp, make())


def slow_client(delay, failure=False):
    from tests.test_concurrent_load import Client

    class Slow(Client):
        def __init__(self, target, config, *, max_connections=None):
            super().__init__(failure=failure)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def execute(self, spec, **kwargs):
            if not spec.scenario.startswith("load_calibration_"):
                await asyncio.sleep(delay)
            return await super().execute(spec, **kwargs)
    return Slow


def load_config(endpoint=None, *, rates=(10, 20), concurrent=False, levels=(1, 2), constant=True, poisson=False, seconds=.2,
                timeout=None, bursts=None, **extra):
    from tests.test_concurrent_load import TARGET, configuration, short_windows
    values = dict(extra)
    if endpoint is not None:
        values["targets"] = [{**TARGET, "url": endpoint.url, "model": "fake-model"}]
    if timeout is not None:
        values["request_timeout_seconds"] = timeout
    c = configuration(load={"patterns": {"concurrent": {"enabled": concurrent, "levels": list(levels)},
                                         "constant": {"enabled": constant}, "poisson": {"enabled": poisson, "seed": 7},
                                         "rates": list(rates), **({"bursts": bursts} if bursts else {})}}, **values)
    if timeout is not None:
        c.load_test.request_timeout_seconds = timeout
    return short_windows(c, seconds)


def mu_config(endpoint=None, *, rps=20, activation=.1, bursts=False, duration=.2, **update):
    from tests.test_multi_user import settings
    from tests.test_multi_user_scenarios import PROFILE
    arrivals = {"requests_per_second": rps, "activations": {"user-02": activation}}
    if bursts:
        arrivals["bursts"] = [{"user_id": "user-01", "at_seconds": .05, "requests": 3}]
    cfg = settings(levels=[2], scenarios=["arrivals"], duration_seconds=duration, profile=PROFILE, arrivals=arrivals)
    update.setdefault("concurrency", 8)
    if endpoint is not None:
        update["targets"] = [Target(name="service", model="fake-model", url=endpoint.url)]
    return cfg.model_copy(update=update)


def sim_load(first_token_delay, chunk_delay=.005, cached_tokens=None, **kw):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint

    async def run():
        with SimEndpoint(first_token_delay=first_token_delay, chunk_delay=chunk_delay, cached_tokens=cached_tokens) as endpoint:
            return await runner.run_suite(load_config(endpoint, **kw))
    return virtual(run)


def sim_mu(first_token_delay, chunk_delay=.005, **kw):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint

    async def run():
        with SimEndpoint(first_token_delay=first_token_delay, chunk_delay=chunk_delay) as endpoint:
            return await runner.run_suite(mu_config(endpoint, **kw))
    return virtual(run)


def fake_mu(delay, **kw):
    from giraffe import runner
    from tests.test_runner import FakeClient

    class Slow(FakeClient):
        pass
    Slow.delay = delay
    return virtual(lambda: runner.run_suite(mu_config(**kw)), Slow)


def executor_mu(delay, *, rps, activation, bursts, duration):
    """s2: the multi-user executor driven directly, report assembled as the runner does."""
    from giraffe import runner
    from giraffe.multi_user import execute, result
    from tests.test_runner import FakeClient

    class Slow(FakeClient):
        pass
    Slow.delay = delay

    async def run():
        cfg = mu_config(rps=rps, activation=activation, bursts=bursts, duration=duration)
        state = runner._Run(cfg, None, None)
        target = cfg.targets[0]
        await execute(state, target, Slow(target, cfg))
        check = result(state, target)
        return RunReport(run_id="arrivals", suite_version="test", overall=check.status, started_at="2026-01-01T00:00:00Z",
                         finished_at="2026-01-01T00:00:01Z", manifest={"config": cfg.model_dump(mode="json")},
                         requests=state.records, checks=[check],
                         observations={"targets": {target.name: state.observations[target.name]}})
    return virtual(run)


def client_load(delay, failure=False, **kw):
    from giraffe import runner
    return virtual(lambda: runner.run_suite(load_config(**kw)), slow_client(delay, failure))


def sessions_run():
    from giraffe import runner
    from giraffe.models import SessionWorkload
    from tests.sim_endpoint import SimEndpoint
    from tests.test_workloads import config
    turns = [f"Copy exactly, with no extra text:\nword {i}." for i in range(4)]

    async def run():
        with SimEndpoint(first_token_delay=.01, chunk_delay=.01) as endpoint:
            return await runner.run_suite(config(endpoint, checks=["sessions"], sessions={
                "profile": "performance", "modes": ["live"], "sessions": 2, "concurrency": 2, "max_tokens": 32,
                "workloads": [SessionWorkload(name=name, turns=turns) for name in ("coding", "essay")]}))
    return virtual(run)


def recover_run(value):
    return recovered(value.requests, value.manifest["config"])


# --- scenario groups ------------------------------------------------------------------------------

def s1_load():
    for constant, poisson, delay, concurrent in [(True, True, .25, False), (True, False, .25, False), (True, False, .45, False),
                                                 (False, False, .25, True), (True, True, .25, True), (True, False, .25, True)]:
        yield (f"s1_load_c{int(constant)}p{int(poisson)}d{delay}k{int(concurrent)}",
               client_load(delay, constant=constant, poisson=poisson, concurrent=concurrent, timeout=3))


def s2_multiuser():
    for delay, activation, bursts, rps, duration in [(.15, .1, True, 20, .2), (.15, .1, False, 20, .2), (.06, .1, False, 20, .2),
                                                     (.15, .19, False, 5, .2), (.35, .1, False, 20, .2), (.15, .1, True, 2, .2)]:
        yield (f"s2_mu_d{delay}a{activation}b{int(bursts)}r{rps}",
               executor_mu(delay, rps=rps, activation=activation, bursts=bursts, duration=duration))


def s3_stop():
    for delay, max_duration, max_requests in [(.35, .25, None), (.35, .15, None), (.15, .12, None), (.15, None, 3)]:
        yield (f"s3_stop_d{delay}m{max_duration}n{max_requests}",
               fake_mu(delay, max_duration_seconds=max_duration, max_requests=max_requests))


def s4_sim():
    for delay, max_duration, timeout, stream in [(.35, .25, 2, True), (.35, .15, 2, True), (.35, None, .12, True),
                                                 (.15, None, 2, False), (.35, .25, 2, False)]:
        yield (f"s4_musim_d{delay}m{max_duration}t{timeout}s{int(stream)}",
               sim_mu(delay, max_duration_seconds=max_duration, request_timeout_seconds=timeout, stream=stream))


def s5_load_sim():
    for delay, timeout, stream, max_duration in [(.5, .3, True, 10), (.5, .3, False, 10), (.25, 2, True, 10), (.5, 2, True, .55)]:
        yield (f"s5_loadsim_d{delay}t{timeout}s{int(stream)}m{max_duration}",
               sim_load(delay, timeout=timeout, stream=stream, max_duration_seconds=max_duration))


def s6_mu_rows():
    for delay in (.05, .15):
        yield f"s6_murows_d{delay}", sim_mu(delay, bursts=True)


def s7_truncated_mix():
    truncated = record("trunc", start=20000, end=20900, stream=True, timing_schema=1, first_output_ms=10,
                       output_tokens=70000, completion_tokens=70000, **TRUNC)
    for kind in ("buffered", "tool_only"):
        if kind == "buffered":
            rows = [record(f"b{i}", start=i * 1000, end=i * 1000 + 500, stream=True, timing_schema=1, first_output_ms=400,
                           last_output_ms=400, answer_reads=1, answer_read_timestamps_ms=[400], answer_chars=80, output="x" * 80,
                           output_tokens=20, completion_tokens=20) for i in range(9)]
        else:
            rows = [record(f"t{i}", start=i * 1000, end=i * 1000 + 500, stream=True, timing_schema=1, first_output_ms=None,
                           last_output_ms=None, answer_chars=0, output_tokens=5, completion_tokens=5,
                           tool_calls=[{"id": "c", "function": {"name": "f", "arguments": "{}"}}]) for i in range(9)]
        yield f"s7_trunc_{kind}", report(rows + [truncated], config={"targets": [{"name": "t"}], "checks": ["generation"], "stream": True})


def s8_bursts():
    for constant in (False, True):
        yield f"s8_bursts_c{int(constant)}", client_load(.3, constant=constant, rates=[10], seconds=1, timeout=3,
                                                         bursts={"enabled": True, "size": 3, "first_seconds": 0, "gap_seconds": .1})


def s9_recovered():
    for timeout in (.3, 2):
        live = sim_load(.5, concurrent=True, timeout=timeout)
        yield f"s9_recovered_t{timeout}", recover_run(live)


def s10_fills():
    yield "s10_load_timeout_midstream", sim_load(.02, chunk_delay=.08, timeout=.3)
    yield "s10_mu_maxduration", sim_mu(.02, chunk_delay=.08, max_duration_seconds=.25, request_timeout_seconds=2)


def s11_bycause():
    variants = [{"completion_tokens": None, "output_tokens": None}, {"output_tokens": 1, "completion_tokens": 1},
                {"answer_reads": 1}, {"first_read_output_tokens": None}, {"output_tokens": None}, {"last_output_ms": 10},
                {"stream": False}]
    rows = [record(f"{i}-{j}", start=i * 1000 + j * 100, end=i * 1000 + j * 100 + 90, **{**PACE_BASE, **v})
            for i, v in enumerate(variants) for j in range(2 + (i == 0))]
    yield "s11_bycause", report(rows, config={"targets": [{"name": "t"}], "checks": ["generation"], "stream": True})


def s12_multi():
    recs, obs = [], {}
    for target, offset in (("a", 0), ("b", 5000)):
        trans = []
        for shape, base in (("short_short", 0), ("long_long", 2000)):
            o = offset + base
            recs += load_rows(target, shape, o, [(0, 1200), (500, 1400), (1100, 1900)])
            trans += [dict(stage_id=f"load_{shape}", kind="arrival_rate", start_ms=o, end_ms=o + 1000, check_id="load", intended_rate_rps=2),
                      dict(stage_id=f"load_{shape}_r4", kind="arrival_rate", start_ms=o + 1000, end_ms=o + 2000, check_id="load",
                           intended_rate_rps=4)]
        obs[target] = {"schedule_transitions": trans}
    yield "s12_multi", all_checks(report(recs, config={"targets": [{"name": "a"}, {"name": "b"}], "checks": list(CHECK_NAMES)},
                                         observations={"targets": obs}))


def s13_corpus():
    from tests.performance_fixture import synthetic_report_1000
    yield "s13_issue_default", issue_report()
    yield "s13_synthetic1000", synthetic_report_1000()
    for k, v in [("stream_off", {"stream": False}), ("single", {"answer_reads": 1}),
                 ("nousage", {"output_tokens": None, "completion_tokens": None}), ("short", {"output_tokens": 1, "completion_tokens": 1}),
                 ("final_only", {"first_read_output_tokens": None}), ("failed", {"valid": False, "status": "failed"}),
                 ("timeout", {"valid": False, "status": "timeout"}),
                 ("tool", {"tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{}"}}]})]:
        yield "s13_pace_" + k, issue_report(**{**PACE_BASE, **v})
    for check, pattern, completion in [("load", "concurrent", "late"), ("load", "constant", "late"), ("load", "constant", "early"),
                                       ("sessions", "concurrent", "late"), ("correctness", "concurrent", "early")]:
        yield f"s13_identity_{check}_{pattern}_{completion}", identity_report(check, pattern, completion)


def s14_norecorded():
    for stream in (True, False):
        r = record(check_ids=["load"], scenario="load_c1", stream=stream, timing_schema=1, end=1500, first_output_ms=10,
                   first_token_ms=10 if stream else None, client_preparation_ms=1,
                   load_point={"point_id": "load_c1", "source": "primary", "pattern": "concurrent"}, workload={"pattern": "concurrent"})
        transitions = [dict(stage_id="send", kind="concurrency", start_ms=0, end_ms=1000, check_id="load", intended_concurrency=1),
                       dict(stage_id="drain", kind="drain", start_ms=1000, end_ms=2000, check_id="load")]
        yield f"s14_bydesign_s{int(stream)}", all_checks(report([r], config={"targets": [{"name": "t"}], "checks": list(CHECK_NAMES),
                                                                          "stream": stream},
                                                             observations={"targets": {"t": {"schedule_transitions": transitions}}}))


def many_stage(n, per=10, late=True, failed=False, targets=1):
    recs, obs = [], {}
    for t in range(targets):
        trans = []
        for s in range(n):
            for i in range(per):
                st = s * 1000 + i * (1000 // per)
                extra = dict(status="failed", valid=False, client_preparation_ms=None, error="client failure (OSError)") if failed else {}
                recs += [r.model_copy(update={"id": f"{t}-{s}-{i}", **extra})
                         for r in load_rows(f"t{t}", "short_short", 0, [(st, st + (1500 if late else 20))])]
            trans.append(dict(stage_id=f"load_short_short_r{s + 1}", kind="arrival_rate", start_ms=s * 1000, end_ms=(s + 1) * 1000,
                              check_id="load", intended_rate_rps=s + 1))
        obs[f"t{t}"] = {"schedule_transitions": trans}
    return all_checks(report(recs, config={"targets": [{"name": f"t{t}"} for t in range(targets)], "checks": list(CHECK_NAMES)},
                             observations={"targets": obs}))


def s15_s16_stages():
    yield "s15_many_stage4", many_stage(4)
    yield "s16_failed_stages", many_stage(4, per=3, late=False, failed=True, targets=2)


def s17_cross_cohort():
    bad = [r.model_copy(update={"status": "failed", "valid": False, "client_preparation_ms": None, "error": "client failure (OSError)"})
           for r in load_rows("a", "short_short", 0, [(0, 300), (500, 800), (1100, 1900)])]
    good = load_rows("a", "long_long", 2000, [(0, 300), (500, 800), (1100, 1900)])
    trans = [dict(stage_id="load_short_short", kind="arrival_rate", start_ms=0, end_ms=2000, check_id="load", intended_rate_rps=2),
             dict(stage_id="load_long_long", kind="arrival_rate", start_ms=2000, end_ms=4000, check_id="load", intended_rate_rps=2)]
    yield "s17_cross_cohort", all_checks(report(bad + good, config={"targets": [{"name": "a"}], "checks": list(CHECK_NAMES)},
                                                observations={"targets": {"a": {"schedule_transitions": trans}}}))


def s18_mixed_kind():
    v = {"ns": {"stream": False}, "trunc": TRUNC, "single": {"answer_reads": 1}, "short": {"output_tokens": 1, "completion_tokens": 1},
         "nousage": {"output_tokens": None, "completion_tokens": None}}
    for mix in [{"ns": 6, "trunc": 4}, {"ns": 4, "trunc": 6}, {"ns": 5, "trunc": 5}, {"ns": 3, "trunc": 3, "single": 2, "short": 2},
                {"single": 1, "short": 1, "nousage": 1, "trunc": 7}]:
        rows, i = [], 0
        for k, n in mix.items():
            for _ in range(n):
                rows.append(record(str(i), start=i * 1000, end=i * 1000 + 900, **{**PACE_BASE, **v[k]}))
                i += 1
        yield "s18_mix_" + "_".join(f"{k}{n}" for k, n in mix.items()), report(
            rows, config={"targets": [{"name": "t"}], "checks": ["generation"], "stream": True})


def s19_sim_runs():
    yield "s19_load_late", sim_load(.25, concurrent=True, poisson=True, timeout=2)
    yield "s19_load_timeout", sim_load(.5, poisson=True, timeout=.3)
    yield "s19_mu_late", sim_mu(.15, bursts=True)
    yield "s19_mu_stop", sim_mu(.35, bursts=True, max_duration_seconds=.25)


def review_repros():
    # Client failures in a sustained Load window (simulated OSError on every request).
    yield "rv_client_failures", client_load(.05, failure=True, rates=[10], timeout=3)
    # Concurrent conversations, 2 sessions x 4 turns.
    yield "rv_sessions_2x4", sessions_run()
    # 65,537-read truncated replies, live and recovered.
    truncated = [record(str(i), start=i * 1000, end=i * 1000 + 900, stream=True, timing_schema=1, first_output_ms=10,
                        output_tokens=70000, completion_tokens=70000, **TRUNC) for i in range(3)]
    yield "rv_truncated", report(truncated, config={"targets": [{"name": "t"}], "checks": ["generation"], "stream": True})
    yield "rv_truncated_recovered", recovered(truncated)
    # Journal-recovered report with complete replies.
    yield "rv_recovered", recovered([record(str(i), start=i * 1000, end=i * 1000 + 100, stream=True, timing_schema=1, first_output_ms=10,
                                            last_output_ms=50, answer_reads=3, answer_chars=4, output="abcd") for i in range(3)])
    # 1 s Load stage at 2 requests/s, both replies finish in Drain.
    yield "rv_drain_landing", sim_load(1.1, rates=[2], seconds=1, timeout=5)
    # Recorded landings of a stage's late replies: Drain, the next stage, split, a hidden zero-dispatch stage.
    for landing in ("drain", "next_stage", "split", "hidden_stage"):
        yield f"rv_landing_{landing}", landing_report(landing)
    # Multi-user 2 -> 4 requests/s with late replies landing in the next stage.
    yield "rv_mu_2to4", sim_mu(.6, rps=1, activation=1, duration=2)
    # Staggered multi-user: second user activates at 0.2 s; the 2 requests/s stage dispatches nothing.
    yield "rv_mu_staggered", sim_mu(.5, rps=1, activation=.2, duration=.9)


def landing_report(landing):
    ends = {"drain": (1200, 1400), "next_stage": (1200, 1400), "split": (1200, 2200), "hidden_stage": (1200, 1400)}[landing]
    timing = dict(check_ids=["load"], scenario="load_c1", stream=True, timing_schema=1, first_output_ms=10,
                  client_preparation_ms=1, client_wait_ms=2, dispatch_lag_ms=3,
                  load_point={"point_id": "load_c1", "source": "primary", "pattern": "constant"}, workload={"pattern": "constant"})
    records = [record(str(i), start=i * 500, end=end, scheduled_ms=i * 500, **timing) for i, end in enumerate(ends)]
    if landing == "drain":
        transitions = [dict(stage_id="send", kind="arrival_rate", start_ms=0, end_ms=1000, check_id="load", intended_rate_rps=2),
                       dict(stage_id="drain", kind="drain", start_ms=1000, end_ms=2000, check_id="load")]
    elif landing == "hidden_stage":
        transitions = [dict(stage_id="send", kind="arrival_rate", start_ms=0, end_ms=1000, check_id="load", intended_rate_rps=1),
                       dict(stage_id="load_c1", kind="arrival_rate", start_ms=1000, end_ms=2000, check_id="load", intended_rate_rps=2)]
    else:
        records.append(record("2", start=1500, end=2500, scheduled_ms=1500, **timing))
        transitions = [dict(stage_id="send", kind="arrival_rate", start_ms=0, end_ms=1000, check_id="load", intended_rate_rps=2),
                       dict(stage_id="send2", kind="arrival_rate", start_ms=1000, end_ms=2000, check_id="load", intended_rate_rps=4),
                       dict(stage_id="drain", kind="drain", start_ms=2000, end_ms=3000, check_id="load")]
    return all_checks(report(records, config={"targets": [{"name": "t"}], "checks": list(CHECK_NAMES)},
                             observations={"targets": {"t": {"schedule_transitions": transitions}}}))


def new_findings():
    # (a) 1 s Load stage at 2 requests/s, both replies in Drain, usage prompt_tokens=0 / cached_tokens=0.
    base = sim_load(1.1, rates=[2], seconds=1, timeout=5, cached_tokens=0)
    zero = base.model_copy(update={"requests": [r.model_copy(update={"input_tokens": 0, "cached_prompt_tokens": 0})
                                                if r.input_tokens is not None else r for r in base.requests]})
    yield "nf_cache_zero_denominator", zero
    # Control: the same run with a measured 0% cached share (nonzero prompt, zero cached tokens).
    yield "nf_cache_measured_zero", base
    # (b) Two rates, 1 s stages at 2 and 4 requests/s, 1.1 s first-token delay: Goodput is point-scoped.
    yield "nf_goodput_two_rates", sim_load(1.1, rates=[2, 4], seconds=1, timeout=5)
    # (c) 65,537 reasoning reads then one answer token, normal stop: the producer records short_answer.
    short = [record(f"s{i}", start=i * 1000, end=i * 1000 + 900, stream=True, timing_schema=1, first_output_ms=800,
                    output_tokens=1, completion_tokens=65538, reasoning_tokens=65537, first_reasoning_ms=10,
                    answer_chars=1, output="4", reasoning="r" * 10, finish_reason="stop",
                    last_output_ms=None, answer_reads=0, read_timestamps_truncated=True) for i in range(3)]
    yield "nf_truncated_short_answer", report(short, config={"targets": [{"name": "t"}], "checks": ["generation"], "stream": True})
    # Control: a multi-token reply whose truncated timestamps really lose the interval it needs.
    yield "nf_truncated_multi_token", report(
        [record(f"m{i}", start=i * 1000, end=i * 1000 + 900, stream=True, timing_schema=1, first_output_ms=10, output_tokens=70000,
                completion_tokens=70000, **TRUNC) for i in range(3)],
        config={"targets": [{"name": "t"}], "checks": ["generation"], "stream": True})


GROUPS = (s1_load, s2_multiuser, s3_stop, s4_sim, s5_load_sim, s6_mu_rows, s7_truncated_mix, s8_bursts, s9_recovered, s10_fills,
          s11_bycause, s12_multi, s13_corpus, s14_norecorded, s15_s16_stages, s17_cross_cohort, s18_mixed_kind, s19_sim_runs,
          review_repros, new_findings)


def scenarios():
    for group in GROUPS:
        yield from group()


def unavailable_rows(value):
    """Every unavailable metric row of every target and offered window: key -> [state, cause, reason, action]."""
    out = {}
    targets = list(dict.fromkeys([t.get("name") for t in value.manifest.get("config", {}).get("targets", []) if t.get("name")]
                                 + [r.target for r in value.requests]))
    for target in targets:
        for window in build_performance(value, target=target)["targets"][0]["windows"]:
            rows = build_performance(value, target=target, window=window["id"])["targets"][0]["summaries"][window["id"]]["metrics"]
            for key, row in rows.items():
                if row["value"] is None:
                    out[f"{target}|{window['id']}|{key}"] = [row.get("state"), row.get("cause"), row.get("reason"), row.get("action")]
    return out


def snapshot():
    return {name: unavailable_rows(value) for name, value in scenarios()}
