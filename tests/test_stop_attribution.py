"""A stop names what caused it: memory, a shutdown or the user, on every surface (#224)."""

import asyncio
import json
import re
import signal
import threading

import httpx
import pytest

from giraffe import conditions, judging, reason_codes as rc, runner, states, summary_model, web
from giraffe.evidence import EvidenceWriter, recover_evidence
from giraffe.models import RunReport, Target
from giraffe.stop_cause import StopSignal
from tests.test_runner import (FakeClient, client as client, config, judge_summary, judged_pack_config,
                               load_config)
from tests.test_stop_cause_contract import wait_event
from tests.test_ux_results import run_render_checks
from tests.test_web import browser, finished, start
from tests.virtual_clock import run_virtual

SERVER_REALTIME = pytest.mark.realtime(reason="drives the web app's real run threads, held at events; no asserted durations")
OVER_LIMIT = 2 * 1024**2


class Shutdown(StopSignal):
    """The stop event a shutting-down server or a SIGTERM hands to the runner."""
    kind = "shutdown"


class UserStop(StopSignal):
    kind = "user"


@pytest.fixture
def current_run(monkeypatch):
    """The live ``_Run`` of the suite under test."""
    current, initialize = {}, runner._Run.__init__

    def capture(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        current["run"] = self
    monkeypatch.setattr(runner._Run, "__init__", capture)
    return current


def published_texts(report):
    return json.dumps({key: report[key] for key in ("checks", "requests", "conditions", "abort_reason")}
                      | {"targets": report["observations"]["targets"]})


# --- 1. Inference limits do not decide a stop after inference ---

@pytest.mark.parametrize("finished_inference,limit,expected,limits_reached", [
    (True, "deadline", "memory", set()),
    (False, "deadline", "duration", {"max_duration_seconds"}),
    (True, "errors", "memory", set()),
    (False, "errors", "error_threshold", set()),
])
def test_memory_stop_after_inference_ignores_inference_limits(finished_inference, limit, expected, limits_reached):
    run = runner._Run(config(max_memory_mb=1), None, None)
    run.rss_at_start_bytes = 1
    run.inference_finished = finished_inference
    if limit == "deadline":
        run.deadline = 0
    else:
        run.errors = run.config.stop_after_errors
    run.memory_sample(OVER_LIMIT)
    assert run.stop_cause.kind == expected
    assert run.limits_reached == limits_reached


@pytest.mark.parametrize("phase,expected", [("judging", "memory"), ("final_sample", "duration")])
def test_memory_overflow_past_the_deadline_follows_the_phase(monkeypatch, client, current_run, phase, expected):
    from giraffe import resources

    monkeypatch.setattr(resources, "current_rss_bytes", lambda: 1)
    settings = judged_pack_config(checks=["correctness"], max_memory_mb=1, max_duration_seconds=5)
    past_deadline = settings.max_duration_seconds + 1

    async def evaluate(config, records, specs, *, stop_event, progress, **kwargs):
        if phase == "judging":
            await asyncio.sleep(past_deadline)
            current_run["run"].memory_sample(OVER_LIMIT)
            await stop_event.wait()
            return judge_summary(records, stopped="cancelled")
        return judge_summary(records)

    set_phase = runner.PhaseSampler.set_phase

    def last_traffic_sample(sampler, name):
        # The sample is taken as traffic ends, before the runner declares inference finished.
        if phase == "final_sample" and name == "scoring":
            current_run["run"].deadline = 0
            sampler.on_sample(OVER_LIMIT)
        return set_phase(sampler, name)

    monkeypatch.setattr(judging, "judge_records", evaluate)
    monkeypatch.setattr(runner.PhaseSampler, "set_phase", last_traffic_sample)
    report = run_virtual(monkeypatch, runner.run_suite(settings))
    assert report.observations["stop_cause"]["kind"] == expected
    assert report.limits_reached == ([] if expected == "memory" else ["max_duration_seconds"])
    if expected == "memory":
        assert "max_duration" not in report.model_dump_json(include={"checks", "abort_reason"})


# --- 2. A cancel after the outcome is known changes nothing ---

@SERVER_REALTIME
@pytest.mark.parametrize("held", ["export", "journal_close"])
async def test_late_cancel_leaves_a_decided_run_alone(tmp_path, client, monkeypatch, held):
    entered, release = threading.Event(), threading.Event()
    owner, name = (web, "write_report") if held == "export" else (EvidenceWriter, "close")
    original = getattr(owner, name)

    def hold(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, hold)
    try:
        async with browser(tmp_path) as api:
            identifier = await start(api, config(samples=2, concurrency=1).model_dump(mode="json"))
            assert await asyncio.to_thread(entered.wait, 5)
            before = await wait_event(api, identifier, "run_finished")
            metadata = (tmp_path / identifier / ".web.json").read_bytes()
            for _ in range(2):
                answer = (await api.post(f"/api/runs/{identifier}/cancel", json={})).json()
                assert answer == {"id": identifier, "state": "running", "terminal": False,
                                  "result": "already_finished", "abort_reason": None, "stop_kind": None}
            after = (await api.get(f"/api/runs/{identifier}/events?after=0")).json()
            assert (after["seq"], after["events"]) == (before["seq"], before["events"])
            assert (tmp_path / identifier / ".web.json").read_bytes() == metadata
            detail = (await api.get(f"/api/runs/{identifier}")).json()
            # The page uses `stoppable` to tell its own runs from a CLI run.
            assert detail["state"] == "running" and detail["stoppable"] is True
            release.set()
            detail = await finished(api, identifier)
            assert detail["state"] == "completed" and detail["stop_kind"] is None
            assert detail["report"]["abort_reason"] is None
            assert detail["report"]["observations"]["stop_cause"] is None
    finally:
        release.set()


@SERVER_REALTIME
async def test_second_cancel_during_export_is_already_finished(tmp_path, client, monkeypatch):
    entered, release, write = threading.Event(), threading.Event(), web.write_report

    def hold(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return write(*args, **kwargs)

    monkeypatch.setattr(web, "write_report", hold)
    FakeClient.delay = .2
    try:
        async with browser(tmp_path) as api:
            identifier = await start(api, config(samples=20, concurrency=1).model_dump(mode="json"))
            await wait_event(api, identifier, "request_started")
            first = (await api.post(f"/api/runs/{identifier}/cancel", json={})).json()
            assert first["result"] == "stopping"
            assert await asyncio.to_thread(entered.wait, 5)
            await wait_event(api, identifier, "run_finished")
            second = (await api.post(f"/api/runs/{identifier}/cancel", json={})).json()
            assert second == {"id": identifier, "state": "stopping", "terminal": False, "result": "already_finished",
                              "abort_reason": "cancelled by user", "stop_kind": "user"}
            release.set()
            assert (await finished(api, identifier))["stop_kind"] == "user"
    finally:
        release.set()


@pytest.mark.realtime(reason="runs the page in a Node subprocess")
def test_page_keeps_stop_disabled_and_keeps_polling_after_a_late_cancel():
    run_render_checks(r"""
(async()=>{
state.detail={id:'late-stop',state:'running',stoppable:true,config:{targets:[],max_requests:1}};renderDetail();
const snapshot={...state.detail};
const waiting=()=>{
  const button=$('[data-action="stop"]');assert(button.hasAttribute('disabled'));assert.match(button.textContent,/Stopping…/);
  assert.doesNotMatch($('h1').textContent,/Running from the CLI/);assert.equal(state.detail.state,'running');
};
api=async()=>({id:'late-stop',state:'running',terminal:false,result:'already_finished'});await stopRun();waiting();
// The page keeps following the run while its report is saved, and the button stays disabled.
api=async()=>({...snapshot,progress:{attempted:1}});await pollDetail(state.routeVersion);
assert.equal(state.detail.progress.attempted,1);waiting();
api=async path=>path==='/api/runs'?{runs:[]}:path==='/api/storage'?{}:{...snapshot,state:'completed'};
await pollDetail(state.routeVersion);assert.equal(state.detail.state,'completed');assert.equal(state.stopPending,null);
})()
""", dom=True)


# --- 3. A server shutdown, through the real lifespan exit ---

# (scenario, expected kind)
SHUTDOWNS = [("inference", "shutdown"), ("before_start", "shutdown"), ("judging", "shutdown"),
             ("judging_budget", "request_budget"), ("user_first", "user"), ("shutdown_first", "shutdown"),
             ("forced", "shutdown")]


@SERVER_REALTIME
@pytest.mark.parametrize("scenario,expected", SHUTDOWNS, ids=[row[0] for row in SHUTDOWNS])
async def test_server_shutdown_is_attributed_on_every_surface(tmp_path, client, monkeypatch, scenario, expected):
    events, asked, stopping, hold = [], threading.Event(), threading.Event(), threading.Event()
    workers, initialize = [], web._RunThread.__init__
    write, emit, request_stop = web.write_report, runner._Run.emit, web._RunThread.request_stop

    def worker_init(worker, *args, **kwargs):
        initialize(worker, *args, **kwargs)
        workers.append(worker)

    def requested(worker, *args, **kwargs):
        request_stop(worker, *args, **kwargs)
        asked.set()

    def record_event(run, event, *args, **kwargs):
        emit(run, event, *args, **kwargs)
        if event in {"run_stopping", "run_finished"}:
            events.append(kwargs)
        if event == "run_stopping":
            stopping.set()
            if scenario in {"user_first", "shutdown_first"}:
                assert hold.wait(5)
            if scenario == "forced":  # Ignore the cooperative stop until the server cancels the task.
                assert workers[0].cancelling.wait(5)

    monkeypatch.setattr(web._RunThread, "__init__", worker_init)
    monkeypatch.setattr(web._RunThread, "request_stop", requested)
    monkeypatch.setattr(runner._Run, "emit", record_event)
    monkeypatch.setattr(web, "write_report", lambda *args, **kwargs: write(
        *args, **{**kwargs, "preserve_evidence": True}))
    if scenario == "forced":
        monkeypatch.setattr(web, "_SHUTDOWN_SECONDS", .01)
    FakeClient.delay = .2
    settings = config(samples=20, concurrency=2, max_requests=None)
    ready = "request_started"
    if "judging" in scenario:
        FakeClient.delay = .004
        settings = judged_pack_config(checks=["correctness"], max_requests=1 if scenario == "judging_budget" else None)
        settings.load_test.schedule.duration_seconds = 1
        ready = "judging_started"

        async def evaluate(config, records, specs, *, stop_event, progress, **kwargs):
            progress({"event": "judging_started"})
            await stop_event.wait()
            return judge_summary(records, stopped="cancelled")
        monkeypatch.setattr(judging, "judge_records", evaluate)
    opened = threading.Event()
    if scenario == "before_start":
        open_writer = web.EvidenceWriter

        def queued(*args, **kwargs):
            opened.set()
            assert asked.wait(5)
            return open_writer(*args, **kwargs)
        monkeypatch.setattr(web, "EvidenceWriter", queued)

    app = web.create_app(tmp_path)
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()
    api = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8787")
    exiting = None
    try:
        identifier = await start(api, settings.model_dump(mode="json"))
        if scenario == "before_start":
            assert await asyncio.to_thread(opened.wait, 5)
        else:
            await wait_event(api, identifier, ready)
        if scenario == "user_first":
            await api.post(f"/api/runs/{identifier}/cancel", json={})
            assert await asyncio.to_thread(stopping.wait, 5)
            asked.clear()
        # The app still answers while its shutdown waits for the run.
        exiting = asyncio.create_task(lifespan.__aexit__(None, None, None))
        if scenario in {"user_first", "shutdown_first"}:
            assert await asyncio.to_thread(asked.wait, 5)
            if scenario == "shutdown_first":
                assert await asyncio.to_thread(stopping.wait, 5)
                await api.post(f"/api/runs/{identifier}/cancel", json={})
    finally:
        hold.set()
        await (exiting or lifespan.__aexit__(None, None, None))
        await api.aclose()

    directory = tmp_path / identifier
    report = json.loads((directory / "report.json").read_text())
    metadata = json.loads((directory / ".web.json").read_text())
    recovered = recover_evidence(directory, metadata)
    text = {"user": "cancelled by user", "shutdown": "server shut down",
            "request_budget": "maximum request budget reached"}[expected]
    assert report["observations"]["stop_cause"] == {"kind": expected, "text": text, "scope": None}
    assert report["abort_reason"] == metadata["abort_reason"] == text
    assert metadata["stop_kind"] == runner.stop_kind_of(recovered) == expected
    assert events[-1]["stop_kind"] == expected
    assert {event["stop_kind"] for event in events} == {expected}
    cut = [request for request in report["requests"] if request["status"] == "cancelled"]
    if scenario in {"inference", "user_first", "shutdown_first", "forced"}:
        assert cut
        termination = "user_stop" if expected == "user" else "server_shutdown"
        assert {(request["termination_reason"], request["error"], request["error_code"]) for request in cut} == {
            (termination, text, termination)}
        assert {row["reason"] for row in report["conditions"] if row["status"] in {"stopped", "skipped"}} == {
            "run stopped"}
        assert all(check["summary"].startswith("Stopped by you" if expected == "user" else "Stopped by a shutdown")
                   for check in report["checks"] if check["status"] == "inconclusive")
    codes = {reason["code"] for check in report["checks"] for reason in check["reasons"]}
    if expected == "user":
        assert "run_stopped_by_user" in codes
        return
    assert "run_stopped_by_user" not in codes
    texts = published_texts(report)
    assert "by you" not in texts and "by user" not in texts
    if scenario != "judging_budget":
        assert "max_duration" not in texts


@SERVER_REALTIME
async def test_shutdown_that_cancels_the_journal_close_is_a_shutdown(tmp_path, client, monkeypatch):
    # The engine finished without a cause; only the server's own cancellation says why the run ended.
    closing, release, close = threading.Event(), threading.Event(), EvidenceWriter.close
    workers, initialize = [], web._RunThread.__init__

    def hold_close(writer):
        closing.set()
        assert release.wait(5)
        close(writer)

    def worker_init(worker, *args, **kwargs):
        initialize(worker, *args, **kwargs)
        workers.append(worker)

    monkeypatch.setattr(EvidenceWriter, "close", hold_close)
    monkeypatch.setattr(web._RunThread, "__init__", worker_init)
    monkeypatch.setattr(web, "_SHUTDOWN_SECONDS", .01)
    try:
        async with browser(tmp_path) as api:
            identifier = await start(api, config(samples=2, concurrency=1).model_dump(mode="json"))
            assert await asyncio.to_thread(closing.wait, 5)

            async def release_when_cancelled():
                await asyncio.to_thread(workers[0].cancelling.wait, 5)
                while not workers[0].cancel_delivered:
                    await asyncio.sleep(0)
                release.set()
            releasing = asyncio.create_task(release_when_cancelled())
        await releasing
    finally:
        release.set()
    report = json.loads((tmp_path / identifier / "report.json").read_text())
    assert report["observations"]["stop_cause"]["kind"] == "shutdown"
    assert report["abort_reason"] == "server shut down"


# --- 4. Every check family tells the same story ---

SUMMARIZED = ("serving", "first_output", "generation", "context", "correctness", "json", "recovery", "prefill", "load",
              "tools")
OTHERS = ("access", "cancellation", "sessions", "consistency", "multi_user", "prefix")


def stop_during(monkeypatch, check, event_type):
    """Run one check and stop it from inside one of its own requests."""
    event = event_type()
    FakeClient.delay = .2

    class StoppingClient(FakeClient):
        sent = 0

        async def execute(self, spec, **kwargs):
            type(self).sent += check in spec.check_ids
            if type(self).sent == (1 if check in {*OTHERS, "tools"} else 2):
                event.set()
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", StoppingClient)
    settings = load_config(duration=1, max_requests=None) if check == "load" else config(
        checks=[check], samples=20, concurrency=1, max_requests=None, max_duration_seconds=60, context_limit=16384)
    report = run_virtual(monkeypatch, runner.run_suite(settings, stop_event=event))
    assert report.observations["stop_cause"]["kind"] == getattr(event, "kind")
    return report, next(row for row in report.checks if row.id == check)


@pytest.mark.parametrize("check", SUMMARIZED)
def test_shutdown_gives_a_neutral_check_summary(monkeypatch, client, check):
    report, row = stop_during(monkeypatch, check, Shutdown)
    counts = (r"requests\. This duration-based workload has no fixed request count\." if check == "recovery"
              else r"of \d+ planned requests\.")
    assert row.status == "inconclusive"
    assert re.fullmatch(rf"Stopped by a shutdown after \d+ {counts}", row.summary)
    assert row.reasons[0].model_dump() == {"code": "run_stopped", "params": {"stop_kind": "shutdown"}}
    assert row.remediation is None
    texts = published_texts(report.model_dump(mode="json"))
    assert "run_stopped_by_user" not in texts
    for wrong in ("by you", "by user", "max_duration", "max_requests"):
        assert wrong not in texts.replace('"max_requests": null', "")


@pytest.mark.parametrize("check", OTHERS)
def test_shutdown_matches_a_user_stop_for_other_checks(monkeypatch, client, check):
    _, user = stop_during(monkeypatch, check, UserStop)
    report, row = stop_during(monkeypatch, check, Shutdown)
    assert (row.status, row.summary, row.finding_summary, row.remediation, row.reasons) == (
        user.status, user.summary, user.finding_summary, user.remediation, user.reasons)
    texts = published_texts(report.model_dump(mode="json"))
    assert "by you" not in texts and "by user" not in texts and "max_duration" not in texts


def test_shutdown_recheck_keeps_the_published_sentence(monkeypatch, client):
    from giraffe.answer_evaluation import recheck_correctness

    report, row = stop_during(monkeypatch, "correctness", Shutdown)
    saved = RunReport.model_validate_json(report.model_dump_json())
    result = recheck_correctness(saved, target="service", min_correctness=.5)
    assert result["original"]["reason"] == result["revised"]["reason"] == row.summary


@pytest.mark.parametrize("event_type", [UserStop, Shutdown])
@pytest.mark.parametrize("check", ["first_output", "correctness"])
def test_recheck_rejects_a_contradicted_stop_explanation(monkeypatch, client, check, event_type):
    from giraffe.answer_evaluation import recheck_correctness
    from giraffe.first_answer import recheck_first_answer

    def recheck(**edit):
        saved = report.model_copy(deep=True)
        for name, value in edit.items():
            setattr(next(row for row in saved.checks if row.id == check), name, value)
        saved = RunReport.model_validate_json(saved.model_dump_json())
        if check == "correctness":
            return recheck_correctness(saved, target="service", min_correctness=.5)
        return recheck_first_answer(saved, target="service", first_output_ms=500)

    report, _ = stop_during(monkeypatch, check, event_type)
    assert recheck()["original"]["status"] == "inconclusive"
    other = "cancelled" if event_type is Shutdown else "shutdown"
    for edit in ({"summary": "Run deadline reached before this check finished."}, {"reasons": []},
                 {"reasons": [rc.reason("time_limited")]}, {"reasons": [rc.reason("run_stopped", stop_kind=other)]}):
        with pytest.raises(ValueError, match="inconsistent stop explanation"):
            recheck(**edit)


# --- 5. Request records follow the latched cause ---

def _memory(run):
    run.rss_at_start_bytes = 1
    run.memory_sample(OVER_LIMIT)


def _then(first, second):
    def apply(run):
        first(run)
        run.stop_reason()
        second(run)
    return apply


def _user(run): run.stop.set()
def _deadline(run): run.deadline = 0
def _errors(run): run.errors = run.config.stop_after_errors
def _rate_limit(run): run.rate_limit_threshold_reached = True
def _target_abort(run): run.endpoint_health["service"]["abort_reason"] = "Endpoint service unresponsive"


def _shutdown(run):
    run.stop.request("shutdown")


REQUEST_CAUSES = {
    "user": (_user, "user_stop", "user_stop", "cancelled by user", None),
    "shutdown": (_shutdown, "server_shutdown", "server_shutdown", "server shut down", None),
    "duration": (_deadline, "run_duration_limit", "run_duration_limit", "maximum run duration reached", 5),
    "memory": (_memory, "memory_limit", "memory_limit", "memory limit reached: ", None),
    "errors": (_errors, "error_threshold", "error_threshold", "stopped after 5 request errors", None),
    "rate_limit": (_rate_limit, "rate_limit_threshold", "rate_limit_threshold", "rate limit threshold reached", None),
    "memory_then_deadline": (_then(_memory, _deadline), "memory_limit", "memory_limit", "memory limit reached: ", None),
    "duration_then_user": (_then(_deadline, _user), "run_duration_limit", "run_duration_limit",
                           "maximum run duration reached", 5),
    # The target's own abort explains its requests better than an error count shared by every target.
    "errors_with_target_abort": (_then(_errors, _target_abort), "endpoint_unresponsive", "endpoint_unresponsive",
                                 "Endpoint service unresponsive", 45),
    # A stop latched before the endpoint went silent decides every field of the record.
    "shutdown_then_target_abort": (_then(_shutdown, _target_abort), "server_shutdown", "server_shutdown",
                                   "server shut down", None),
    "user_then_target_abort": (_then(_user, _target_abort), "user_stop", "user_stop", "cancelled by user", None),
}


@pytest.mark.parametrize("cause", REQUEST_CAUSES)
def test_cut_request_records_the_latched_cause(monkeypatch, client, current_run, cause):
    from giraffe import resources

    apply, termination, code, error, limit = REQUEST_CAUSES[cause]
    monkeypatch.setattr(resources, "current_rss_bytes", lambda: 1)
    FakeClient.delay = 1

    class CutClient(FakeClient):
        async def execute(self, spec, **kwargs):
            apply(current_run["run"])
            return await super().execute(spec, **kwargs)

    monkeypatch.setattr(runner, "LLMClient", CutClient)
    report = run_virtual(monkeypatch, runner.run_suite(
        config(samples=2, concurrency=1, stop_after_errors=5, max_memory_mb=1)))
    record, = report.requests
    assert (record.status, record.termination_reason, record.error_code) == ("cancelled", termination, code)
    assert record.error.startswith(error) and record.termination_limit_seconds == limit


@pytest.mark.parametrize("kind", ["maintenance", "memory", "shutdown"])
def test_a_callers_own_event_is_a_user_stop_whatever_attributes_it_has(monkeypatch, client, kind):
    """The Python API takes any asyncio.Event; only our own StopSignal names a cause."""
    event = asyncio.Event()
    event.kind = kind

    class StoppingClient(FakeClient):
        async def execute(self, spec, **kwargs):
            event.set()
            return await super().execute(spec, **kwargs)

    FakeClient.delay = 1
    monkeypatch.setattr(runner, "LLMClient", StoppingClient)
    report = run_virtual(monkeypatch, runner.run_suite(config(samples=2, concurrency=1), stop_event=event))
    assert report.observations["stop_cause"] == {"kind": "user", "text": "cancelled by user", "scope": None}
    assert {row.termination_reason for row in report.requests} == {"user_stop"}


def test_forced_cancellation_never_blames_the_user(monkeypatch, client):
    """A target slow to clean up is cut after the suite set the stop event for its own cleanup."""
    from giraffe import host_memory

    started, cut = set(), {}
    record = host_memory.record

    def observe(config, tracker, observations, records, *, externally_cut):
        cut.update(externally_cut)
        return record(config, tracker, observations, records, externally_cut=externally_cut)

    class SlowCleanup(FakeClient):
        async def execute(self, spec, **kwargs):
            started.add(self.target.name)
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                if self.target.name == "slow":
                    try:
                        await asyncio.sleep(.2)
                    except asyncio.CancelledError:
                        pass
                raise

    monkeypatch.setattr(host_memory, "record", observe)
    monkeypatch.setattr(runner, "LLMClient", SlowCleanup)

    async def scenario():
        settings = config(targets=[Target(name=name, model="m", url=f"http://{name}:1") for name in ("quick", "slow")],
                          samples=2, concurrency=2, max_duration_seconds=60, request_timeout_seconds=40,
                          overlap_models=True)
        suite = asyncio.create_task(runner.run_suite(settings))
        while started != {"quick", "slow"}:
            await asyncio.sleep(.01)
        suite.cancel()
        with pytest.raises(asyncio.CancelledError) as stopped:
            await suite
        return stopped.value.giraffe_report

    report = run_virtual(monkeypatch, scenario())
    assert report.observations["stop_cause"]["kind"] == "cancelled"
    sent = {name: [row for row in report.requests if row.target == name and row.sent] for name in ("quick", "slow")}
    assert all(sent.values())
    assert {(row.error, row.error_code) for rows in sent.values() for row in rows} == {
        ("run cancelled", "external_cancellation")}
    assert "user_stop" not in {row.termination_reason for row in report.requests}
    assert cut == {name: len(rows) for name, rows in sent.items()}


# --- 6. SIGTERM asks for a shutdown, Ctrl-C is the user's stop ---

@pytest.mark.realtime(reason="wakes the loop from a console signal handler; no asserted durations")
@pytest.mark.parametrize("sig,kind,text", [(signal.SIGINT, "user", "cancelled by user"),
                                           (signal.SIGTERM, "shutdown", "server shut down")])
def test_windows_console_signal_keeps_its_kind(monkeypatch, sig, kind, text):
    from giraffe import cli

    installed, seen = {}, {}

    async def run(config, *, progress, stop_event):
        installed[sig]()
        await asyncio.wait_for(stop_event.wait(), 5)
        seen["kind"] = getattr(stop_event, "kind", None)
        return RunReport(run_id="r", started_at="now", finished_at="now", overall="inconclusive", manifest={},
                         abort_reason=text)

    async def scenario():
        def unsupported(*args):
            raise NotImplementedError
        monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", unsupported)
        monkeypatch.setattr(cli.sys, "platform", "win32")
        monkeypatch.setattr(cli.signal, "signal", lambda number, handler: installed.setdefault(number, handler))
        with pytest.raises(asyncio.CancelledError):
            await cli._run(config(), quiet=True)
    monkeypatch.setattr(runner, "run_suite", run)
    asyncio.run(scenario())
    assert (seen["kind"] or "user") == kind  # an unnamed stop means the user


# --- 7. Shared vocabulary ---

def test_labels_cover_every_stop_kind_and_termination_reason():
    from giraffe.traffic import AUTHORITATIVE_TERMINATION_REASONS

    assert states.STOP_REASON_KIND["server shut down"] == "shutdown"
    assert "shutdown" not in states.STOP_SOFT_KINDS
    assert set(summary_model.STOP_LABELS) == set(states.STOP_KINDS)
    source = (web.Path(web.__file__).parent / "static" / "run-view.mjs").read_text()
    kinds = re.search(r"const stopLabels=\{(.*?)\};", source)[1]
    assert dict(re.findall(r"(\w+):'([^']*)'", kinds)) == summary_model.STOP_LABELS
    reasons = re.search(r"const stopReasonKinds=\{(.*?)\};", source)[1]
    assert dict(re.findall(r"'([^']+)':'([^']+)'", reasons)) == states.STOP_REASON_KIND
    termination = re.search(r"const labels=\{(request_timeout:.*?)\};", source)[1]
    labelled = set(re.findall(r"(\w+):'", termination))
    assert "server_shutdown" in AUTHORITATIVE_TERMINATION_REASONS
    # An unresponsive endpoint reads the same from its value ("Endpoint unresponsive").
    assert AUTHORITATIVE_TERMINATION_REASONS - {"endpoint_unresponsive"} <= labelled
    for reason in AUTHORITATIVE_TERMINATION_REASONS:
        assert conditions.request_result_text({"status": "cancelled", "termination_reason": reason}) != "Cancelled"
    assert conditions.request_result_text(
        {"status": "cancelled", "termination_reason": "server_shutdown"}) == "Stopped by shutdown"


def test_condition_interrupted_by_a_shutdown_aggregates_to_stopped():
    row = {"status": "finished", "planned": None, "started": 1, "completed": 1, "reason": "server shut down"}
    assert conditions.condition_aggregate(row)["status"] == "stopped"
