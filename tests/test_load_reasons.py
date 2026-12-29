"""Load check verdict reasons from execution and assessed condition evidence."""
import asyncio

import pytest

from giraffe.check_verdicts import with_advice
from giraffe import load_test as load
from giraffe import reason_codes as rc
from giraffe import states
from giraffe.runner import _Run
from tests.reasons import assert_reason_codes, assert_reasons
from tests.test_concurrent_load import Client, configuration, perform, run_load_virtual, short_windows


pytestmark = pytest.mark.usefixtures("local_tokenizer")


def _performed(monkeypatch, config, client=None):
    """The load check of one fake-client run on virtual time."""
    found = []

    async def body():
        found.append((await perform(config, client))[1])

    run_load_virtual(monkeypatch, body())
    return found[0]


def test_serialised_load_is_not_delivered(monkeypatch):
    check = _performed(monkeypatch, configuration(load={"schedule": {"levels": [2]},
                                                         "combinations": {"selected": ["long_short"]}}),
                       Client(serial=True))
    assert check.status == "inconclusive"
    assert_reasons(check, "load_not_delivered", sentence="the cause is unknown without a 1-concurrent condition of the same shape",
                   delivery_cause="no_baseline", level=2, peak=1)


def test_cached_long_input(monkeypatch):
    check = _performed(monkeypatch, configuration(load={"schedule": {"levels": [2]},
                                                         "combinations": {"selected": ["long_short"]}}),
                       Client(cached=True))
    assert_reasons(check, "cached_input", sentence="unfinished: long input was mostly cached.")


def test_unreported_input_tokens_are_not_verified(monkeypatch):
    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False},
                                                         "stress": {"enabled": True, "large_output": False}}),
                       Client(unknown=True))
    assert_reasons(check, "input_not_verified", sentence="unfinished: input token coverage not verified.", input_cause="tokens_not_reported")


def test_partial_input_usage_does_not_report_an_out_of_class_answer(monkeypatch):
    class PartialUsage(Client):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            if not spec.scenario.startswith("load_calibration_"):
                record.input_tokens = 128 if len(self.started) == 1 else None
            return record

    check = _performed(monkeypatch, configuration(concurrency=1, load={
        "combinations": {"selected": ["long_short"]},
        "patterns": {"constant": {"enabled": True}, "rates": [10], "concurrent": {"enabled": False}},
    }), PartialUsage())
    group, = check.metrics["points"][0]["groups"]
    qualification = group["input_qualification"]
    assert group["valid"] == 2
    assert [qualification[key] for key in ("known_valid", "in_class", "out_of_class", "unknown_valid")] == [1, 1, 0, 1]
    assert_reasons(check, "input_not_verified", sentence="unfinished: input token coverage not verified.",
                   size="long", target=128, input_cause="tokens_not_reported")


def test_short_answers_leave_output_coverage_insufficient(monkeypatch):
    class EarlyEnd(Client):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            record.completion_tokens = record.output_tokens = 1
            return record

    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False},
                                                         "stress": {"enabled": True, "large_input": False}}),
                       EarlyEnd())
    assert_reasons(check, "insufficient_coverage", sentence="unfinished: required token coverage not exercised.", coverage_cause="answer_length", covered=0)


def test_known_context_window_blocks_the_condition(monkeypatch):
    async def body():
        c = short_windows(configuration(load={"combinations": {"selected": ["long_short"]}}))
        target = c.targets[0]
        target.deployment.serving["context_limit"] = 100
        target.deployment.discovery = "none"
        run = _Run(c, None, None)
        await load.execute(run, target, Client())
        found.append(load.result(run, target))

    found = []
    run_load_virtual(monkeypatch, body())
    assert found[0].status == "blocked"
    assert_reasons(found[0], "context_exceeded", sentence="blocked: request exceeds the endpoint context window.", context=100)


def test_user_stop_leaves_the_condition_unfinished(monkeypatch):
    class Paused(Client):
        def __init__(self):
            super().__init__()
            self.sent = asyncio.Event()

        async def execute(self, spec, **kw):
            if not spec.scenario.startswith("load_calibration_"):
                self.sent.set()
                await asyncio.Event().wait()
            return await super().execute(spec, **kw)

    async def body():
        c = short_windows(configuration())
        run, client = _Run(c, None, None), Paused()
        task = asyncio.create_task(load.execute(run, c.targets[0], client))
        await asyncio.wait_for(client.sent.wait(), .5)
        run.stop.set()
        task.cancel()
        await asyncio.wait_for(task, .5)
        found.append(load.result(run, c.targets[0]))

    found = []
    run_load_virtual(monkeypatch, body())
    assert_reasons(found[0], "run_stopped_by_user", sentence="unfinished: stopped by you.")


def _assessed(**flags):
    """Hand-built: one scored short_short condition with ``flags`` set, re-assessed by ``result``."""
    from tests.test_load_executor_regressions import record
    c = configuration()
    run = _Run(c, None, None)
    point = load.test_points(c.load_test)[0]
    point.update(sending_start_ms=0, sending_end_ms=500, configured_window_seconds=1, delivered_window_seconds=.5,
                 observation_seconds=.5, drain_seconds=0, cut_short=False, not_run=False, **flags)
    run.records = [record(name, start=start) for name, start in (("a", 0), ("b", 50), ("c", 100))]
    for row in run.records:
        row.load_point["point_id"] = point["id"]
    run.observations["local"]["load_test"] = {"points": [point]}
    return load.result(run, c.targets[0])


def test_schedule_overflow_is_incomplete_delivery():
    # Hand-built: a real overflow needs more than MAX_PLANNED_ARRIVALS (100,000) planned arrivals.
    # The real local-drop path is test_undeliverable_rate_is_incomplete_delivery.
    assert_reasons(_assessed(status="pass", schedule_overflow=True), "incomplete_delivery", sentence="unfinished: scheduled requests were not delivered.",
                   not_sent=0, local_drops=0, late_arrivals=0, not_offered=0)


class _SlowArrival(Client):
    async def execute(self, spec, **kwargs):
        if not spec.scenario.startswith("load_calibration_"):
            await asyncio.sleep(.2)
        return await super().execute(spec, **kwargs)


def test_undeliverable_rate_is_incomplete_delivery(monkeypatch):
    # 40 requests/s at one simultaneous request, each taking 200 ms: the client drops the rest locally.
    check = _performed(monkeypatch, configuration(concurrency=1, load={
        "patterns": {"constant": {"enabled": True}, "rates": [40.0], "concurrent": {"enabled": False}}}),
        _SlowArrival())
    assert_reasons(check, "incomplete_delivery", sentence="1 of 1 load conditions unfinished: scheduled requests were not delivered.",
                   not_sent=7, local_drops=7, late_arrivals=0, not_offered=0)
    assert_reason_codes(check, ["incomplete_delivery"])


def test_delivery_reasons_keep_distinct_counts_and_deduplicate_equal_counts(monkeypatch):
    check = _performed(monkeypatch, configuration(concurrency=1, load={
        "patterns": {"constant": {"enabled": True}, "rates": [20, 39, 40], "concurrent": {"enabled": False}}}),
        _SlowArrival())
    assert [p["groups"][0]["not_sent"] for p in check.metrics["points"]] == [3, 7, 7]
    assert_reasons(check, "incomplete_delivery",
                   sentence="3 of 3 load conditions unfinished: scheduled requests were not delivered.",
                   not_sent=3, local_drops=3, late_arrivals=0, not_offered=0)
    assert_reason_codes(check, [
        ("incomplete_delivery", {"not_sent": 3, "local_drops": 3, "late_arrivals": 0, "not_offered": 0}),
        ("incomplete_delivery", {"not_sent": 7, "local_drops": 7, "late_arrivals": 0, "not_offered": 0}),
    ])


@pytest.mark.parametrize("fail_calibration", [False, True])
def test_calibration_failure_fails_before_sending_workload_requests(monkeypatch, fail_calibration):
    if fail_calibration:
        # The current local preparer normally reports unavailable. Exercise the
        # Load evaluator's explicit failure branch with a failed calibration result.
        async def failed_calibration(*args):
            return {"status": "fail", "reason": "Simulated input calibration failure."}

        monkeypatch.setattr(load, "calibrate", failed_calibration)

    client = Client()
    check = _performed(monkeypatch, configuration(), client)
    point, = check.metrics["points"]
    if fail_calibration:
        assert check.status == "fail" and point["reason_code"] == "calibration_failed"
        assert point["reason"] == "Simulated input calibration failure."
        assert client.specs == [] and check.evidence_ids == []
        assert_reasons(check, "calibration_failed", sentence="1 of 1 load conditions fail: input preparation failed.")
    else:
        assert check.status == "pass" and check.reasons == []
        assert len(client.specs) == len(check.evidence_ids) > 0


def test_unprepared_input_is_not_calibrated(monkeypatch):
    from giraffe import local_tokenizer as sizing

    async def body():
        c = short_windows(configuration())
        run = _Run(c, None, None)
        # Earlier preparation used up the target's preparation budget: prepare_messages returns unavailable.
        run._tokenizer_preparation_seconds = {c.targets[0].name: sizing.TARGET_PREPARATION_TIMEOUT_SECONDS}
        await load.execute(run, c.targets[0], Client())
        found.append(load.result(run, c.targets[0]))

    found = []
    run_load_virtual(monkeypatch, body())
    assert "target budget" in found[0].metrics["points"][0]["preparation_reason"]
    assert_reasons(found[0], "input_not_calibrated", sentence="1 of 1 load conditions unfinished: input preparation unavailable.")
    assert_reason_codes(found[0], [("input_not_calibrated", {})])
    assert found[0].reasons[0].params == {}


@pytest.mark.parametrize(("reason", "code"), [
    ('Could not load tokenizer "org/duration-deadline": not found.', "input_not_calibrated"),
    (f"Local prompt preparation stopped: {states.STOP_MAX_DURATION}; no inference calibration was sent.", "time_limited"),
])
def test_only_the_recorded_deadline_makes_unprepared_input_time_limited(reason, code):
    check = _assessed(status="inconclusive", input_not_calibrated=True, preparation_reason=reason)
    assert_reason_codes(check, [code])


def test_miscounted_input_is_out_of_class(monkeypatch):
    class Halved(Client):
        async def execute(self, spec, **kw):
            record = await super().execute(spec, **kw)
            record.input_tokens = spec.requested_input_tokens // 2
            return record

    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False},
                                                         "stress": {"enabled": True, "large_output": False}}), Halved())
    assert_reasons(check, "input_not_verified", sentence="1 of 1 load conditions unfinished: input token coverage not verified.",
                   size="long", target=128, input_cause="out_of_class")
    assert_reason_codes(check, ["input_not_verified"])


def test_input_outside_tolerance_is_an_unverified_share(monkeypatch):
    class Doubled(Client):
        async def execute(self, spec, **kw):
            record = await super().execute(spec, **kw)
            record.input_tokens = spec.requested_input_tokens * 2
            return record

    # Twice the target is still in the large class (qualified) but outside the token tolerance.
    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False},
                                                         "stress": {"enabled": True, "large_output": False}}), Doubled())
    assert_reasons(check, "input_not_verified", sentence="1 of 1 load conditions unfinished: input token coverage not verified.",
                   input_cause="unverified_share")
    assert_reason_codes(check, [("input_not_verified", {"input_cause": "unverified_share"})])
    assert check.reasons[0].params == {"input_cause": "unverified_share"}


def test_streaming_off_is_not_delivered(monkeypatch):
    check = _performed(monkeypatch, configuration(stream=False, load={"schedule": {"levels": [1, 2]}}))
    assert_reasons(check, "load_not_delivered", sentence="1 of 2 load conditions unfinished: streaming is off, so concurrent answers could not be observed.",
                   delivery_cause="no_stream", level=2, peak=0)
    assert_reason_codes(check, ["load_not_delivered"])


@pytest.mark.parametrize(("slots", "level", "chunks", "cause", "peak", "sentence"), [
    (1, 3, 6, "serialised", 1, "1 of 2 load conditions unfinished: the endpoint did not run requests in parallel, so 3 concurrent was never reached"),
    (1, 3, 1, "few_streams", 0, "1 of 2 load conditions unfinished: cause unknown, too few multi-chunk streamed answers"),
    (2, 4, 6, "server_limited", 2, "1 of 2 load conditions unfinished: the endpoint ran at most 2 requests at once, so 4 concurrent was never reached"),
])
def test_limited_service_slots_are_not_delivered(monkeypatch, slots, level, chunks, cause, peak, sentence):
    from tests.test_load_delivery_diagnosis import QueueServer
    check = _performed(monkeypatch, configuration(concurrency=4, load={"schedule": {"levels": [1, level]}}),
                       QueueServer(slots=slots, chunks=chunks))
    assert_reasons(check, "load_not_delivered", sentence=sentence, delivery_cause=cause, level=level, peak=peak)
    assert_reason_codes(check, ["load_not_delivered"])


def test_delivery_reason_uses_the_maximum_requested_level_and_observed_peak(monkeypatch):
    from tests.test_load_delivery_diagnosis import QueueServer

    check = _performed(monkeypatch, configuration(concurrency=5, load={"schedule": {"levels": [1, 4, 5]}}),
                       QueueServer(slots=2))
    points = check.metrics["points"]
    assert [(point["level"], point["server_evidenced_concurrency"], point["delivery_cause"]) for point in points] == [
        (1, 1, None), (4, 2, "server_limited"), (5, 2, "server_limited"),
    ]
    assert_reasons(check, "load_not_delivered",
                   sentence="the endpoint ran at most 2 requests at once, so 5 concurrent was never reached",
                   delivery_cause="server_limited", level=5, peak=2)
    assert_reason_codes(check, ["load_not_delivered"])


def test_unstreamed_short_answers_leave_interference_unexercised(monkeypatch):
    # Buffered short answers (one chunk) cannot be matched to the probe's prefill.
    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False}, "schedule": {"levels": [2]},
                                                         "interference": {"enabled": True}}), Client(buffered=True))
    assert check.status == "inconclusive"
    assert_reasons(check, "interference_comparison", sentence="1 of 1 load conditions unfinished: comparison workload not sufficiently exercised.",
                   causes=["interference_not_exercised"])
    assert_reason_codes(check, ["interference_comparison"])


def test_interference_slowdown_on_a_one_slot_server_fails(monkeypatch):
    from tests.test_load_delivery_diagnosis import QueueServer
    check = _performed(monkeypatch, configuration(concurrency=4, load={"combinations": {"enabled": False}, "schedule": {"levels": [2]},
                                                                      "interference": {"enabled": True}}), QueueServer(slots=1))
    assert check.status == "fail"
    assert_reasons(check, "interference_slowdown_exceeded", sentence="1 of 1 load conditions fail: short-answer completion slowdown exceeded the workload limit.",
                   max_slowdown=1.5)
    assert check.reasons[0].params["slowdown"] == pytest.approx(2)
    assert_reason_codes(check, ["interference_slowdown_exceeded"])


# --- Several causes: the full ordered list ------------------------------------------------------
# reasons[0] is the cause the summary states; the other cause groups follow in condition order.

def _performed_run(monkeypatch, config, client=None):
    """(run, load check) of one fake-client run on virtual time."""
    found = []

    async def body():
        found.append((await perform(config, client))[:2])

    run_load_virtual(monkeypatch, body())
    return found[0]


class _Errors(Client):
    async def execute(self, spec, **kw):
        self.failure = not spec.scenario.startswith("load_calibration_")
        return await super().execute(spec, **kw)


def test_error_threshold_fails_one_condition_and_stops_the_next(monkeypatch):
    run, check = _performed_run(monkeypatch, configuration(stop_after_errors=1, load={
        "combinations": {"selected": ["short_short", "long_short"]}}), _Errors())
    assert run.stop_cause.kind == states.STOP_KIND_ERROR_THRESHOLD
    assert [(p["status"], p["reason_code"]) for p in check.metrics["points"]] == [
        ("fail", "error_rate"), ("inconclusive", "run_stopped")]
    assert_reasons(check, "error_rate_exceeded",
                   sentence="2 of 2 load conditions did not pass (1 fail, 1 unfinished); leading cause (1 of 2): endpoint error allowance exceeded.")
    assert_reason_codes(check, ["error_rate_exceeded", ("error_threshold_reached", {"max_errors": 1})])


def test_unresponsive_endpoint_fails_one_condition_and_stops_the_next(monkeypatch):
    class Unreachable(Client):
        async def execute(self, spec, **kw):
            record = await super().execute(spec, **kw)
            if not spec.scenario.startswith("load_calibration_"):
                await asyncio.sleep(.05)
                # A transport failure with no response body: the endpoint watchdog counts it.
                record.status, record.valid, record.error, record.http_status = "failed", False, "connect error", None
                record.error_code, record.exception_class, record.response_body_bytes, record.output = (
                    rc.REQUEST_FAILED, "ConnectError", 0, "")
            return record

    run, check = _performed_run(monkeypatch, configuration(
        stop_after_errors=1000, unresponsive_after_failures=2, unresponsive_for_seconds=.1,
        load={"combinations": {"selected": ["short_short", "long_short"]}}), Unreachable())
    assert run.stop_cause.kind == states.STOP_KIND_ENDPOINTS_UNRESPONSIVE
    assert_reasons(check, "error_rate_exceeded",
                   sentence="2 of 2 load conditions did not pass (1 fail, 1 unfinished); leading cause (1 of 2): endpoint error allowance exceeded.")
    assert_reason_codes(check, ["error_rate_exceeded", ("endpoint_unresponsive", {"consecutive_failures": 2})])


def test_cancelled_executor_without_a_run_stop_is_run_stopped_none(monkeypatch):
    class Paused(Client):
        def __init__(self):
            super().__init__()
            self.sent = asyncio.Event()

        async def execute(self, spec, **kw):
            if not spec.scenario.startswith("load_calibration_"):
                self.sent.set()
                await asyncio.Event().wait()
            return await super().execute(spec, **kw)

    async def body():
        c = short_windows(configuration(load={"schedule": {"levels": [2]},
                                              "combinations": {"selected": ["short_short", "long_short"]}}))
        run, client = _Run(c, None, None), Paused()
        task = asyncio.create_task(load.execute(run, c.targets[0], client))
        await asyncio.wait_for(client.sent.wait(), 1)
        task.cancel()  # cancelled from outside, with no run stop latched
        await asyncio.gather(task, return_exceptions=True)
        found.append((run, load.result(run, c.targets[0])))

    found = []
    run_load_virtual(monkeypatch, body())
    run, check = found[0]
    assert run.stop_cause is None and check.status == "inconclusive"
    assert [p["status"] for p in check.metrics["points"]] == ["inconclusive", "inconclusive"]
    assert_reasons(check, "run_stopped", sentence="2 of 2 load conditions unfinished: run stopped before sufficient evidence was collected.",
                   stop_kind="none")
    assert_reason_codes(check, [("run_stopped", {"stop_kind": "none"})])


def test_a_cut_condition_names_this_targets_endpoint_abort_when_no_run_stop_is_latched(monkeypatch):
    """Hand-set: this target's endpoint aborted (run.endpoint_health) while the run-wide cause stayed unlatched, as
    when another target still answers. The cut conditions state this target's stop, not the run-wide none."""
    class Paused(Client):
        def __init__(self):
            super().__init__()
            self.sent = asyncio.Event()

        async def execute(self, spec, **kw):
            if not spec.scenario.startswith("load_calibration_"):
                self.sent.set()
                await asyncio.Event().wait()
            return await super().execute(spec, **kw)

    async def body():
        c = short_windows(configuration(load={"schedule": {"levels": [2]},
                                              "combinations": {"selected": ["short_short", "long_short"]}}))
        run, client = _Run(c, None, None), Paused()
        task = asyncio.create_task(load.execute(run, c.targets[0], client))
        await asyncio.wait_for(client.sent.wait(), 1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        run.endpoint_health[c.targets[0].name]["abort_reason"] = "Endpoint unresponsive"
        run.endpoint_abort_reasons[c.targets[0].name] = rc.reason(
            "endpoint_unresponsive", silence_seconds=30.0, consecutive_failures=3)
        found.append((run, load.result(run, c.targets[0])))

    found = []
    run_load_virtual(monkeypatch, body())
    run, check = found[0]
    assert run.stop_cause is None and check.status == "inconclusive"
    assert_reasons(check, "endpoint_unresponsive", sentence="2 of 2 load conditions unfinished: run stopped before sufficient evidence was collected.",
                   silence_seconds=30.0, consecutive_failures=3)
    assert_reason_codes(check, ["endpoint_unresponsive"])


def test_request_budget_leaves_every_condition_budget_limited(monkeypatch):
    check = _performed(monkeypatch, configuration(max_requests=2, load={
        "combinations": {"selected": ["short_short", "long_short"]}}))
    assert check.status == "inconclusive"
    assert [p["reason_code"] for p in check.metrics["points"]] == ["budget_limited", "budget_limited"]
    assert_reasons(check, "budget_limited", sentence="2 of 2 load conditions unfinished: request budget reached.")
    assert_reason_codes(check, ["budget_limited"])


_MEASURE_ONLY = {"max_first_answer_ms": None, "max_completion_ms": None}


def test_the_larger_cause_group_leads_even_when_it_comes_later(monkeypatch):
    # short_short: no acceptance limit (1); long_short and long_long: cached (2).
    check = _performed(monkeypatch, configuration(load={
        "combinations": {"selected": ["short_short", "long_short", "long_long"]}, "pass_criteria": _MEASURE_ONLY}),
        Client(cached=True))
    assert [p["reason_code"] for p in check.metrics["points"]] == ["measure_only", "cached_input", "cached_input"]
    assert_reasons(check, "cached_input", sentence="3 of 3 load conditions unfinished; leading cause (2 of 3): long input was mostly cached.")
    assert_reason_codes(check, ["cached_input", "missing_acceptance_limit"])


def test_on_a_tie_the_earlier_condition_s_cause_leads(monkeypatch):
    check = _performed(monkeypatch, configuration(load={
        "combinations": {"selected": ["short_short", "long_short"]}, "pass_criteria": _MEASURE_ONLY}), Client(cached=True))
    assert [p["reason_code"] for p in check.metrics["points"]] == ["measure_only", "cached_input"]
    assert_reasons(check, "missing_acceptance_limit",
                   sentence="2 of 2 load conditions unfinished; leading cause (1 of 2): no latency acceptance limit configured.")
    assert_reason_codes(check, ["missing_acceptance_limit", "cached_input"])


def test_a_mixed_condition_carries_its_first_group_s_label(monkeypatch):
    # Both result groups are unverified for the same reason with different params; the first decides.
    check = _performed(monkeypatch, configuration(load={"combinations": {"enabled": False},
                                                         "mixed": {"enabled": True, "shares": {"short_short": 50, "long_short": 50}}}),
                       Client(unknown=True))
    assert [(g["shape"], g["status"], g["reason_code"]) for g in check.metrics["points"][0]["groups"]] == [
        ("short_short", "inconclusive", "input_not_verified"), ("long_short", "inconclusive", "input_not_verified")]
    assert_reasons(check, "input_not_verified", sentence="1 of 1 load conditions unfinished: input token coverage not verified.",
                   size="short", target=64, input_cause="tokens_not_reported")
    assert_reason_codes(check, ["input_not_verified"])


def test_a_failed_comparison_s_label_leads_over_an_unfinished_one(monkeypatch):
    class SlowedAtThree(Client):
        async def execute(self, spec, first_output_event=None):
            record = await super().execute(spec, first_output_event)
            where = spec.load_point or {}
            if where.get("level") == 2:
                record.answer_chunks = 1  # buffered: the comparison is not exercised
            elif where.get("phase") == "probe" and where.get("role") == "short_stream":
                record.elapsed_ms *= 3  # short answers slow down beside the long-input probe
            return record

    # The unfinished comparison comes first in condition order; the failed one's label still leads.
    check = _performed(monkeypatch, configuration(concurrency=4, load={
        "combinations": {"enabled": False}, "schedule": {"levels": [2, 3]}, "interference": {"enabled": True}}),
        SlowedAtThree())
    assert [(p["level"], p["status"], p["reason_code"]) for p in check.metrics["points"]] == [
        (2, "inconclusive", "comparison"), (3, "fail", "interference_slowdown")]
    assert_reasons(check, "interference_slowdown_exceeded",
                   sentence="leading cause (1 of 2): short-answer completion slowdown exceeded the workload limit.",
                   max_slowdown=1.5)
    assert check.reasons[0].params["slowdown"] == pytest.approx(3)
    assert_reason_codes(check, ["interference_slowdown_exceeded",
                                ("interference_comparison", {"causes": ["interference_not_exercised"]})])


# A blocked condition leads over unfinished conditions.

def _context_limited(config, limit=100):
    """``long_short`` (128 + 8 tokens) exceeds a known context window of ``limit``; short inputs fit."""
    target = config.targets[0]
    target.deployment.serving["context_limit"] = limit
    target.deployment.discovery = "none"
    return config


def test_context_block_leads_over_missing_timing(monkeypatch):
    class NoFirstAnswer(Client):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            record.first_output_ms = None
            return record

    check = _performed(monkeypatch, _context_limited(configuration(load={
        "combinations": {"selected": ["short_short", "short_long", "long_short"]},
        "pass_criteria": {"max_first_answer_ms": 10_000}})), NoFirstAnswer())
    assert check.status == "blocked"
    assert_reasons(check, "context_exceeded",
                   sentence="leading cause (1 of 3): request exceeds the endpoint context window.", context=100)
    assert_reason_codes(check, ["context_exceeded", "missing_timing"])


def test_context_block_leads_over_a_serialising_server(monkeypatch):
    from tests.test_load_delivery_diagnosis import QueueServer
    check = _performed(monkeypatch, _context_limited(configuration(load={
        "schedule": {"levels": [1, 4]}, "combinations": {"selected": ["short_short", "long_short"]}})),
        QueueServer(slots=1))
    assert check.status == "blocked"
    assert [p["status"] for p in check.metrics["points"]].count("blocked") == 2
    assert_reasons(check, "context_exceeded",
                   sentence="leading cause (2 of 3): request exceeds the endpoint context window.", context=100)
    assert_reason_codes(check, ["context_exceeded",
                                ("load_not_delivered", {"delivery_cause": "serialised", "level": 4, "peak": 1})])


def test_context_block_leads_over_a_user_stop(monkeypatch):
    class Paused(Client):
        def __init__(self):
            super().__init__()
            self.sent = asyncio.Event()

        async def execute(self, spec, **kw):
            if not spec.scenario.startswith("load_calibration_"):
                self.sent.set()
                await asyncio.Event().wait()
            return await super().execute(spec, **kw)

    async def body():
        c = _context_limited(short_windows(configuration(load={
            "combinations": {"selected": ["short_short", "short_long", "long_short"]}})))
        run, client = _Run(c, None, None), Paused()
        task = asyncio.create_task(load.execute(run, c.targets[0], client))
        await asyncio.wait_for(client.sent.wait(), .5)
        run.stop.set()
        task.cancel()
        await asyncio.wait_for(task, .5)
        found.append(load.result(run, c.targets[0]))

    found = []
    run_load_virtual(monkeypatch, body())
    assert found[0].status == "blocked"
    assert_reasons(found[0], "context_exceeded",
                   sentence="leading cause (1 of 3): request exceeds the endpoint context window.", context=100)
    assert_reason_codes(found[0], ["context_exceeded", "run_stopped_by_user"])


def test_context_block_leads_over_a_missing_acceptance_limit(monkeypatch):
    check = _performed(monkeypatch, _context_limited(configuration(load={
        "combinations": {"selected": ["short_short", "short_long", "long_short"]},
        "pass_criteria": {"max_first_answer_ms": None, "max_completion_ms": None}})))
    assert check.status == "blocked"
    assert_reasons(check, "context_exceeded",
                   sentence="leading cause (1 of 3): request exceeds the endpoint context window.", context=100)
    assert_reason_codes(check, ["context_exceeded", "missing_acceptance_limit"])


def _classified(build):
    """_result_text over constructed conditions (the delivery-diagnosis helpers), with the status result() aggregates."""
    from tests.test_load_delivery_diagnosis import _clean_points
    run, config, points, by_id = _clean_points()
    build(by_id)
    status = load.aggregate([point["status"] for point in points])
    finding, advice, detail, reasons = load._result_text(
        run, config.targets[0], points, status, config.load_test, point_reason_params={},
    )
    return status, with_advice(finding, advice), detail, reasons


def _unchecked(by_id):
    from tests.test_load_delivery_diagnosis import _wrong
    _wrong(by_id["short_long_concurrent_c4"], "case-a", server_evidenced_concurrency=4)


def _not_load(by_id):
    from tests.test_load_delivery_diagnosis import _wrong
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=5, wrong=5)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=5, wrong=5, server_evidenced_concurrency=4)


def _overlapped(by_id):
    from tests.test_load_delivery_diagnosis import _right, _wrong
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=40)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=40, wrong=12, server_evidenced_concurrency=4)


def _unknown(by_id):
    from tests.test_load_delivery_diagnosis import _wrong
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=8, wrong=1)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=32, wrong=24, server_evidenced_concurrency=1)


def _queued(by_id):
    from tests.test_load_delivery_diagnosis import _right, _wrong
    _right(by_id["short_long_concurrent_c1"], "case-a", scored=40)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=40, wrong=12, delivery_cause="serialised",
           server_evidenced_concurrency=1)


def _open(by_id):
    from tests.test_load_delivery_diagnosis import _wrong
    _wrong(by_id["short_long_concurrent_c1"], "case-a", scored=8, wrong=1)
    _wrong(by_id["short_long_concurrent_c4"], "case-a", scored=4, wrong=2, server_evidenced_concurrency=4)


_ANSWER_REMEDY = ("Compare the expected and received answers in the failing requests; if the expected answer is wrong, "
                  "fix the scoring configuration, otherwise check the prompt and the model's answer format, then rerun.")
_COMPARE_REMEDY = "Compare a failing request at 4 concurrent with the same prompt at 1 concurrent, then rerun."


@pytest.mark.parametrize(("build", "attribution", "summary"), [
    (_unchecked, "unchecked", "1 of 12 load conditions fail: the model answered wrong under load (case-a); it was not "
                              "checked at 1 concurrent. " + _ANSWER_REMEDY),
    (_not_load, "not_load", "2 of 12 load conditions fail: the model answered wrong at 1 concurrent too (case-a, 5 of 5), "
                            "so load is not the cause. " + _ANSWER_REMEDY),
    (_overlapped, "overlapped", "1 of 12 load conditions fail: answers were right at 1 concurrent (40 of 40) but wrong "
                                "in 12 of 40 at 4 concurrent (case-a), so concurrent load may be the cause. Compare a "
                                "failing request at 4 concurrent with the same prompt at 1 concurrent, then check the "
                                "server's batching and parallel-request settings and rerun."),
    (_unknown, "unknown", "2 of 12 load conditions fail: answers were wrong in 1 of 8 at 1 concurrent but 24 of 32 at "
                          "4 concurrent (case-a), so load may be the cause. " + _COMPARE_REMEDY),
    (_queued, "queued", "1 of 12 load conditions fail; leading cause (1 of 1): answers were right at 1 concurrent (40 of 40) but wrong in 12 of "
                        "40 at 4 concurrent (case-a), where the server queued the requests and ran them one at a time, "
                        "so the cause is open. Compare a failing request at 4 concurrent with the same prompt at 1 "
                        "concurrent and check how the server handles queued requests, then rerun."),
    (_open, "open", "2 of 12 load conditions fail: answers were wrong in 1 of 8 at 1 concurrent and 2 of 4 at "
                    "4 concurrent (case-a), not enough to tie the misses to load, so the cause is open. "
                    + _COMPARE_REMEDY),
], ids=["unchecked", "not_load", "overlapped", "unknown", "queued", "open"])
def test_each_correctness_class_is_the_attribution_of_its_reason(build, attribution, summary):
    status, text, _, reasons = _classified(build)
    assert (status, text) == ("fail", summary)
    # The correctness cause leads, so its reason leads; a queued condition also carries its delivery cause after it.
    queued = [rc.reason("load_not_delivered", delivery_cause="serialised", level=4, peak=1)]
    assert reasons == [rc.reason("correctness_below_limit", attribution=attribution),
                       *(queued if attribution == "queued" else [])]


def test_a_condition_with_two_classes_gives_one_reason_per_class_in_leading_first_order():
    """4 concurrent misses case-c (not checked at 1 concurrent) and case-a (overlapped): two causes for one condition.
    case-c comes first in the condition, but the overlapped cause leads, so its reason leads too."""
    from tests.test_load_delivery_diagnosis import _right, _rows, _wrong

    def build(by_id):
        _right(by_id["short_long_concurrent_c1"], "case-a", scored=40)
        point = by_id["short_long_concurrent_c4"]
        _wrong(point, "case-c", scored=40, wrong=12, server_evidenced_concurrency=4)
        point["groups"][0]["fixtures"] += _rows("case-a", scored=40, wrong=12)
        point["groups"][0].update(scored=80, correct=56)
    status, summary, detail, reasons = _classified(build)
    assert status == "fail"
    assert summary.startswith("1 of 12 load conditions fail; leading cause (1 of 1): answers were right at 1 concurrent "
                              "(40 of 40) but wrong in 12 of 40 at 4 concurrent (case-a), so concurrent load may be the "
                              "cause. ")
    causes = [line for line in detail.split("\n") if line.endswith(":")]
    assert causes == ["Answers were right at 1 concurrent (40 of 40) but wrong in 12 of 40 at 4 concurrent (case-a), "
                      "so concurrent load may be the cause:",
                      "The model answered wrong under load (case-c); it was not checked at 1 concurrent:"]
    assert reasons == [rc.reason("correctness_below_limit", attribution="overlapped"),
                       rc.reason("correctness_below_limit", attribution="unchecked")]


def test_an_open_correctness_cause_follows_another_failed_criterion():
    """A few misses at 2 req/s (open) beside a timing failure at 2 req/s: timing leads, sentence and reason alike."""
    from tests.test_load_delivery_diagnosis import _right, _wrong

    def build(by_id):
        _right(by_id["short_long_concurrent_c1"], "case-a", scored=43)
        _wrong(by_id["short_long_constant_r2"], "case-a", scored=30, wrong=1, server_evidenced_concurrency=1)
        by_id["long_short_constant_r2"].update(status="fail", reason_code="timing")
    status, summary, detail, reasons = _classified(build)
    assert status == "fail"
    assert summary.startswith("2 of 12 load conditions fail; leading cause (1 of 2): response timing limit exceeded. ")
    assert ("Answers were right at 1 concurrent (43 of 43) and wrong in 1 of 30 at 2 req/s (case-a), not enough to tie "
            "the misses to load, so the cause is open:") in detail
    assert reasons == [rc.reason("timing_limit_exceeded"), rc.reason("correctness_below_limit", attribution="open")]
