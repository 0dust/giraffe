"""Bounded persistent users on the runner's shared request and budget boundary."""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import uuid
from collections import Counter
from copy import deepcopy
from fractions import Fraction

from giraffe import clock
from giraffe.caps import MAX_SIMULATED_USERS
from giraffe import concurrent_load
from giraffe import reason_codes as rc
from giraffe import states
from giraffe.concurrent_load import OutputProgress, calibrate
from giraffe.load_test import _shape_sources, build_spec
from giraffe.models import (
    CheckResult, LoadTestSettings, _steady_offer_count, scheduled_multi_user_slots,
)
from giraffe.traffic import ExplicitTrafficStage, run_stage
from giraffe.request_outcome import preparation_failure_reason, request_outcome


WINDOW_POLICY = "completed-output-v1"


class _UserOutputProgress(OutputProgress):
    requires_confirmed_answer = True
    first_token = False
    finished = False

    def __init__(self, changed, expire_trigger_admissions):
        super().__init__(changed)
        self.expire_trigger_admissions = expire_trigger_admissions

    def on_first_token(self):
        self.first_token = True
        self.expire_trigger_admissions()
        self.changed.set()

    def set(self):
        super().set()
        self.expire_trigger_admissions()

    def on_answer_reset(self):
        self.first = False
        self.chunks = 0
        self.expire_trigger_admissions()
        self.changed.set()

    def on_stream_finished(self):
        self.finished = True
        self.expire_trigger_admissions()
        self.changed.set()


def _matched_work_sha256(spec, *, nonce=None):
    messages = spec.messages
    if nonce and messages:
        first = messages[0]
        content = first.get("content")
        prefix = concurrent_load.nonce_prefix(nonce)
        # Remove only the generated cache-busting prefix from the identity.
        if isinstance(content, str) and content.startswith(prefix):
            messages = [{**first, "content": content[len(prefix):]}, *messages[1:]]
    return hashlib.sha256(json.dumps({"messages": messages, "options": spec.options,
        "max_tokens": spec.max_tokens, "requested_input_tokens": spec.requested_input_tokens,
        "scorer": spec.scorer, "expected": spec.expected}, sort_keys=True).encode()).hexdigest()


def simulated_user_id(index):
    return f"user-{index + 1:02d}"


# Every id population_plan can assign (one per user up to the level cap): the closed vocabulary of user ids in reasons.
SIMULATED_USER_IDS = frozenset(simulated_user_id(index) for index in range(MAX_SIMULATED_USERS))


def population_plan(settings):
    """A user's assignment never depends on completion order or smaller levels."""
    population = []
    values = settings.think_time_seconds.values
    weights = settings.think_time_seconds.weights
    variable = len({value for index, value in enumerate(values) if weights is None or weights[index]}) > 1
    tasks = (settings.conversations.workloads
             if settings.conversations and settings.conversations.profile == "performance" else [])
    task_weights = [task.weight for task in tasks]
    for index in range(max(settings.levels)):
        user_id = simulated_user_id(index)
        task = None
        if settings.conversations:
            task = (random.Random(f"{settings.seed}:conversation-task:{index}").choices(
                range(len(tasks)), weights=task_weights)[0] if tasks else None)
            profile = "conversation:" + (tasks[task].name if task is not None else "exact_repeat")
        else:
            profile = random.Random(f"{settings.seed}:profile:{index}").choice(settings.shapes)
        population.append({"user_id": user_id, "profile": profile,
            "conversation_workload": task,
            "think_time_plan": {"values": values, "weights": weights,
                "seed_key": f"{settings.seed}:pause:{user_id}" if variable else None}})
    return population


def _window(level, phase, seconds, population):
    return {"id": f"multi_user_{level}_{phase}", "scenario": "repeated_requests",
            "population": level, "phase": phase, "planned_duration_seconds": seconds,
            "start_ms": None, "end_ms": None, "planned_end_ms": None,
            "duration_seconds": 0, "drain_seconds": 0, "drain_reason": None, "cut_short": True,
            "reason": "not started", "users": [
                {**user, "activated_ms": None, "ready_count": 0, "dispatched_count": 0,
                 "request_ids": [], "pending_ready_ms": None, "pending_observed_ms": None,
                 "stop_reason": "not started"} for user in population[:level]]}


def _relative(run, now=None):
    return ((clock.monotonic() if now is None else now) - run.start) * 1000


async def run_window(run, target, client, settings, load_settings, calibration, window, *,
                     sources_by_profile=None, prepared_inputs=None, sequences=None):
    """Close admission at the common cutoff; admitted work keeps its own timeout."""
    start = clock.monotonic()
    intended_end = start + window["planned_duration_seconds"]
    cutoff = min(intended_end, run.deadline)
    window.update(start_ms=_relative(run, start), planned_end_ms=_relative(run, intended_end),
                  end_ms=_relative(run, cutoff), cut_short=cutoff < intended_end, reason=None)
    scenario = window["id"]
    run.start_condition(target.name, scenario, {"population": window["population"],
                        "phase": window["phase"]}, planned=None, planned_kind="duration")
    closed = False
    admission_closed = asyncio.Event()
    changed = asyncio.Event()
    active = {}
    trigger_waiters = {}
    sequences = sequences if sequences is not None else {}

    def trigger_peers():
        return [uid for uid, progress in active.items() if not progress.finished
                and uid not in window.get("heavy_user_ids", [])
                and (not (progress.first_token or progress.first)
                     if window.get("trigger") == "before_output" else progress.chunks >= 2)]

    def cancellation_peers():
        return [uid for uid, progress in active.items() if progress.first and not progress.finished]

    def expire_trigger_admissions():
        if not trigger_waiters or closed or clock.monotonic() >= cutoff:
            return
        peers = trigger_peers() if window["role"] == "probe" else cancellation_peers()
        if not peers:
            for user in trigger_waiters.values():
                user["pending_ready_ms"] = None

    async def wait_for_trigger(eligible_peers):
        while not closed and clock.monotonic() < cutoff:
            changed.clear()
            if eligible_peers():
                return True
            try:
                await asyncio.wait_for(changed.wait(), max(.0001, cutoff - clock.monotonic()))
            except TimeoutError:
                break
        return False

    def close(reason=None):
        nonlocal closed
        if closed:
            return
        closed = True
        admission_closed.set()
        changed.set()
        end = min(clock.monotonic(), cutoff)
        window.update(end_ms=_relative(run, end), duration_seconds=max(0, end - start),
                      cut_short=end < intended_end, reason=reason)
        for user in window["users"]:
            if user["pending_ready_ms"] is not None:
                user["pending_observed_ms"] = window["end_ms"]

    async def pause(seconds):
        if closed or clock.monotonic() >= cutoff:
            return False
        if seconds == 0:
            await asyncio.sleep(0)
        else:
            try:
                async with asyncio.timeout(max(0, min(seconds, cutoff - clock.monotonic()))):
                    await admission_closed.wait()
            except TimeoutError:
                pass
        return not closed and clock.monotonic() < cutoff

    async def user_loop(user):
        user.update(activated_ms=_relative(run), stop_reason=None)
        sequence, conversation_sequence = 0, 0
        preceding_pause = 0

        async def send(spec, finalize=None, *, nonce=None):
            nonlocal sequence
            if closed or clock.monotonic() >= cutoff:
                return None
            sequence += 1
            spec.check_ids = ["multi_user"]
            spec.load_point = None
            spec.workload.update(user_id=user["user_id"], population=window["population"],
                profile=user["profile"], scenario=window["scenario"], phase=window["phase"],
                window_id=scenario, request_sequence=sequence,
                think_time_seconds=preceding_pause)
            if window.get("role"):
                spec.workload.update(role=window["role"], matched_work_sequence=sequence,
                    trigger=window.get("trigger"), heavy_profile=window.get("heavy_profile"),
                    matched_work_sha256=_matched_work_sha256(spec, nonce=nonce))
                sequences[user["user_id"]] = sequences.get(user["user_id"], 0) + 1
                spec.workload["request_sequence"] = sequences[user["user_id"]]
            selected = window.get("selected_user_id") == user["user_id"] and window["phase"] == "measurement"
            cancel_first = selected and sequence == 1
            if selected:
                spec.workload["cancellation_role"] = "selected" if cancel_first else "followup"
                if cancel_first:
                    spec.cancel_after_chunks = settings.cancellation.cancel_after_chunks
            progress = _UserOutputProgress(changed, expire_trigger_admissions)
            heavy = window.get("role") == "probe" and user["user_id"] in window.get("heavy_user_ids", [])
            eligible_peers = cancellation_peers if cancel_first else trigger_peers if heavy else None
            if settings.conversations:
                spec.scenario = scenario
                spec.workload["conversation_sequence"] = conversation_sequence

            def check_admission():
                nonlocal peers, trigger_expired
                if closed or clock.monotonic() >= cutoff:
                    return False
                if eligible_peers:
                    peers = eligible_peers()
                    if not peers or user["pending_ready_ms"] is None:
                        # An expired trigger cannot carry admission wait into a new opportunity.
                        user["pending_ready_ms"] = None
                        trigger_expired = True
                        return False
                return True

            def dispatched():
                user["dispatched_count"] += 1
                user["pending_ready_ms"] = None
                trigger_waiters.pop(user["user_id"], None)
                active[user["user_id"]] = progress
                if heavy:
                    spec.workload.update(trigger=window["trigger"], trigger_ms=_relative(run),
                                         trigger_peer_ids=peers)
                changed.set()

            def finalized(record):
                if finalize:
                    finalize(record)
                user["request_ids"].append(record.id)
                if request_outcome(record) == "not_dispatched":
                    user["stop_reason"] = "request could not be prepared"
                    user["pending_ready_ms"] = None

            while not closed and clock.monotonic() < cutoff:
                if eligible_peers and not await wait_for_trigger(eligible_peers):
                    return None
                if closed or clock.monotonic() >= cutoff:
                    return None
                # Scenario coordination precedes eligibility for shared admission.
                ready = _relative(run)
                user["ready_count"] += 1
                user["pending_ready_ms"] = ready
                spec.workload["ready_ms"] = ready
                if eligible_peers:
                    trigger_waiters[user["user_id"]] = user
                peers = []
                trigger_expired = False
                try:
                    async with run.slot(False, cutoff, target.name) as admitted:
                        if not admitted or closed or clock.monotonic() >= cutoff:
                            return None
                        if not run.allowed(target.name):
                            close(run.stop_reason(target.name) or "target request allowance exhausted")
                            return None
                        try:
                            record = await run.request(target, client, spec, slot_reserved=True,
                                admission_deadline=cutoff, prepared_admission=True, admission_check=check_admission,
                                event=progress, on_start=dispatched, finalize_record=finalized)
                            if not trigger_expired:
                                return record
                        finally:
                            active.pop(user["user_id"], None)
                            expire_trigger_admissions()
                            changed.set()
                finally:
                    trigger_waiters.pop(user["user_id"], None)

        while not closed and clock.monotonic() < cutoff:
            if not run.allowed(target.name):
                close(run.stop_reason(target.name) or "target request allowance exhausted")
                break
            if settings.conversations:
                from giraffe.session_sampling import conversation_turns
                from giraffe.workloads import execute_conversation
                conversation_sequence += 1
                conversation = settings.conversations
                mode = conversation.modes[(conversation_sequence - 1) % len(conversation.modes)]
                task = user["conversation_workload"]
                workload = conversation.workloads[task] if task is not None else None
                seed = conversation.sampling.seed if conversation.sampling else settings.seed
                plan = {"workload": workload, "turns": conversation_turns(conversation, workload,
                    f"{seed}:{user['user_id']}:{conversation_sequence}:{mode}")}
                try:
                    item = await execute_conversation(run, target, client, run.config, conversation, mode,
                        (conversation_sequence - 1) * 32 + int(user["user_id"].split("-")[1]),
                        items=user.setdefault("conversations", []), prepared_inputs=prepared_inputs or {},
                        plan=plan, session_id=f"{target.name}:{scenario}:{user['user_id']}:{conversation_sequence}:{mode}",
                        check="multi_user", send=send, pause=pause)
                except asyncio.CancelledError:
                    user["conversations"][-1]["stop_reason"] = "conversation interrupted"
                    raise
                if item["completed_turns"] < item["planned_turns"] and not closed and clock.monotonic() < cutoff:
                    item["stopped_before_cutoff"] = True
                if not item["turns"]:
                    user["stop_reason"] = item["stop_reason"]
                    break
                pause_sequence = conversation_sequence
            else:
                point = {"id": scenario, "type": "combinations", "workload": "combinations",
                         "pattern": "concurrent", "level": window["population"], "rate": None,
                         "bursts": False, "_source_index": sequence}
                nonce = uuid.uuid4().hex if window.get("role") else None
                spec = build_spec(run, load_settings, point, user["profile"], calibration,
                                  frozen_sources=(sources_by_profile or {}).get(user["profile"]),
                                  nonce=nonce)
                record = await send(spec, nonce=nonce)
                if record is None and clock.monotonic() >= cutoff:
                    break
                pause_sequence = sequence
            preceding_pause = random.Random(f"{settings.seed}:pause:{user['user_id']}:{pause_sequence}").choices(
                settings.think_time_seconds.values, weights=settings.think_time_seconds.weights)[0]
            if user["stop_reason"] == "request could not be prepared":
                if preceding_pause == 0:
                    break
                user["stop_reason"] = None
            if not await pause(preceding_pause):
                break
        if user["pending_ready_ms"] is not None:
            user["pending_observed_ms"] = min(_relative(run), window["end_ms"])
        if user.get("stop_reason") != "request could not be prepared":
            user["stop_reason"] = window["reason"] or user.get("stop_reason")

    order = list(window["users"])
    launch_seed = f"{settings.seed}:launch:{window['population']}:{window['phase']}"
    if window.get("role"):
        # Adding heavy users must not reshuffle the matched short-user order.
        order.sort(key=lambda user: random.Random(f"{launch_seed}:{user['user_id']}").random())
    else:
        random.Random(launch_seed).shuffle(order)
    tasks = [asyncio.create_task(user_loop(user)) for user in order]
    try:
        pending = set(tasks)
        while pending and not closed:
            reason = run.stop_reason(target.name)
            if reason or not run.allowed(target.name):
                close(reason or run.stop_reason(target.name) or "target request allowance exhausted")
                break
            if clock.monotonic() >= cutoff:
                close(states.STOP_MAX_DURATION if cutoff < intended_end else None)
                break
            done, pending = await asyncio.wait(pending, timeout=min(.025, cutoff-clock.monotonic()),
                                               return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        close(run.stop_reason(target.name))
        reason = run.stop_reason(target.name)
        if reason and reason != states.STOP_REQUEST_BUDGET:
            for task in tasks:
                task.cancel()
        await asyncio.gather(*tasks)
    except BaseException:
        if closed:
            window["drain_reason"] = run.stop_reason(target.name) or "execution cancelled"
        close(run.stop_reason(target.name) or "execution cancelled")
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        window["drain_seconds"] = max(0, (_relative(run) - window["end_ms"]) / 1000)
        for user in window["users"]:
            for item in user.get("conversations", []):
                item["completed_turns"] = len(item["turns"])
                if item["completed_turns"] < item["planned_turns"] and not item["stop_reason"]:
                    item["stop_reason"] = window["reason"] or window["drain_reason"] or "conversation interrupted"
            if user["pending_ready_ms"] is not None:
                user["pending_observed_ms"] = window["end_ms"]
            if user.get("stop_reason") != "request could not be prepared":
                user["stop_reason"] = window["reason"] or user.get("stop_reason")
        if window["cut_short"]:
            run.mark_unfinished(target.name, ["multi_user"])
        run.finish_condition(target.name, scenario,
                             {"population": window["population"], "phase": window["phase"]},
                             reason=window["reason"])


def _offer_plan(window, settings):
    offers = []
    recovery = window["scenario"] == "recovery"
    rate = window["requests_per_second"]
    period = 1 / Fraction(str(rate))
    for user in window["users"]:
        uid = user["user_id"]
        activation = 0 if recovery else settings.arrivals.activations.get(uid, 0)
        cohort = "shared" if recovery else "newcomer" if activation else "incumbent"
        user.update(cohort=cohort, activation_seconds=activation)
        start = Fraction(str(activation))
        for index in range(_steady_offer_count(window["planned_duration_seconds"], activation, rate)):
            offers.append({"user_id": uid, "profile": user["profile"], "cohort": cohort,
                           "offset_seconds": float(start + index * period), "origin": "steady"})
    if not recovery:
        users = {u["user_id"]: u for u in window["users"]}
        for burst_index, burst in enumerate(settings.arrivals.bursts):
            for index in range(burst.requests):
                user = users[burst.user_id]
                offers.append({"user_id": burst.user_id, "profile": user["profile"], "cohort": user["cohort"],
                    "offset_seconds": burst.offer_offset(index),
                    "origin": "burst", "burst_index": burst_index})
    priority = {user["user_id"]: random.Random(f"{settings.seed}:offer:{user['user_id']}").random()
                for user in window["users"]}
    offers.sort(key=lambda offer: (offer["offset_seconds"], priority[offer["user_id"]]))
    for index, offer in enumerate(offers):
        offer.update(index=index, outcome="not_offered", offered=False, dispatched=False, request_id=None)
    return offers


def _offer_counts(offers):
    return {"planned": len(offers), "offered": sum(o["offered"] for o in offers),
            **{name: sum(o["outcome"] == name for o in offers) for name in
               ("dispatched", "dropped_local", "dropped_late", "unissued", "not_offered")}}


def _arrival_transitions(sending, activations, per_user_rate, planned_seconds):
    start = sending["start_ms"]
    end = min(sending["end_ms"], start + planned_seconds*1000)
    active = activations[0]
    left = start
    for offset, count in sorted(activations.items()):
        if not offset:
            continue
        at = start + offset*1000
        if at >= end:
            break
        yield {**sending, "start_ms": left, "end_ms": at, "intended_rate_rps": active*per_user_rate}
        left = at
        active += count
    if left < end:
        yield {**sending, "start_ms": left, "end_ms": end, "intended_rate_rps": active*per_user_rate}


async def run_arrival_window(run, target, client, settings, load_settings, calibration, window, *,
                             sources_by_profile, sequences):
    offers = window["offers"]
    users = {u["user_id"]: u for u in window["users"]}
    activations = Counter(user["activation_seconds"] for user in users.values())
    bursts = [offer for offer in offers if offer["origin"] == "burst"]
    staged_arrivals = bool(bursts or any(activations))
    per_user_rate = window["requests_per_second"]
    offered = 0
    work_counts = {}
    for offer in offers:
        uid = offer["user_id"]
        work_counts[uid] = work_counts.get(uid, 0) + 1
        sequences[uid] = sequences.get(uid, 0) + 1
        offer["request_sequence"] = sequences[uid]
        work_index = work_counts[uid] + window.get("work_sequence_start", 0)
        offer["work_sequence"] = work_index
        offer["matched_work_sequence"] = ((work_index-1) % window["control_work_count"] + 1
                                           if window.get("control_work_count") else work_index)

    def reserve():
        nonlocal offered
        if not run.reserve_offer(target.name):
            return False
        offer = offers[offered]
        offer["offered"] = True
        user = users[offer["user_id"]]
        user["ready_count"] += 1
        if user["activated_ms"] is None:
            user["activated_ms"] = _relative(run)
        offered += 1
        return True

    def build(index):
        offer = offers[index]
        point = {"id": window["id"], "type": "combinations", "workload": "combinations",
                 "pattern": "constant", "level": window["population"], "rate": window["requests_per_second"],
                 "bursts": offer["origin"] == "burst",
                 "_source_index": offer["matched_work_sequence"]-1}
        recovery = window["scenario"] == "recovery"
        nonce = (uuid.uuid4().hex if recovery else hashlib.sha256(
            f"{settings.seed}:{window['population']}:{offer['user_id']}:{offer['matched_work_sequence']}".encode()
        ).hexdigest()[:32])
        spec = build_spec(run, load_settings, point, offer["profile"], calibration,
                          frozen_sources=sources_by_profile.get(offer["profile"]), nonce=nonce)
        spec.load_point = None
        spec.workload.update({key: offer[key] for key in ("user_id", "profile", "cohort", "origin",
            "request_sequence", "work_sequence", "matched_work_sequence")})
        spec.workload.update(offer_index=index, population=window["population"], scenario=window["scenario"],
            phase=window["phase"], role=window["role"], window_id=window["id"],
            activation_seconds=users[offer["user_id"]]["activation_seconds"],
            matched_work_sha256=_matched_work_sha256(spec, nonce=nonce if recovery else None))
        return spec

    lag_tolerance_ms = 100

    async def send(spec, annotate, check_admission):
        offer = offers[spec.workload["offer_index"]]
        user = users[offer["user_id"]]
        if user.get("stop_reason") == "request could not be prepared":
            run.refund_offer(target.name)
            return None
        spec.workload["ready_ms"] = spec.workload["scheduled_ms"]

        def started():
            offer["dispatched"] = True
            user["dispatched_count"] += 1

        def finished(record):
            annotate(record)
            # This schedule uses its own window ID and offer ledger.
            record.traffic_rate_rps = None
            offer["request_id"] = record.id
            user["request_ids"].append(record.id)
            if request_outcome(record) == "not_dispatched":
                user["stop_reason"] = "request could not be prepared"

        return await run.request(target, client, spec, slot_reserved=True, budget_reserved=True,
                                 admission_deadline=run.deadline, admission_check=check_admission,
                                 on_start=started, finalize_record=finished)

    def stop():
        reason = run.stop_reason(target.name)
        return None if reason == states.STOP_REQUEST_BUDGET else reason

    run.start_condition(target.name, window["id"], planned=len(offers))
    window.update(start_ms=_relative(run), end_ms=_relative(run)+window["planned_duration_seconds"]*1000,
                  planned_end_ms=_relative(run)+window["planned_duration_seconds"]*1000, reason=None)
    transitions = run.observations[target.name].setdefault("schedule_transitions", [])
    # The shared scheduler observes one interval. Expand it at the actual
    # sending boundary for plans with activations or separate burst offers.
    stage_rows = [] if staged_arrivals else transitions
    max_in_flight = scheduled_multi_user_slots(run.config)
    evidence = await run_stage(traffic=ExplicitTrafficStage(duration_seconds=window["planned_duration_seconds"],
        max_in_flight=max_in_flight,
        scheduler_lag_tolerance_ms=lag_tolerance_ms),
        rate_rps=per_user_rate*activations[0],
        stage_index=0, execute=send, reserve_offer=reserve, try_acquire=run.try_acquire_slot,
        release=run.release_slot, stop_reason=stop, deadline=run.deadline,
        schedule_override=[(o["offset_seconds"], o["profile"]) for o in offers], spec_factory=build,
        check_id="multi_user", scenario=window["id"], run_start=run.start,
        on_drop=lambda: run.drop_offer(target.name, window["id"]),
        schedule_observations=stage_rows, schedule_stage_id=window["id"],
        schedule_label=window["role"], schedule_pattern="steady_with_bursts" if bursts else "constant")
    if staged_arrivals:
        sending, drain = stage_rows
        transitions.extend(_arrival_transitions(sending, activations, per_user_rate, window["planned_duration_seconds"]))
        transitions.append(drain)
    start = _relative(run, evidence.started_monotonic)
    end = start + evidence.sending_seconds*1000
    for index, offer in enumerate(offers):
        raw = evidence.outcomes[index]
        offer["outcome"] = ("dispatched" if offer["dispatched"] else raw if raw in {"dropped_local", "dropped_late"}
                            else "unissued" if offer["offered"] else "not_offered")
        offer["scheduled_ms"] = start + offer["offset_seconds"]*1000
        offer["scheduler_lag_ms"] = evidence.offer_lags_ms[index]
    accounting = _offer_counts(offers)
    window.update(start_ms=start, end_ms=end, planned_end_ms=start+window["planned_duration_seconds"]*1000,
        duration_seconds=evidence.sending_seconds, drain_seconds=max(0, evidence.observation_seconds-evidence.sending_seconds),
        cut_short=evidence.interrupted, reason="; ".join(evidence.reasons) or None,
        drain_reason="Drain interrupted" if evidence.drain_expired else None,
        offer_accounting=accounting, peak_in_flight=run.peak.get((target.name, window["id"]), 0),
        max_in_flight=min(max_in_flight, run.slots.maxsize), slot_limit_reached=bool(accounting["dropped_local"]),
        planned_requests_per_second=len(offers)/window["planned_duration_seconds"],
        dispatched_requests_per_second=sum(o["dispatched"] for o in offers)/evidence.sending_seconds
            if evidence.sending_seconds else None,
        scheduler_stalls=[{"start_ms": start+a*1000, "end_ms": start+b*1000} for a, b in evidence.stalls])
    if bursts:
        window["burst_offer_accounting"] = _offer_counts(bursts)
    offers_by_user = {user["user_id"]: [] for user in window["users"]}
    for offer in offers:
        offers_by_user[offer["user_id"]].append(offer)
    for user in window["users"]:
        own = offers_by_user[user["user_id"]]
        user.update(offer_accounting=_offer_counts(own), scheduled_activation_ms=start+user["activation_seconds"]*1000,
                    stop_reason=(user["stop_reason"] if user.get("stop_reason") == "request could not be prepared"
                                 else window["reason"]), active_duration_seconds=max(0, (end-user["activated_ms"])/1000)
                        if user["activated_ms"] is not None else 0)
    run.finish_condition(target.name, window["id"], reason=window["reason"])
    if evidence.interrupted:
        run.mark_unfinished(target.name, ["multi_user"])
    if asyncio.current_task().cancelling():
        raise asyncio.CancelledError


def _planned_observation(settings, *, include_offers=True):
    population = population_plan(settings)
    windows = []
    for level in settings.levels:
        if "arrivals" in settings.scenarios:
            window = _window(level, "measurement", settings.duration_seconds, population)
            window.update(id=f"multi_user_{level}_arrivals", scenario="arrivals", role="arrivals",
                          requests_per_second=settings.arrivals.requests_per_second)
            windows.append(window)
        if "recovery" in settings.scenarios:
            recovery = settings.recovery
            for role, seconds, rate in (("control", recovery.control_seconds, recovery.lighter_requests_per_second),
                    ("sustained", recovery.sustained_seconds, recovery.sustained_requests_per_second),
                    ("lighter", recovery.lighter_seconds, recovery.lighter_requests_per_second)):
                window = _window(level, "measurement", seconds, population)
                window.update(id=f"multi_user_{level}_recovery_{role}", scenario="recovery", role=role,
                    requests_per_second=rate, control_window_id=f"multi_user_{level}_recovery_control",
                    sustained_window_id=f"multi_user_{level}_recovery_sustained",
                    control_work_count=_steady_offer_count(recovery.control_seconds, 0, recovery.lighter_requests_per_second),
                    work_sequence_start=_steady_offer_count(recovery.sustained_seconds, 0, recovery.sustained_requests_per_second)
                        if role == "lighter" else 0)
                windows.append(window)
        if "repeated_requests" in settings.scenarios:
            if settings.warmup_seconds:
                windows.append(_window(level, "warmup", settings.warmup_seconds, population))
            windows.append(_window(level, "measurement", settings.duration_seconds, population))
        if "noisy_neighbors" in settings.scenarios:
            neighbors = settings.noisy_neighbors
            heavy_ids = neighbors.heavy_user_ids or [user["user_id"] for user in population[:neighbors.heavy_user_count]]
            for profile in neighbors.heavy_profiles:
                for trigger in neighbors.triggers:
                    control_id = f"multi_user_{level}_neighbors_{profile}_{trigger}_control"
                    for role in ("control", "probe"):
                        window = _window(level, "measurement", settings.duration_seconds, population)
                        window.update(id=f"multi_user_{level}_neighbors_{profile}_{trigger}_{role}",
                                      scenario="noisy_neighbors", role=role, trigger=trigger,
                                      heavy_profile=profile, heavy_user_ids=heavy_ids, control_window_id=control_id)
                        window["users"] = [dict(user, profile=profile if user["user_id"] in heavy_ids else "short_short")
                                           for user in window["users"] if role == "probe" or user["user_id"] not in heavy_ids]
                        windows.append(window)
        if "cancellation" in settings.scenarios:
            window = _window(level, "measurement", settings.duration_seconds, population)
            window.update(id=f"multi_user_{level}_cancellation", scenario="cancellation", role="cancellation",
                          selected_user_id=settings.cancellation.user_id)
            for user in window["users"]:
                user["profile"] = "short_long"
            windows.append(window)
    if settings.conversations:
        for window in windows:
            window["scenario"] = "repeated_conversations"
    if settings.warmup_seconds:
        expanded = []
        for window in windows:
            if window["scenario"] in {"arrivals", "recovery"} and window["role"] in {"arrivals", "control"}:
                warmup = _window(window["population"], "warmup", settings.warmup_seconds, population)
                warmup.update(id=window["id"]+"_warmup", scenario=window["scenario"], role="warmup")
                expanded.append(warmup)
            elif window.get("role") and window["scenario"] not in {"arrivals", "recovery"}:
                warmup = deepcopy(window)
                warmup.update(id=window["id"] + "_warmup", phase="warmup",
                              planned_duration_seconds=settings.warmup_seconds)
                expanded.append(warmup)
            expanded.append(window)
        windows = expanded
    for window in windows:
        if window["scenario"] in {"arrivals", "recovery"} and window["phase"] == "measurement":
            arrivals = window["scenario"] == "arrivals"
            duration = window["planned_duration_seconds"]
            level = window["population"]
            window["scheduled_offers"] = (settings.arrivals.offer_count(duration, level) if arrivals else
                _steady_offer_count(duration, 0, window["requests_per_second"])*level)
            if include_offers:
                window["offers"] = _offer_plan(window, settings)
                window["offer_accounting"] = _offer_counts(window["offers"])
                offers_by_user = {user["user_id"]: [] for user in window["users"]}
                for offer in window["offers"]:
                    offers_by_user[offer["user_id"]].append(offer)
                for user in window["users"]:
                    user["offer_accounting"] = _offer_counts(offers_by_user[user["user_id"]])
    return {"version": 1, "window_policy": WINDOW_POLICY,
            "settings": settings.model_dump(mode="json"), "population": population,
            "windows": windows, "calibrations": []}


def _plan_condition(run, target, window):
    planned = window.get("scheduled_offers")
    run.plan_condition(target.name, window["id"], {"population": window["population"], "phase": window["phase"]},
                       planned=planned, planned_kind="exact" if planned is not None else "duration")


async def execute(run, target, client):
    settings = run.config.multi_user
    observation = _planned_observation(settings)
    windows = observation["windows"]
    run.observations[target.name]["multi_user"] = observation
    for window in windows:
        _plan_condition(run, target, window)
    load_settings = LoadTestSettings(profile=settings.profile,
                                     request_timeout_seconds=run.config.request_timeout_seconds)
    if run.config.custom_fixtures:
        from giraffe.fixtures import load_custom_fixtures
        run.load_custom_specs = load_custom_fixtures(run.config.custom_fixtures)
    sources = run.pack_specs or getattr(run, "load_custom_specs", [])
    # Resolve candidates once from saved inputs, never from later peer results.
    profiles = {user["profile"] for window in windows for user in window["users"]}
    sources_by_profile = {profile: tuple(_shape_sources(load_settings, profile.split("_")[0], sources))
                          for profile in profiles} if sources and not settings.conversations else {}
    calibration = {}
    prepared_inputs = {}
    reason = None
    try:
        if settings.conversations:
            from giraffe.session_sampling import prepare_session_input
            conversation = settings.conversations
            distribution = conversation.sampling.input_tokens if conversation.sampling else None
            if distribution:
                tokens_to_prepare = [value for index, value in enumerate(distribution.values)
                                     if distribution.weights is None or distribution.weights[index] > 0]
                turn_counts = conversation.sampling.turn_count
                max_turns = max(value for index, value in enumerate(turn_counts.values)
                    if turn_counts.weights is None or turn_counts.weights[index] > 0) if turn_counts else None
                assigned_tasks = sorted({user["conversation_workload"] for window in windows for user in window["users"]})
                for index in assigned_tasks:
                    task = conversation.workloads[index]
                    for prompt in task.turns[:int(max_turns) if max_turns is not None else None]:
                        for tokens in tokens_to_prepare:
                            if not run.allowed(target.name):
                                break
                            key = prompt, tokens
                            if key not in prepared_inputs:
                                prepared_inputs[key] = await prepare_session_input(run, target, prompt, tokens)
        elif not (run.pack_specs or getattr(run, "load_custom_specs", [])):
            for shape in sorted(profiles):
                if not run.allowed(target.name):
                    reason = run.stop_reason(target.name) or "target request allowance exhausted"
                    break
                size, output = shape.split("_")
                key = size, "short_answer" if output == "short" else "long_output"
                if key not in calibration:
                    calibration[key] = await calibrate(run, target, client, load_settings, *key)
                    observation["calibrations"].append(calibration[key])
                if calibration[key]["status"] not in {"calibrated"}:
                    reason = calibration[key].get("reason") or "input preparation unavailable"
                    break
        sequences = {}
        for window in windows:
            if reason or not run.allowed(target.name):
                reason = reason or run.stop_reason(target.name) or "target request allowance exhausted"
                window["reason"] = reason
                for user in window["users"]:
                    user["stop_reason"] = reason
                run.mark_unfinished(target.name, ["multi_user"])
                continue
            if "offers" in window:
                await run_arrival_window(run, target, client, settings, load_settings, calibration, window,
                                         sources_by_profile=sources_by_profile, sequences=sequences)
            else:
                await run_window(run, target, client, settings, load_settings, calibration, window,
                                 sources_by_profile=sources_by_profile, prepared_inputs=prepared_inputs, sequences=sequences)
    finally:
        from giraffe.overlap import scheduling_delay_windows
        observation["scheduling_delay_windows"] = [
            {"start_ms": start, "end_ms": end}
            for start, end in scheduling_delay_windows(run).windows]


def result(run, target):
    from giraffe.multi_user_metrics import fairness_applies, summarize
    from giraffe.overlap import scheduling_delay_windows

    observation = run.observations[target.name].get("multi_user")
    if observation is None:
        observation = _planned_observation(run.config.multi_user)
        reason = run.stop_reason(target.name) or "Target execution did not start."
        for window in observation["windows"]:
            window["reason"] = reason
            for user in window["users"]:
                user["stop_reason"] = reason
        run.observations[target.name]["multi_user"] = observation
    observation["scheduling_delay_windows"] = [
        {"start_ms": start, "end_ms": end}
        for start, end in scheduling_delay_windows(run).windows]
    records = [r for r in run.records if r.target == target.name and "multi_user" in r.check_ids]
    health = getattr(run, "timing_health", None)
    summary = summarize(observation, records, timing_health=health.snapshot() if health else None,
                        legacy_max_lag_ms=run.max_lag_ms)
    observation["summary"] = summary
    for window in summary["windows"]:
        if "scheduled_offers" in window:
            if (target.name, window["id"]) not in run.conditions:
                _plan_condition(run, target, window)
            run.finish_condition(target.name, window["id"], reason=window["reason"], verdict=window["status"])
    status = summary["status"]
    # The verdict's reasons, one per sentence in sentence order (``reason`` below is the preparation sentence).
    why = []
    if status == "measured":
        message = "Per-user delivery measured; no acceptance criteria selected."
        why = [rc.reason("missing_acceptance_limit")]
    elif status == "fail":
        messages = []
        if summary["failed_user_windows"]:
            worst = summary["worst_user"]
            messages.append(f"{summary['failed_user_windows']} user measurements failed; "
                            f"{worst['user_id']} at {worst['population']} users: " + " ".join(worst["reasons"]))
            why.append(rc.reason("user_criteria_failed", failed_user_windows=summary["failed_user_windows"],
                                 user_id=worst["user_id"], population=worst["population"]))
        fairness_failures = [window for window in summary["windows"]
                             if fairness_applies(window)
                             and window.get("fairness", {}).get("status") == "fail"]
        if fairness_failures:
            messages.append("Observed delivery fairness failed. " + " ".join(
                (f"Recovery {window['role']} phase. " if window.get("scenario") == "recovery" else "")
                + " ".join(window["fairness"]["reasons"]) for window in fairness_failures))
            unfair = max(fairness_failures, key=lambda window: window["fairness"]["ratio"])
            why.append(rc.reason("delivery_fairness_failed", ratio=unfair["fairness"]["ratio"],
                                 limit=unfair["fairness"]["threshold"], role=unfair["role"])
                       if unfair.get("role") else
                       rc.reason("delivery_fairness_failed", ratio=unfair["fairness"]["ratio"],
                                 limit=unfair["fairness"]["threshold"]))
        interference_failures = [user for window in summary["windows"]
                                 for user in window.get("interference", {}).get("users", []) if user["status"] == "fail"]
        if interference_failures:
            messages.append("Observed noisy-neighbor interference failed. " + " ".join(
                f"{user['user_id']}: {' '.join(user['reasons'])}" for user in interference_failures))
            why.append(rc.reason("noisy_neighbor_interference_failed",
                                 user_ids=list(dict.fromkeys(user["user_id"] for user in interference_failures)),
                                 slowdown=max(user["slowdown"] for user in interference_failures),
                                 limit=summary["settings"].get("noisy_neighbors", {}).get("max_slowdown")))
        for window in summary["windows"]:
            followup = window.get("cancellation", {}).get("followup", {})
            if followup.get("status") == "fail":
                messages.append("Same-user cancellation follow-up failed for "
                                + window["cancellation"]["selected_user_id"] + ".")
                why.append(rc.reason("followup_failed", user_id=window["cancellation"]["selected_user_id"]))
        recovery_failures = [user for window in summary["windows"]
                             for user in window.get("recovery", {}).get("users", []) if user["status"] == "fail"]
        if recovery_failures:
            messages.append("Observed per-user recovery failed. " + " ".join(
                f"{user['user_id']}: {' '.join(user['reasons'])}" for user in recovery_failures))
            # per_user_recovery_failed is not registered: a failed recovery comparison also fails the user
            # (multi_user_metrics folds it into the user status), so user_criteria_failed always leads (D21).
        message = " ".join(messages)
    elif status == "pass":
        message = "Every measured user met the selected criteria over the common windows."
    else:
        message = "Per-user acceptance is inconclusive because required evidence is incomplete."
        why = [rc.reason("multi_user_evidence_incomplete")]
    if status == "measured" and (reason := preparation_failure_reason(records)):
        message += " " + reason
        why.append(rc.reason("not_dispatched"))
    return CheckResult(id="multi_user", target=target.name, title="Multi-user",
                       status="inconclusive" if status == "measured" else status,
                       summary=message, metrics={"multi_user": summary},
                       evidence_ids=[r.id for r in records], reasons=why)
