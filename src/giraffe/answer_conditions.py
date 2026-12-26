"""Verify answer positions against the workload's saved facts."""
from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

from . import states
from .caps import MAX_SIMULATED_USERS
from .conditions import condition_for, scheduled_multi_user_window
from .load_observations import WINDOW_TOLERANCE_MS
from .models import SHAPES, RequestRecord, RunReport
from .multi_user import simulated_user_id

_LEVELLED_GROUP = re.compile(r"(correctness|json)_c[0-9]+")
_GROUPS = {
    "initial", "warm", "generation", "context", "correctness", "json",
    "recovery_baseline", "recovery", "limits", "cancellation_baseline", "client_cancel", "cancellation_probe",
}
_LOAD_FIELDS = ("type", "workload", "pattern", "level", "rate", "interference_mode")
_USER_ORDINALS = {simulated_user_id(index): index + 1 for index in range(MAX_SIMULATED_USERS)}


def logical_scope(record: RequestRecord) -> str:
    match = _LEVELLED_GROUP.fullmatch(record.scenario)
    return match[1] if match else record.scenario


def logical_source(record: RequestRecord) -> str | None:
    source = record.workload.get("request_source", "builtin")
    return source if source in ("builtin", "custom_fixtures", "request_pack") else None


class AnswerPosition(NamedTuple):
    role: tuple
    trial: tuple | None
    display: dict
    live_multi_user: bool = False


class _ConversationTurn(NamedTuple):
    window: str
    user: str | None
    session: str
    mode: str
    number: int
    turn: int


@dataclass
class _Evidence:
    levels: dict = field(default_factory=dict)
    effective: dict = field(default_factory=dict)
    ledgers: dict = field(default_factory=dict)
    scale_down: dict = field(default_factory=dict)
    users: dict = field(default_factory=dict)
    conversation_turns: dict = field(default_factory=dict)
    membership: Counter = field(default_factory=Counter)
    logprobs: dict = field(default_factory=dict)
    pack_cases: list = field(default_factory=list)
    pack_case_counts: Counter = field(default_factory=Counter)


def _dict(value, *path):
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _rows(value):
    return (row for row in _list(value) if isinstance(row, dict))


def _links(value):
    return Counter(link for link in _list(value) if isinstance(link, str) and link)


def _int(value):
    return value if type(value) is int and value >= 0 else None


def _number(value):
    return float(value) if type(value) in (int, float) and 0 <= value <= sys.float_info.max else None


def _agree(left, right, fields):
    return all(left.get(field) == right.get(field) and type(left.get(field)) is type(right.get(field))
               for field in fields)


def _add_unique(mapping, key, value):
    mapping[key] = None if key in mapping else value


def _index_turns(target, scope, identifier, conversations, turns):
    sessions = _links([item.get("id") for item in _rows(conversations)])
    for number, item in enumerate(map(_dict, _list(conversations)), 1):
        session, mode = item.get("id"), item.get("mode")
        valid = isinstance(session, str) and sessions[session] == 1 and mode in ("fixed", "live")
        for turn, link in enumerate(_list(item.get("turns"))):
            if isinstance(link, str) and link:
                _add_unique(turns, (target, link),
                            _ConversationTurn(scope, identifier, session, mode, number, turn) if valid else None)


def _index_users(target, window, users, turns, membership):
    scope = window["id"]
    assignments = list(_rows(window.get("users")))
    ids = _links([user.get("user_id") for user in assignments])
    for user in assignments:
        identifier = user.get("user_id")
        unique = isinstance(identifier, str) and ids[identifier] == 1
        for sequence, link in enumerate(_list(user.get("request_ids")), 1):
            if isinstance(link, str) and link:
                membership[target, link] += 1
                if unique:
                    users[target, link] = (scope, user, sequence)
        if unique:
            _index_turns(target, scope, identifier, user.get("conversations"), turns)


def _index_scale_down(evidence, metrics):
    scale = _dict(evidence, "scale_down")
    windows = _dict(metrics, "results", "capacity", "metrics", "windows")
    stages = [row for row in _rows(evidence.get("schedule_transitions"))
              if row.get("stage_id") == "scale_down_followup"]
    stage = stages[0] if len(stages) == 1 else {}
    phases = {}
    for phase in ("drain", "post_removal"):
        window = _dict(windows.get(phase))
        bounds = _dict(window.get("metrics"))
        phases[phase] = (_links(window.get("request_ids")), _number(bounds.get("start_ms")),
                         _number(bounds.get("end_ms")))
    drain_end, post_start = phases["drain"][2], phases["post_removal"][1]
    if drain_end is not None and post_start is not None and drain_end > post_start:
        phases.clear()
    return (_links(scale.get("baseline_request_ids")), _links(scale.get("long_request_ids")),
            _links(scale.get("followup_request_ids")), stage, phases)


def answer_positions(report: RunReport) -> dict[int, AnswerPosition]:
    """Index one verified position per report request."""
    context = _Evidence(effective=_dict(report.manifest, "effective_checks"))

    def index_ledger(target, row, members):
        if isinstance(identifier := row.get("id"), str):
            _add_unique(context.ledgers, (target, identifier), (row, members))
        context.membership.update((target, offer["request_id"]) for offer in _rows(row.get("offers"))
                                  if isinstance(offer.get("request_id"), str))

    targets = _dict(report.observations, "targets")
    for target, evidence in targets.items():
        evidence = _dict(evidence)
        _index_turns(target, "sessions", None, _dict(evidence, "sessions").get("sessions"), context.conversation_turns)
        for row in _rows(evidence.get("conditions")):
            condition = _dict(row.get("condition"))
            if isinstance(identifier := condition.get("id"), str):
                _add_unique(context.levels, (target, identifier), _int(_dict(condition, "parameters").get("concurrency")))
        for window in _rows(_dict(evidence, "multi_user").get("windows")):
            index_ledger(target, window, None)
            if isinstance(window.get("id"), str):
                _index_users(target, window, context.users, context.conversation_turns, context.membership)

    for check in report.checks:
        target = check.target
        if check.id == "load":
            for point in _rows(check.metrics.get("points")):
                index_ledger(target, point, _links(point.get("request_ids")))
        elif check.id == "consistency":
            metrics = _dict(check.metrics.get("logprobs"))
            width, repeats = _int(metrics.get("corpus_size")), _int(metrics.get("repetitions"))
            for cell in _rows(metrics.get("conditions")):
                level, shape = _int(cell.get("level")), cell.get("shape")
                if level and shape in ("short", "long"):
                    _add_unique(context.logprobs, (target, f"consistency_c{level}_{shape}"),
                                (width, repeats, _links(cell.get("request_ids"))))
        elif check.id == "scale_down":
            _add_unique(context.scale_down, target, _index_scale_down(_dict(targets, target), check.metrics))

    context.pack_cases = _list(_dict(report.manifest, "request_pack").get("case_ids"))
    context.pack_case_counts = _links(context.pack_cases)
    collisions, candidates = Counter(), {}
    for record in report.requests:
        claims = set()

        def claim(*slot, scope=record.scenario, target=record.target):
            claims.add((target, scope, slot))

        source = logical_source(record)
        position = _decode(record, context, claim, source)
        collisions.update(claims)
        if position is not None and source is not None:
            candidates[id(record)] = (position._replace(role=(source, *position.role)), claims)
    return {row: position for row, (position, claims) in candidates.items()
            if all(collisions[key] == 1 for key in claims)}


def _offer(record, ledger, index, shape_field, steady_origin, outcomes):
    offers = _list(ledger.get("offers"))
    offer = _dict(offers[index]) if index is not None and index < len(offers) else {}
    offset = _number(offer.get("offset_seconds"))
    origin, burst = offer.get("origin"), offer.get("burst_index")
    if (offer.get("request_id") != record.id or offer.get("outcome") not in outcomes
            or offset is None or _number(record.scheduled_offset_ms) != offset * 1000
            or record.traffic_class not in SHAPES or offer.get(shape_field) != record.traffic_class
            or origin not in (steady_origin, "burst")
            or (_int(burst) is None if origin == "burst" else burst is not None)):
        return None
    return offer, (index, offset, origin, burst)


def _load_position(record, context, claim):
    point, index = record.load_point or {}, _int(record.answer_occurrence)
    scope = point.get("point_id")
    if index is not None:
        claim(index, scope=record.scenario.removesuffix(".baseline").removesuffix(".probe"))
        if isinstance(scope, str):
            claim(index, scope=scope)
    if not isinstance(scope, str):
        return None
    details, members = context.ledgers.get((record.target, scope)) or ({}, None)
    pattern, phase = details.get("pattern"), point.get("phase")
    level, rate = _int(details.get("level")), _number(details.get("rate"))
    if (members is None or members[record.id] != 1 or phase not in (None, "baseline", "probe")
            or record.scenario != (f"{scope}.{phase}" if phase else scope)
            or not _agree(point, details, (*_LOAD_FIELDS, "bursts"))):
        return None
    labels = (details.get("type"), details.get("workload"), details.get("interference_mode"),
              point.get("shape"), point.get("role"))
    if any(value is not None and not isinstance(value, str) for value in labels):
        return None
    role = (*labels, pattern, phase)
    display = {"phase": phase, "level": level, "rate": rate}
    if pattern in ("concurrent", "interference"):
        return AnswerPosition(role, None, display) if level and index is None else None
    if (details.get("level") is not None
            or (details.get("rate") is not None if pattern == "bursts" else
                pattern not in ("constant", "poisson") or not rate)
            or context.membership[record.target, record.id] != 1
            or not (data := _offer(record, details, index, "shape", "arrival",
                                   (states.OFFER_STARTED, states.OFFER_CANCELLED)))):
        return None
    offer, trial = data
    if (not _agree(point, offer, ("shape", "origin", "burst_index"))
            or (trial[2] == "burst" and _dict(point, "bursts").get("enabled") is not True)
            or (trial[2] != "burst" and pattern == "bursts")):
        return None
    return AnswerPosition(role, trial, {**display, "attempt": index + 1})


def _multi_user_position(record, context, claim):
    scope, work, link = record.scenario, record.workload, (record.target, record.id)
    window, load_members = context.ledgers.get((record.target, scope)) or ({}, None)
    scenario = window.get("scenario") or work.get("scenario")
    scheduled = scheduled_multi_user_window(scope)
    local = _int(work.get("matched_work_sequence" if window.get("role") else "request_sequence"))
    user_id = work.get("user_id")
    trial = (local,)
    if scheduled:
        trial = (_int(work.get("offer_index")),)
    elif scenario == "repeated_conversations":
        trial = (_int(work.get("conversation_sequence")), _int(work.get("turn_id")))
    if (index := _int(work.get("offer_index"))) is not None:
        claim(index)
        if isinstance(window_id := work.get("window_id"), str):
            claim(index, scope=window_id)
    elif None not in trial and isinstance(user_id, str):
        claim(user_id, *trial)

    population = _int(window.get("population"))
    ordinal = _USER_ORDINALS.get(user_id) if isinstance(user_id, str) else None
    user_scope, user, sequence = context.users.get(link, (None, {}, None))
    profile = user.get("profile")
    policy = tuple(window.get(field) for field in ("role", "trigger", "heavy_profile"))
    if (load_members is not None or work.get("window_id") != scope or user_scope != scope
            or None in trial or not ordinal or not population or ordinal > population
            or not _agree(work, window, ("phase", "population")) or window.get("phase") != "measurement"
            or work.get("scenario") not in (None, scenario)
            or not _agree(work, user, ("user_id", "profile")) or not isinstance(profile, str)
            or any(value is not None and not isinstance(value, str) for value in policy)
            or context.membership[link] != 1 + scheduled):
        return None
    if scheduled != (scenario in ("arrivals", "recovery")):
        return None
    role = (scenario, population, ordinal, profile, *policy)
    display = {"phase": "measurement", "level": population, "user": ordinal}
    if scheduled:
        return _open_loop_position(record, window, user, trial[0], role, display)

    if local != sequence or not (cumulative := _int(work.get("request_sequence"))) or cumulative < sequence:
        return None
    if scenario == "repeated_conversations":
        member = context.conversation_turns.get(link)
        if (member is None or (member.window, member.user, member.number, member.turn) != (scope, user_id, *trial)
                or (work.get("session_id"), work.get("mode")) != (member.session, member.mode)):
            return None
        role = (*role, member.mode)
        display.update(conversation=member.number, turn=member.turn + 1)
    elif scenario in ("repeated_requests", "noisy_neighbors", "cancellation"):
        display["attempt"] = sequence
    else:
        return None
    cancellation = scenario == "cancellation" and window.get("selected_user_id") == user_id
    return AnswerPosition((*role, cancellation), trial, display)


def _open_loop_position(record, window, user, index, role, display):
    work = record.workload
    rate = _number(window.get("requests_per_second"))
    activation = _number(user.get("activation_seconds"))
    data = _offer(record, window, index, "profile", "steady", (states.OFFER_DISPATCHED,))
    if not rate or activation is None or not data:
        return None
    offer, trial = data
    cohort = user.get("cohort")
    scheduled, actual = _number(offer.get("scheduled_ms")), _number(record.scheduled_ms)
    sequences = ("request_sequence", "work_sequence", "matched_work_sequence")
    if (_int(offer.get("index")) != index or offer.get("dispatched") is not True
            or scheduled is None or actual is None or abs(scheduled - actual) > WINDOW_TOLERANCE_MS
            or _number(work.get("activation_seconds")) != activation or not isinstance(cohort, str)
            or not _agree(work, user, ("cohort",)) or any(not _int(work.get(field)) for field in sequences)
            or not _agree(work, offer, ("profile", "origin", "user_id", "cohort", *sequences))):
        return None
    if window.get("scenario") == "recovery":
        trial = (*trial, work["work_sequence"], work["matched_work_sequence"])
    return AnswerPosition(role, trial,
                          {**display, "rate": rate, "attempt": index + 1})


def _scale_down_position(record, context, claim):
    index, offset = _int(record.answer_occurrence), _number(record.scheduled_offset_ms)
    if record.scenario == "scale_down_followup":
        if index is not None:
            claim("index", index)
        if offset is not None:
            claim("offset", offset)
    data = context.scale_down.get(record.target)
    if data is None:
        return None
    baseline, long, followup, stage, phases = data
    ids = (baseline[record.id], long[record.id], followup[record.id])
    if sum(ids) != 1:
        return None
    phase = record.scenario.removeprefix("scale_down_")
    if phase != "followup":
        return AnswerPosition((), None, {}) if phase in ("baseline", "long") and ids[phase == "long"] else None
    rate = _number(record.traffic_rate_rps)
    dispatch, scheduled = _number(record.dispatch_ms), _number(record.scheduled_ms)
    start = _number(stage.get("start_ms"))
    if (not ids[2] or index is None or not rate
            or (stage.get("check_id"), stage.get("kind")) != ("scale_down", "arrival_rate")
            or _number(stage.get("intended_rate_rps")) != rate or None in (dispatch, scheduled, offset, start)
            or abs(start + offset - scheduled) > WINDOW_TOLERANCE_MS):
        return None
    if sum(members[record.id] for members, _, _ in phases.values()) != 1:
        return None
    phase, lower, upper = next((phase, lower, upper) for phase, (members, lower, upper) in phases.items()
                               if members[record.id])
    if lower is None or upper is None or not lower <= dispatch < upper:
        return None
    return AnswerPosition((phase,), (index, offset),
                     {"phase": phase, "rate": rate, "attempt": index + 1})


def _consistency_position(record, context, claim):
    work = record.workload
    round_number, index = _int(work.get("round")), _int(work.get("corpus_index"))
    if work.get("phase") != "priming" and round_number is not None and index is not None:
        claim(round_number, index)
    level, shape = _int(work.get("level")), work.get("input_bucket")
    if not level or shape not in ("short", "long"):
        return None
    cell = (record.target, record.scenario)
    if cell not in context.logprobs and not any(field in work for field in ("logprobs", "corpus_index", "corpus_size")):
        return AnswerPosition((level,), None, {"level": level})
    width, repeats, members = context.logprobs.get(cell) or (None, None, Counter())
    if (None in (round_number, index) or not width or not repeats or not level <= width
            or round_number >= repeats or index >= width or _int(work.get("corpus_size")) != width
            or members[record.id] != 1 or work.get("phase") != "measured"
            or record.scenario != f"consistency_c{level}_{shape}" or record.fixture_id != f"logprob_{shape}_{index}"):
        return None
    return AnswerPosition((level, shape), (round_number, index), {"phase": "measured", "level": level, "attempt": round_number + 1})


def _pack_position(record, context, claim, source):
    work, cases = record.workload, context.pack_cases
    case = work.get("case_id")
    control = record.scenario == "pack_control"
    index = _int(work.get("request_index"))
    if index is not None:
        claim(index, scope="pack_loaded")
    if control and "request_index" not in work:
        claim(record.fixture_id)
        if isinstance(case, str):
            claim(f"pack:{case}")
    if (source != "request_pack" or not isinstance(case, str)
            or context.pack_case_counts[case] != 1 or record.fixture_id != f"pack:{case}"):
        return None
    if control:
        return AnswerPosition((), (0,), {"level": 1}) if "request_index" not in work else None
    level = _int(_dict(context.effective, "correctness").get("concurrency"))
    if index is None or not level or _int(work.get("concurrency")) != level or index >= max(len(cases), level):
        return None
    cycle, slot = divmod(index, len(cases))
    return (AnswerPosition((), (cycle,), {"level": level, "attempt": cycle + 1})
            if cases[slot] == case else None)


def _decode(record, context, claim, source):
    scenario, work = record.scenario, record.workload
    owner = condition_for(scenario)["check"]
    if decoder := _DECODERS.get(owner):
        position = decoder(record, context, claim)
        if (position is not None and owner == "multi_user" and work.get("mode") == "live"
                and context.conversation_turns.get((record.target, record.id)) is not None):
            return position._replace(live_multi_user=True)
        return position
    if scenario in ("pack_control", "pack_loaded"):
        return _pack_position(record, context, claim, source)

    level = context.levels.get((record.target, scenario))
    if owner == "sessions":
        member = context.conversation_turns.get((record.target, record.id))
        if (not member or member.window != "sessions"
                or (work.get("session_id"), work.get("mode"), _int(work.get("turn_id")))
                    != (member.session, member.mode, member.turn)
                or scenario != f"session_{member.mode}_turn{member.turn}"):
            return None
        level = context.levels.get((record.target, f"session_{member.mode}"))
        return AnswerPosition((member.mode,), None, {"level": level, "turn": member.turn + 1})

    scope = logical_scope(record)
    cycle = _int(record.answer_occurrence)
    if scope in _GROUPS:
        if cycle is None:
            return None
        claim(source, record.fixture_id, cycle, scope=scope)
        if not level or (source != "custom_fixtures" and record.condition_id != scenario):
            return None
        if scope in ("correctness", "json"):
            effective_level = _int(_dict(context.effective, scope).get("concurrency"))
            if scenario != f"{scope}_c{level}" or level != effective_level:
                return None
        return AnswerPosition((), (cycle,), {"level": level, "attempt": cycle + 1})
    return AnswerPosition((), None, {"level": level, "rate": _number(record.traffic_rate_rps)})


_DECODERS = {
    "load": _load_position,
    "multi_user": _multi_user_position,
    "scale_down": _scale_down_position,
    "consistency": _consistency_position,
}
