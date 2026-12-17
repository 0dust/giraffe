"""Derive observed correctness changes from saved request evidence."""
from __future__ import annotations

import hashlib
import json
import sys
import re
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

from .conditions import condition_for
from .models import SHAPES, JudgingConfig, RequestRecord, RunReport
from .request_outcome import request_outcome
from .scoring_facts import SCORERS, TOOL_REQUEST_OPTIONS, response_constraint_digest, stop_in_output

CATEGORIES = ("correct_to_incorrect", "incorrect_to_correct", "unchanged_correct", "unchanged_incorrect", "unscored")
CHANGED = ("correct_to_incorrect", "incorrect_to_correct")
REASONS = ("only_in_one_run", "question_changed", "repeated_unpaired", "extra_repeats", "unidentified")
METHOD = (
    "Pairs use saved inputs, response constraints, scoring criteria, and workload conditions. Judged answers "
    "use matching recorded evaluation settings and complete panels. Verified generated "
    "cache-busting text and calibrated Load filler may vary between runs. Repeats are paired only when "
    "one run has a uniform outcome and enough repeats to cover the other. Tool conversations and live "
    "sessions stay unmatched. These observed changes leave run acceptance and the regression verdict unchanged."
)
_SIDES = ("baseline", "current")
_EXCLUDED_SCENARIOS = {"client_cancel", "client_deadline", "sglang_cancel", "backend_cancel"}
_GENERIC_CHECKS = {"access", "serving", "first_output", "generation"}
_LOAD_NONCE = re.compile(r"Notes ([0-9a-f]{32})\n")
_PREFIX_NONCE = re.compile(r"[0-9a-f]{32}\n")
_LOAD_CONDITIONS = ("point_id", "type", "workload", "pattern", "level", "rate", "bursts", "shape", "role",
                    "phase", "interference_mode", "origin")
_LOAD_ARRIVALS = ("constant", "poisson", "bursts")
_TEXT_ROLES = {"system", "user", "assistant", "tool"}
_MULTI_USER_CONDITIONS = ("window_id", "scenario", "population", "phase", "profile", "user_id", "role", "trigger",
                          "heavy_profile", "cohort", "origin", "activation_seconds", "cancellation_role")


def _judging_policy(pack: Any) -> tuple[str, str, dict[str, Any]] | None:
    if not isinstance(pack, dict) or not isinstance(policy := pack.get("judging"), dict):
        return None
    version, rule, settings = (policy.get(key) for key in ("prompt_version", "voting_rule", "settings"))
    if (not isinstance(version, str) or not version or not isinstance(rule, str) or not rule
            or not isinstance(settings, dict) or not JudgingConfig.model_fields.keys() <= settings.keys()):
        return None
    judges = settings["judges"]
    if (not isinstance(judges, list) or not judges or any(
        not isinstance(judge, dict) or not all(
            isinstance(judge.get(key), str) and judge[key].strip() for key in ("name", "url", "model")
        ) for judge in judges
    )):
        return None
    judges = sorted(judges, key=lambda judge: judge["name"])
    if len({judge["name"] for judge in judges}) != len(judges):
        return None
    return version, rule, {**settings, "judges": judges}


class _LoadAdmission(NamedTuple):
    limit: int
    request_ids: frozenset[str]
    peak: Any
    local_drops: Any


class _ScaleDownWindow(NamedTuple):
    start_ms: float
    end_ms: float
    request_ids: frozenset[str]


@dataclass
class _ScaleDownConditions:
    slots: int
    long_cohort_size: int
    followup_ids: frozenset[str]
    drain: _ScaleDownWindow | None
    post: _ScaleDownWindow | None

    def phase(self, record: RequestRecord) -> str | None:
        if record.id not in self.followup_ids or (dispatch := _nonnegative_number(record.dispatch_ms)) is None:
            return None
        drain, post = self.drain, self.post
        in_drain = drain is not None and record.id in drain.request_ids
        in_post = post is not None and record.id in post.request_ids
        if in_drain and in_post or drain and post and drain.end_ms > post.start_ms:
            return None
        if in_drain:
            return "drain" if drain.start_ms <= dispatch < drain.end_ms else None
        if in_post:
            return "post_removal" if post.start_ms <= dispatch < post.end_ms else None
        # Membership in the dispatched cohort and confirmed window boundaries
        # can also establish work before draining and between measured windows.
        if drain and dispatch < drain.start_ms:
            return "before_drain"
        if drain and post and drain.end_ms <= dispatch < post.start_ms:
            return "between_windows"
        return None


@dataclass
class _ReportContext:
    judging: tuple[str, str, dict[str, Any]] | None
    conditions: dict[tuple[str, str], dict[str, Any]]
    windows: dict[tuple[str, str], dict[str, Any]]
    load_admission: dict[tuple[str, str], _LoadAdmission | None]
    scale_down: dict[str, _ScaleDownConditions | None]
    request_options: dict[str, Any]
    response_constraints: str
    pack_constraints: dict[str, str]
    tool_fixture_options: dict[str, dict[str, Any]]
    custom_fingerprint: str | None

    @cached_property
    def panel(self) -> list[tuple[str, str, str]] | None:
        if self.judging is None:
            return None
        return [(judge["name"], judge["url"], judge["model"]) for judge in self.judging[2]["judges"]]

    def constraints(self, record: RequestRecord) -> str:
        tool_fixture = record.workload.get("tool_fixture_id")
        if record.tool_request_options is not None or isinstance(tool_fixture, str):
            fixture_options = self.tool_fixture_options.get(tool_fixture, {}) if isinstance(tool_fixture, str) else {}
            options = self.request_options | fixture_options
            if record.tool_request_options is not None:
                # The client saves the three effective tool options, including
                # their absence when a fixture's choice rule removed one.
                options = {key: value for key, value in options.items() if key not in TOOL_REQUEST_OPTIONS}
                options.update((key, value) for key, value in record.tool_request_options.items()
                               if key in TOOL_REQUEST_OPTIONS)
            return response_constraint_digest(options)
        if record.workload.get("request_source") == "request_pack":
            case_id = record.workload.get("case_id")
            if isinstance(case_id, str):
                return self.pack_constraints.get(case_id, self.response_constraints)
        return self.response_constraints


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _rows(value: Any):
    return (row for row in value if isinstance(row, dict)) if isinstance(value, list) else ()


def _request_ids(value: Any) -> frozenset[str] | None:
    if not isinstance(value, list) or not all(isinstance(identifier, str) and identifier for identifier in value):
        return None
    ids = frozenset(value)
    return ids if len(ids) == len(value) else None


def _nonnegative_number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and 0 <= value <= sys.float_info.max else None


def _load_admission(point: dict[str, Any]) -> _LoadAdmission | None:
    limit = point.get("admission_limit")
    ids = _request_ids(point.get("request_ids"))
    if point.get("pattern") not in _LOAD_ARRIVALS or type(limit) is not int or limit < 1 or ids is None:
        return None
    return _LoadAdmission(limit, ids, point.get("client_peak_inflight"), point.get("local_drops"))


def _scale_down_conditions(
    config: dict[str, Any], target: str, evidence: dict, metrics: dict,
) -> _ScaleDownConditions | None:
    settings = _mapping(config.get("scale_down"))
    if settings.get("target") != target or "concurrency" not in config:
        return None
    concurrency, cohort = settings.get("concurrency"), settings.get("long_cohort_size")
    ceiling = config.get("concurrency")
    if (type(concurrency) is not int or type(cohort) is not int or cohort < 1
            or ceiling is not None and type(ceiling) is not int):
        return None
    # The runner's planned pool includes at least scale-down concurrency,
    # subject to the configured global ceiling.
    slots = min(concurrency, ceiling) - cohort if ceiling is not None else concurrency - cohort
    ids = _request_ids(evidence.get("followup_request_ids"))
    if slots < 1 or ids is None:
        return None
    capacity = _mapping(_mapping(metrics.get("results")).get("capacity"))
    windows = _mapping(_mapping(capacity.get("metrics")).get("windows"))

    def window(phase):
        saved = _mapping(windows.get(phase))
        members = _request_ids(saved.get("request_ids"))
        bounds = _mapping(saved.get("metrics"))
        start, end = _nonnegative_number(bounds.get("start_ms")), _nonnegative_number(bounds.get("end_ms"))
        if members is None or not members <= ids or start is None or end is None or start >= end:
            return None
        return _ScaleDownWindow(start, end, members)

    return _ScaleDownConditions(slots, cohort, ids, window("drain"), window("post_removal"))


def answer_change_context(report: RunReport) -> _ReportContext:
    """Index saved condition and option evidence once for all targets in a comparison."""
    conditions, windows = {}, {}
    targets = _mapping(report.observations.get("targets"))
    for target, evidence in targets.items():
        if not isinstance(evidence, dict):
            continue
        for row in _rows(evidence.get("conditions")):
            condition = _mapping(row.get("condition"))
            if isinstance(identifier := condition.get("id"), str):
                conditions[target, identifier] = _mapping(condition.get("parameters"))
        for window in _rows(_mapping(evidence.get("multi_user")).get("windows")):
            if isinstance(identifier := window.get("id"), str):
                windows[target, identifier] = window
    config = _mapping(report.manifest.get("config"))
    load_admission, scale_down = {}, {}
    for check in report.checks:
        if check.id == "load":
            for point in _rows(check.metrics.get("points")):
                if isinstance(identifier := point.get("id"), str):
                    key = check.target, identifier
                    load_admission[key] = None if key in load_admission else _load_admission(point)
        elif check.id == "scale_down":
            evidence = _mapping(_mapping(targets.get(check.target)).get("scale_down"))
            scale_down[check.target] = (None if check.target in scale_down
                                        else _scale_down_conditions(config, check.target, evidence, check.metrics))
    options = _mapping(config.get("request_options"))
    pack = _mapping(config.get("request_pack"))
    tool_checks = _mapping(config.get("tool_checks"))
    custom_fingerprint = _mapping(report.manifest.get("fixture_pack")).get("custom_sha256")
    return _ReportContext(
        judging=_judging_policy(report.manifest.get("request_pack")),
        conditions=conditions,
        windows=windows,
        load_admission=load_admission,
        scale_down=scale_down,
        request_options=options,
        response_constraints=response_constraint_digest(options),
        pack_constraints={
            case["fixture_id"]: response_constraint_digest(options | _mapping(case.get("options")))
            for case in _rows(pack.get("cases")) if isinstance(case.get("fixture_id"), str)
        },
        tool_fixture_options={
            fixture["fixture_id"]: _mapping(fixture.get("options"))
            for fixture in _rows(tool_checks.get("fixtures")) if isinstance(fixture.get("fixture_id"), str)
        },
        custom_fingerprint=custom_fingerprint if isinstance(custom_fingerprint, str) else None,
    )


def _configured_panel(current: _ReportContext | None, baseline: _ReportContext | None) -> list[tuple[str, str, str]] | None:
    if current is None or baseline is None or current.judging is None or current.judging != baseline.judging:
        return None
    return current.panel


def _scorable(record: RequestRecord, target: str) -> bool:
    evidence = record.evaluation
    if (record.target != target or record.identity is not None or record.intentional
            or record.scenario in _EXCLUDED_SCENARIOS or "prefill" in record.check_ids):
        return False
    if (record.scenario.startswith("load_calibration_")
            or (record.check_ids == ["load"] and not (record.load_point or {}).get("point_id"))):
        return False
    if "multi_user" in record.check_ids and record.workload.get("phase") == "warmup":
        return False
    return (evidence is not None and evidence.scorer in SCORERS
            and (evidence.scorer != "none" or evidence.must_not_contain is not None))


def _score(record: RequestRecord, configured_panel: list[tuple[str, str, str]] | None) -> bool | None:
    evidence = record.evaluation
    if (record.score is None or evidence is None or request_outcome(record) != "ok"
            or record.sent is False or record.evaluation_error is not None):
        return None
    if evidence.must_not_contain is not None:
        if record.forbidden_matches is None:
            return None
        if record.forbidden_matches:
            return False if record.score is False else None
        if evidence.scorer == "none":
            return True if record.score is True else None
    if (evidence.scorer in {"exact", "contains", "choice", "judge", "label"}
            and not evidence.expected_provided and evidence.expected is None):
        return None
    if evidence.scorer == "json" and evidence.schema_ is None:
        return None
    if evidence.scorer == "tool" and evidence.tool_expectation is None:
        return None
    if evidence.scorer == "judge":
        from .judging import aggregate_votes

        judgement = record.judgement
        if judgement is None or configured_panel is None:
            return None
        if sorted((vote.judge, vote.url, vote.model) for vote in judgement.votes) != configured_panel:
            return None
        panel, _ = aggregate_votes(judgement.votes)
        if (judgement.status != panel.status or panel.status == "inconclusive"
                or record.score != (panel.status == "pass")):
            return None
    return record.score


def answer_change_score(record: RequestRecord, context: _ReportContext) -> bool | None:
    """Read the usable score for a retained request referenced by an answer-change pair."""
    return _score(record, context.panel) if _scorable(record, record.target) else None


class _Observation(NamedTuple):
    record: RequestRecord
    score: bool | None

    @property
    def outcome(self) -> str:
        return {True: "correct", False: "incorrect"}.get(self.score, "unscored")


def _load_prompt(record: RequestRecord, content: str) -> str:
    from .concurrent_load import prompt

    workload = record.workload
    preparation = workload.get("input_preparation")
    if (workload.get("request_source") is not None or not isinstance(preparation, dict)
            or preparation.get("count_scope") != "reference_prompt_with_same_width_nonce"
            or record.requested_input_tokens is None
            or preparation.get("target_tokens") != record.requested_input_tokens):
        return content
    shape = ((record.load_point or {}).get("shape") if "load" in record.check_ids else workload.get("profile"))
    if shape not in SHAPES:
        return content
    variant = "short_answer" if shape.endswith("_short") else "long_output"
    if record.fixture_id != f"load.{shape}.{variant}":
        return content
    nonce = _LOAD_NONCE.match(content)
    if nonce is None:
        return content
    filler_chars = content.find("\n", nonce.end()) - nonce.end()
    if filler_chars < 0 or content != prompt(filler_chars, variant, nonce=nonce[1]):
        return content
    return prompt(0, variant, nonce="0" * 32)


def _prefix_prompt(record: RequestRecord, content: str) -> str:
    from .workloads import label_prompt

    group = record.workload.get("prefix_group")
    prefix_chars = record.workload.get("shared_prefix_chars")
    order = record.workload.get("order")
    nonce = _PREFIX_NONCE.match(content)
    if (group not in ("shared", "independent") or record.scenario != f"prefix_{group}"
            or record.fixture_id != f"prefix_{group}.v1" or nonce is None
            or type(prefix_chars) is not int or not nonce.end() <= prefix_chars <= len(content)
            or type(order) is not int or order < 0 or record.workload.get("request_source") is not None):
        return content
    prefix = content[:prefix_chars]
    filler = prefix[nonce.end():]
    if group == "shared":
        unit = " The rock is gray."
        if filler != (unit * (len(filler) // len(unit) + 1))[:len(filler)]:
            return content
    elif not filler.startswith(f"Control {order:04d}: "[:len(filler)]):
        return content
    if content != label_prompt(prefix_chars + 80, prefix) + f"\nTrial {order:04d}.":
        return content
    return content[nonce.end():]


def _messages(record: RequestRecord, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(messages) != 1 or messages[0].get("role") != "user":
        return messages
    original = messages[0].get("content")
    if not isinstance(original, str):
        return messages
    if "load" in record.check_ids or "multi_user" in record.check_ids:
        normalized = _load_prompt(record, original)
    elif "prefix" in record.check_ids:
        normalized = _prefix_prompt(record, original)
    else:
        return messages
    return [{**messages[0], "content": normalized}] if normalized != original else messages


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _comparable_load_admission(
    record: RequestRecord, point: dict[str, Any], current: _ReportContext, other: _ReportContext | None,
) -> bool:
    point_id = point.get("point_id")
    if not isinstance(point_id, str):
        return False
    key = record.target, point_id
    admission = current.load_admission.get(key)
    if admission is None or record.id not in admission.request_ids:
        return False
    if other is None or key not in other.load_admission:
        return True
    previous = other.load_admission[key]
    if previous is None:
        return False
    if admission.limit == previous.limit:
        return True
    lower = min(admission.limit, previous.limit)
    # Hitting the lower limit alone does not show that it changed delivery.
    return all(type(point.peak) is int and 0 < point.peak <= lower
               and type(point.local_drops) is int and point.local_drops == 0
               for point in (admission, previous))


def _condition(
    record: RequestRecord, context: _ReportContext | None, other: _ReportContext | None,
) -> str | None:
    workload = record.workload
    point = record.load_point or {}
    parameters, window = {}, {}
    if context is not None:
        parameters = context.conditions.get((record.target, record.condition_id or record.scenario), {})
        window_id = workload.get("window_id")
        if "multi_user" in record.check_ids and isinstance(window_id, str):
            window = context.windows.get((record.target, window_id), {})
    if (point.get("pattern") in _LOAD_ARRIVALS and context is not None
            and not _comparable_load_admission(record, point, context, other)):
        return None
    scale_down = None
    rate = record.traffic_rate_rps if record.traffic_rate_rps is not None else parameters.get("rate_rps")
    if "scale_down" in record.check_ids and record.scenario == "scale_down_followup":
        rate = _nonnegative_number(record.traffic_rate_rps)
        conditions = context.scale_down.get(record.target) if context is not None else None
        if not rate or conditions is None or (phase := conditions.phase(record)) is None:
            return None
        long_cohort = conditions.long_cohort_size if phase in {"before_drain", "drain"} else None
        scale_down = (phase, conditions.slots, long_cohort)

    think_time, turn_delay = None, None
    user_scenario = workload.get("scenario") or window.get("scenario")
    if "multi_user" in record.check_ids and (
        "think_time_seconds" in workload
        or user_scenario not in ("arrivals", "recovery")
    ):
        sequence = workload.get("request_sequence")
        think_time = (0.0 if type(sequence) is int and sequence == 1
                      else _nonnegative_number(workload.get("think_time_seconds")))
        if think_time is None and (context is not None or sequence is not None):
            return None
    if workload.get("session_id"):
        turn = workload.get("turn_id")
        turn_delay = (0.0 if type(turn) is int and turn == 0
                      else _nonnegative_number(workload.get("configured_delay_seconds")))
        if turn_delay is None and (context is not None or turn is not None):
            return None
    return _digest({
        "condition": record.condition_id,
        "concurrency": workload.get("concurrency", parameters.get("concurrency")),
        "rate_rps": rate,
        "per_user_rate": window.get("requests_per_second"),
        "think_time_seconds": think_time,
        "configured_delay_seconds": turn_delay,
        "scale_down": scale_down,
        "load": {key: point.get(key) for key in _LOAD_CONDITIONS} if point else None,
        "multi_user": {key: workload.get(key) for key in _MULTI_USER_CONDITIONS}
        if "multi_user" in record.check_ids else None,
    })


def _usable_message(message: dict[str, Any]) -> bool:
    role, content = message.get("role"), message.get("content")
    if not isinstance(role, str) or role not in _TEXT_ROLES:
        return False
    if isinstance(content, str) and content.strip():
        return True
    calls = message.get("tool_calls")
    return role == "assistant" and isinstance(calls, list) and bool(calls)


def item_identity(record: RequestRecord, *, response_constraints: str | None = None,
                  check_custom_request: bool = False) -> str | None:
    """Identify the complete saved question and scoring contract within a workload condition."""
    evidence, workload = record.evaluation, record.workload
    if (evidence is None or not evidence.messages or record.tool_conversation is not None
            or not all(_usable_message(message) for message in evidence.messages)
            or workload.get("selection") == "conversation" or record.scenario.startswith("session_live_")
            or (workload.get("mode") == "live" and workload.get("session_id"))
            or ("multi_user" in record.check_ids
                and (workload.get("phase") != "measurement" or not workload.get("user_id")))):
        return None
    custom_request_hash = None
    if check_custom_request and workload.get("request_source") == "custom_fixtures":
        # If effective constraint evidence is missing, exact payload identity
        # can still establish that the compared requests used the same options.
        custom_request_hash = record.request_hash
        if custom_request_hash is None or re.fullmatch(r"[0-9a-f]{64}", custom_request_hash) is None:
            return None
        response_constraints = None
    history = evidence.messages[:-1]
    history_messages = workload.get("history_messages")
    if record.scenario == "prefix_history" and type(workload.get("turn")) is int:
        history_messages = 2 * workload["turn"]
    if history_messages is not None and history_messages != len(history):
        return None
    if record.history_hash is not None and _digest(history) != record.history_hash:
        return None
    body = evidence.model_dump(mode="json", by_alias=True, exclude={"messages"})
    body["messages"] = _messages(record, evidence.messages)
    return _digest({
        "evidence": body,
        "source": workload.get("request_source"),
        "case": workload.get("case_id"),
        "response_constraints": response_constraints,
        "custom_request_hash": custom_request_hash,
        "stream": record.stream,
        "input_tokens": record.requested_input_tokens,
        "output_tokens": record.requested_output_tokens,
        "max_tokens": record.requested_max_tokens,
    })


def _check(record: RequestRecord) -> str:
    if len(record.check_ids) > 1:
        owner = condition_for(record.scenario, record.workload)["check"]
        if owner in record.check_ids and owner not in _GENERIC_CHECKS:
            return owner
    return next((check for check in record.check_ids if check not in _GENERIC_CHECKS),
                record.check_ids[0] if record.check_ids else record.scenario)


def _side(item: _Observation) -> dict[str, Any]:
    return {"request_id": item.record.id, "outcome": item.outcome, "score": item.score}


def _pair(old: list[_Observation], new: list[_Observation]):
    """Pair a repeated question only when one side is uniform and covers the other side."""
    old = sorted(old, key=lambda item: item.record.id)
    new = sorted(new, key=lambda item: item.record.id)
    for label, uniform, other in (("baseline", old, new), ("current", new, old)):
        if len(uniform) >= len(other) and len({item.outcome for item in uniform}) == 1:
            pairs = zip(uniform, other) if label == "baseline" else zip(other, uniform)
            return pairs, label, len(uniform) - len(other)
    return None


def _category(old: _Observation, new: _Observation) -> str:
    before, after = old.outcome, new.outcome
    if "unscored" in (before, after):
        return "unscored"
    if before == after:
        return f"unchanged_{before}"
    return f"{before}_to_{after}"


def answer_changes(current: list[RequestRecord], baseline: list[RequestRecord], target: str, *,
                   current_context: _ReportContext | None = None,
                   baseline_context: _ReportContext | None = None,
                   excluded_multi_user_windows: Collection[str] = ()) -> dict[str, Any] | None:
    """Count one target's transitions when either run has evidence of a scoring contract."""
    records = {"baseline": [r for r in baseline if _scorable(r, target)],
               "current": [r for r in current if _scorable(r, target)]}
    if not any(records.values()):
        return None
    contexts = {"current": current_context, "baseline": baseline_context}
    panel = _configured_panel(current_context, baseline_context)
    custom_options_may_differ = (
        current_context is not None and baseline_context is not None
        and (current_context.custom_fingerprint != baseline_context.custom_fingerprint
             or current_context.response_constraints != baseline_context.response_constraints
             # A custom fixture can activate a shared stop option with its own stop condition.
             or stop_in_output(current_context.request_options) != stop_in_output(baseline_context.request_options)
             or current_context.request_options.get("truncation_side")
             != baseline_context.request_options.get("truncation_side"))
    )
    custom_constraint_evidence = defaultdict(set)
    for side_records in records.values():
        for record in side_records:
            if record.workload.get("request_source") == "custom_fixtures":
                custom_constraint_evidence[record.scenario, record.fixture_id].add(record.response_constraints_sha256 is not None)
    unmatched = {reason: dict.fromkeys(_SIDES, 0) for reason in REASONS}
    groups: dict[str, dict[tuple[str, str, str, str], list[_Observation]]] = {side: defaultdict(list) for side in _SIDES}
    hashes: dict[str, dict[tuple[str, str, str], set[str]]] = {side: defaultdict(set) for side in _SIDES}
    for side in _SIDES:
        context = contexts[side]
        other = contexts["baseline" if side == "current" else "current"]
        for record in records[side]:
            window = record.workload.get("window_id")
            if (panel is None and record.evaluation.scorer == "judge"
                    or "multi_user" in record.check_ids and isinstance(window, str) and window in excluded_multi_user_windows):
                unmatched["unidentified"][side] += 1
                continue
            condition = _condition(record, context, other)
            if condition is None:
                unmatched["unidentified"][side] += 1
                continue
            constraints = (context.constraints(record) if context
                           else response_constraint_digest(record.tool_request_options or {}))
            check_custom_request = False
            if record.workload.get("request_source") == "custom_fixtures":
                evidence = custom_constraint_evidence[record.scenario, record.fixture_id]
                check_custom_request = len(evidence) > 1 or (False in evidence and custom_options_may_differ)
                if record.response_constraints_sha256 is not None:
                    constraints = record.response_constraints_sha256
            digest = item_identity(record, response_constraints=constraints,
                                   check_custom_request=check_custom_request)
            if digest is None:
                unmatched["unidentified"][side] += 1
                continue
            item = (record.scenario, record.fixture_id, condition)
            groups[side][(*item, digest)].append(_Observation(record, _score(record, panel)))
            hashes[side][item].add(digest)
    counts = dict.fromkeys(CATEGORIES, 0)
    changes: dict[str, list[dict[str, Any]]] = {category: [] for category in CHANGED}
    for key in sorted(set(groups["baseline"]) | set(groups["current"])):
        old, new = groups["baseline"].get(key, []), groups["current"].get(key, [])
        if not old or not new:
            side = "baseline" if old else "current"
            item = key[:3]
            reason = ("question_changed" if len(hashes["baseline"].get(item, ())) == 1 == len(hashes["current"].get(item, ()))
                      else "only_in_one_run")
            unmatched[reason][side] += len(old or new)
            continue
        paired = _pair(old, new)
        if paired is None:
            unmatched["repeated_unpaired"]["baseline"] += len(old)
            unmatched["repeated_unpaired"]["current"] += len(new)
            continue
        pairs, surplus_side, surplus = paired
        unmatched["extra_repeats"][surplus_side] += surplus
        repeats = max(len(old), len(new))
        for before, after in pairs:
            category = _category(before, after)
            counts[category] += 1
            if category in changes:
                record = after.record
                changes[category].append({"check": _check(record), "scenario": record.scenario,
                                          "fixture_id": record.fixture_id, "repeats": repeats,
                                          "baseline": _side(before), "current": _side(after)})
    for items in changes.values():
        items.sort(key=lambda item: (item["check"], item["scenario"], item["fixture_id"], item["current"]["request_id"]))
    return {"counts": counts,
            "scorable": {side: len(records[side]) for side in _SIDES},
            "unmatched": {**{side: sum(reason[side] for reason in unmatched.values()) for side in _SIDES},
                          "reasons": unmatched},
            "changes": changes, "method": METHOD}


def total_answer_changes(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Sum per-target counts for the comparison summary."""
    entries = [entry for entry in entries if entry]
    if not entries:
        return None
    return {"counts": {category: sum(entry["counts"].get(category, 0) for entry in entries) for category in CATEGORIES},
            "unmatched": {side: sum(entry["unmatched"].get(side, 0) for entry in entries) for side in _SIDES}}
