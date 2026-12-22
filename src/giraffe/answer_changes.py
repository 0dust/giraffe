"""Derive observed correctness changes from saved request evidence."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product
from typing import Any, NamedTuple

from pydantic import ValidationError

from . import states
from .answer_conditions import AnswerPosition, answer_positions, logical_scope
from .client import completion_url
from .conditions import condition_for
from .models import JUDGE_VOTING_RULE, JudgeEndpoint, RequestRecord, RunReport, known_request_counts
from .question_identity import GRADING_VERSIONS, validated_question_version
from .request_outcome import request_outcome
from .transport import inference_header_bindings

CATEGORIES = ("correct_to_incorrect", "incorrect_to_correct", "unchanged_correct", "unchanged_incorrect", "unscored")
CHANGED = ("correct_to_incorrect", "incorrect_to_correct")
REASONS = ("only_in_one_run", "question_changed", "repeated_unpaired", "extra_repeats", "unidentified",
           "task_compatibility_unknown", "grading_changed", "missing_identity")
METHOD = (
    "Pairs use the saved question version, workload role, effective task constraints, and grading rules. "
    "Serving conditions and sampling may differ between runs. Links for interchangeable repeats are representative."
)
_SIDES = ("baseline", "current")
_BLOCK_REASONS = ("unidentified", "grading_changed", "only_in_one_run")
_EXCLUDED_SCENARIOS = {"client_cancel", "client_deadline", "sglang_cancel", "backend_cancel", "recovery_prime"}
_GENERIC_CHECKS = {"access", "serving", "first_output", "generation"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class _JudgingPolicy:
    prompt_version: str
    voting_rule: str
    max_output_tokens: int
    panel: tuple[tuple[str, str, str], ...]
    credential_bindings: tuple
    raw_panel: tuple[tuple[str, str, str], ...] = field(compare=False)


def _judging_policy(pack: Any) -> _JudgingPolicy | None:
    if not isinstance(pack, dict) or not isinstance(policy := pack.get("judging"), dict):
        return None
    version, rule, settings = (policy.get(key) for key in ("prompt_version", "voting_rule", "settings"))
    if (not isinstance(version, str) or not version or rule != JUDGE_VOTING_RULE
            or not isinstance(settings, dict)
            or type(cap := settings.get("max_output_tokens")) is not int or cap < 1):
        return None
    judges = settings.get("judges")
    if not isinstance(judges, list) or not judges:
        return None
    required = {"name", "url", "model", "headers_env", "api_key_env"}
    if any(not isinstance(judge, dict) or not required <= judge.keys() for judge in judges):
        return None
    try:
        endpoints = sorted((JudgeEndpoint.model_validate(judge, strict=True) for judge in judges),
                           key=lambda judge: judge.name)
    except ValidationError:
        return None
    if (any(not (judge.name.strip() and judge.url.strip() and judge.model.strip()) for judge in endpoints)
            or len({judge.name for judge in endpoints}) != len(endpoints)):
        return None
    raw_panel = tuple((judge.name, judge.url, judge.model) for judge in endpoints)
    try:
        panel = tuple((name, completion_url(url), model) for name, url, model in raw_panel)
    except ValueError:
        return None
    bindings = []
    for judge in endpoints:
        key, headers = inference_header_bindings(judge.api_key_env, judge.headers_env)
        by_name: dict[str, list[str]] = defaultdict(list)
        for name, ref in headers.items():
            # Order matters for repeated fields that survive transport overrides.
            by_name[name.lower()].append(ref)
        bindings.append((key, tuple(sorted((name, tuple(refs)) for name, refs in by_name.items()))))
    return _JudgingPolicy(version, rule, cap, panel, tuple(bindings), raw_panel)


@dataclass
class _ReportContext:
    positions: dict[int, AnswerPosition]
    judging: _JudgingPolicy | None
    revisions: dict[str, int]
    references: dict[str, RequestRecord]
    citations: dict[str, list[str]]
    incomplete_targets: set[str]
    incomplete_records: bool
    retention: str


def answer_change_context(report: RunReport) -> _ReportContext:
    """Index the saved evidence once for all targets in a comparison."""
    raw_revisions = report.manifest.get("grading_versions")
    revisions = {key: value for key, value in raw_revisions.items()
                 if key in GRADING_VERSIONS and type(value) is int and value > 0} if isinstance(raw_revisions, dict) else {}
    occurrences = Counter(record.id for record in report.requests)
    references = {record.id: record for record in report.requests if record.id and occurrences[record.id] == 1}
    saved_counts = report.observations.get("request_counts")
    counts = known_request_counts(saved_counts)
    retained = Counter(record.target for record in report.requests
                       if record.scenario not in states.SETUP_PROBE_SCENARIOS)
    incomplete_targets = {
        target for target, accounting in counts["targets"].items()
        if accounting["saved_observations"] != retained[target]
    } if counts else set()
    unattributed = False
    if counts is not None:
        incomplete_targets.update(retained.keys() - counts["targets"].keys())
        attributed = sum(max(0, accounting["saved_observations"] - retained[target])
                         for target, accounting in counts["targets"].items())
        unattributed = counts["saved_observations"] - sum(retained.values()) > attributed
    citations: dict[str, list[str]] = defaultdict(list)
    for check in report.checks:
        if check.id == "baseline":
            continue
        for rid in check.evidence_ids:
            record = references.get(rid)
            if record is not None and record.target == check.target:
                if len(record.check_ids) > 1:
                    citations[rid].append(check.id)
            elif check.id != "scale_down":  # This check also cites lifecycle events.
                incomplete_targets.add(check.target)
    shortfall = report.observations.get("saved_observation_shortfall")
    if isinstance(shortfall, dict):
        targets = shortfall.get("targets")
        if isinstance(targets, list):
            incomplete_targets.update(target for target in targets if isinstance(target, str))
        unattributed |= shortfall.get("unattributed") is True
    drops = report.observations.get("evidence_dropped_count")
    # A finalized report has its own accounting. Journal loss only limits coverage
    # when that accounting is absent or incomplete.
    incomplete_records = (not counts["complete"] if counts is not None else
                          saved_counts is not None or type(drops) is int and drops > 0)
    return _ReportContext(
        positions=answer_positions(report),
        judging=_judging_policy(report.manifest.get("request_pack")),
        revisions=revisions,
        references=references,
        citations=citations,
        incomplete_targets=incomplete_targets,
        incomplete_records=incomplete_records or unattributed,
        retention=report.manifest.get("config", {}).get("retention", "failures"),
    )


def _intent(record: RequestRecord, owner: str) -> bool | None:
    if (record.identity is not None or record.intentional
            or record.scenario in states.SETUP_PROBE_SCENARIOS or record.scenario in _EXCLUDED_SCENARIOS
            or (record.scenario == "initial" and not {"access", "serving"}.intersection(record.check_ids))
            or owner == "prefill"
            or record.scenario.startswith("load_calibration_")
            or (owner == "consistency" and record.workload.get("logprobs") is True
                and record.workload.get("phase") == "priming")
            or (owner == "multi_user" and (record.scenario.endswith("_warmup")
                                           or record.workload.get("phase") == "warmup"))):
        return False
    if record.score is not None or record.answer_checked is True:
        return True
    if record.answer_checked is False:
        return False
    if record.evaluation_error is not None:
        return True
    evidence = record.evaluation
    if evidence is not None:
        return evidence.scorer != "none" or evidence.must_not_contain is not None
    return None


def _question(record: RequestRecord, context: _ReportContext, owner: str, live_multi_user: bool) -> str | None:
    workload, evidence = record.workload, record.evaluation
    if (evidence is None or record.tool_conversation is not None
            or (owner == "tools" and workload.get("selection") == "conversation")):
        return None
    if live_multi_user or (owner == "sessions" and record.scenario.startswith("session_live_")):
        turn, history = workload.get("turn_id"), workload.get("history_messages")
        if (type(turn) is not int or turn < 0 or type(history) is not int
                or history != 2 * turn or len(evidence.messages) != history + 1
                or record.question_input is not None
                or (live_multi_user and turn > 0 and context.retention != "all")):
            return None
        if any(
            message.get("role") != ("assistant" if index % 2 else "user")
            or not isinstance(content := message.get("content"), str) or not content.strip()
            for index, message in enumerate(evidence.messages)
        ):
            return None
    return validated_question_version(record)


def _deterministic_failure(record: RequestRecord) -> bool:
    evidence = record.evaluation
    return (
        record.score is False and bool(record.forbidden_matches) and evidence is not None
        and evidence.must_not_contain is not None
        and all(term in evidence.must_not_contain for term in record.forbidden_matches)
    )


def _score(record: RequestRecord, votes_valid: bool, forbidden_failure: bool) -> bool | None:
    evidence = record.evaluation
    if (type(record.score) is not bool or record._untrusted_score is True
            or evidence is None or request_outcome(record) != "ok"
            or record.sent is False or record.evaluation_error is not None):
        return None
    if evidence.must_not_contain is not None:
        if record.forbidden_matches is None:
            return None
        if record.forbidden_matches:
            return False if forbidden_failure else None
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
        if judgement is None or not votes_valid:
            return None
        panel, _ = aggregate_votes(judgement.votes)
        if (judgement.status != panel.status or panel.status == "inconclusive"
                or record.score != (panel.status == "pass")):
            return None
    return record.score


class _Observation(NamedTuple):
    record: RequestRecord
    score: bool | None
    check: str
    display: dict
    observed_judges: dict[str, str]
    independent_failure: bool

    @property
    def outcome(self) -> str:
        return "unscored" if self.score is None else "correct" if self.score else "incorrect"


def _observation(record: RequestRecord, owner: str, display: dict, context: _ReportContext) -> _Observation:
    actual = context.citations.get(record.id)
    citations = ([check for check in record.check_ids if check in actual] or actual) if actual else record.check_ids
    check = owner if owner in citations and owner not in _GENERIC_CHECKS else next(
        (check for check in citations if check not in _GENERIC_CHECKS),
        citations[0] if citations else record.scenario,
    )
    policy, judgement = context.judging, record.judgement
    votes = judgement.votes if record.evaluation.scorer == "judge" and judgement else ()
    votes_valid = bool(policy and tuple(sorted((vote.judge, vote.url, vote.model) for vote in votes)) == policy.raw_panel)
    forbidden_failure = _deterministic_failure(record)
    score = _score(record, votes_valid, forbidden_failure)
    independent = score is False and forbidden_failure
    models = {vote.judge: vote.observed_model for vote in votes
              if votes_valid and not independent and vote.status == "completed" and vote.observed_model}
    return _Observation(record, score, check, display, models, independent)


def _category(old: _Observation, new: _Observation) -> str:
    before, after = old.outcome, new.outcome
    if "unscored" in (before, after):
        return "unscored"
    if before == after:
        return f"unchanged_{before}"
    return f"{before}_to_{after}"


def _grading(record: RequestRecord, context: _ReportContext) -> tuple | None:
    evidence = record.evaluation
    if evidence is None or evidence.scorer not in context.revisions:
        return None
    policy = context.judging if evidence.scorer == "judge" else None
    if evidence.scorer == "judge" and policy is None:
        return None
    forbidden_revision = None
    if evidence.must_not_contain is not None:
        forbidden_revision = context.revisions.get("none")
        if forbidden_revision is None:
            return None
    return evidence.scorer, context.revisions[evidence.scorer], forbidden_revision, policy


class _Task(NamedTuple):
    scope: str
    fixture: str | None
    role: tuple
    question: str | None
    constraints: str | None
    grading: tuple | None


def _task(record: RequestRecord, context: _ReportContext, owner: str, position: AnswerPosition) -> _Task:
    constraints = record.response_constraints_sha256
    if constraints is not None and not _SHA256.fullmatch(constraints):
        constraints = None
    return _Task(
        logical_scope(record), record.fixture_id or None, position.role,
        _question(record, context, owner, position.live_multi_user) if record.answer_checked is not False else None,
        constraints, _grading(record, context),
    )


def _judge_conflict(old: _Observation, new: _Observation, drift: set[str]) -> bool:
    for judge in drift:
        models = {item.observed_judges.get(judge) for item in (old, new) if not item.independent_failure}
        if None in models or len(models) > 1:
            return True
    return False


def _judge_drift(*trials: dict) -> set[str]:
    models: dict[str, set[str]] = defaultdict(set)
    for side in trials:
        for observations in side.values():
            for item in observations:
                for judge, model in item.observed_judges.items():
                    models[judge].add(model)
    return {judge for judge, observed in models.items() if len(observed) > 1}


def _task_difference(old: _Task, new: _Task) -> str:
    if old.question != new.question:
        return "question_changed"
    if old.constraints != new.constraints:
        return "task_compatibility_unknown"
    return "grading_changed"


def _unique_tasks(tasks: dict) -> dict[tuple, _Task | None]:
    unique = {}
    for task in tasks:
        scope = task[:3]
        unique[scope] = None if scope in unique else task
    return unique


class _Candidates:
    def __init__(self, *, incomplete: bool):
        self.tasks: dict[_Task, dict[tuple | None, list[_Observation]]] = defaultdict(lambda: defaultdict(list))
        self.damaged: dict[tuple, dict[tuple, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.unmatched: Counter[str] = Counter()
        self.count = 0
        self.covered = not incomplete
        self.incomplete = incomplete

    def blockers(self, task: _Task, trial: tuple | None) -> set[str]:
        if self.incomplete and trial is None:
            return {"unidentified"}
        damaged = self.damaged.get((task.scope, trial, task.role))
        if not damaged:
            return set()
        return {
            reason for partial in product(*((value, None) for value in (task.fixture, *task[3:])))
            for reason in damaged.get(partial, ())
        }


def _candidates(records, target: str, context: _ReportContext) -> _Candidates:
    population = _Candidates(incomplete=context.incomplete_records or target in context.incomplete_targets)
    for record in records:
        if record.target != target:
            continue
        owner = condition_for(record.scenario)["check"]
        if (intent := _intent(record, owner)) is False:
            continue
        population.count += intent is True
        reference = context.references.get(record.id)
        member = reference is not None and reference.target == record.target
        if intent is None or not member:
            population.covered = False
        missing_identity = intent is True and (
            not context.revisions
            or not {"question_version", "response_constraints_sha256"} & record.model_fields_set
        )
        position = context.positions.get(id(record))
        if position is None:
            # A damaged required position cannot contaminate verified neighboring work.
            if intent is True:
                population.unmatched["missing_identity" if missing_identity else "unidentified"] += 1
            continue
        trial = position.trial
        task = _task(record, context, owner, position)
        identified = intent is True and member and None not in (task.fixture, task.question, task.constraints)
        if not missing_identity and identified and task.grading is not None:
            item = _observation(record, owner, position.display, context)
            population.tasks[task][trial].append(item)
            continue
        reason = "only_in_one_run" if missing_identity else "grading_changed" if identified else "unidentified"
        population.damaged[(task.scope, trial, task.role)][(task.fixture, *task[3:])].add(reason)
        if intent is True:
            population.unmatched["missing_identity" if missing_identity else reason] += 1
    return population


def answer_change_scores(report: RunReport, context: _ReportContext, ids: set[str]) -> dict[str, _Observation]:
    """Validate linked current observations and the siblings that can affect their eligibility."""
    scopes: dict[tuple[str, str], set[str]] = defaultdict(set)
    for rid in ids:
        record = context.references.get(rid)
        if record is not None and record.fixture_id:
            scopes[(record.target, logical_scope(record))].add(record.fixture_id)
    if not scopes:
        return {}
    records: dict[str, list[RequestRecord]] = defaultdict(list)
    for record in report.requests:
        fixtures = scopes.get((record.target, logical_scope(record)))
        if fixtures and (not record.fixture_id or record.fixture_id in fixtures):
            records[record.target].append(record)
    scores = {}
    for target, siblings in records.items():
        candidates = _candidates(siblings, target, context)
        for task, trials in candidates.tasks.items():
            drift = _judge_drift(trials)
            for trial, observations in trials.items():
                if candidates.blockers(task, trial) or (trial is not None and len(observations) != 1):
                    continue
                scores.update(
                    (item.record.id, item)
                    for item in observations if item.record.id in ids and item.score is not None
                    and (not drift or item.independent_failure
                         or (trial is not None and drift <= item.observed_judges.keys()))
                )
    return scores


def _pairs(old: list[_Observation], new: list[_Observation], unordered: bool, drift: set[str]):
    if not unordered:
        return zip(old, new) if len(old) == len(new) == 1 else None
    for uniform, other in ((old, new), (new, old)):
        if len(uniform) >= len(other) and len({
            item.independent_failure if drift else item.score for item in uniform
        }) == 1:
            return zip(*(sorted(items, key=lambda item: item.record.id) for items in (old, new)))
    return None


def answer_changes(current: list[RequestRecord], baseline: list[RequestRecord], target: str, *,
                   current_context: _ReportContext, baseline_context: _ReportContext,
                   link_display: dict[str, _Observation] | None = None) -> dict[str, Any] | None:
    """Count a target's comparable grades and account for the candidate population before matching."""
    before = _candidates(baseline, target, baseline_context)
    after = _candidates(current, target, current_context)
    populations = dict(zip(_SIDES, (before, after)))
    if all(population.count == 0 and population.covered for population in populations.values()):
        return None
    counts = dict.fromkeys(CATEGORIES, 0)
    changes: dict[str, list[tuple[tuple, dict[str, Any]]]] = {category: [] for category in CHANGED}
    old_tasks, new_tasks = before.tasks, after.tasks
    old_unique, new_unique = _unique_tasks(old_tasks), _unique_tasks(new_tasks)
    for task in old_tasks.keys() | new_tasks.keys():
        old_trials, new_trials = old_tasks.get(task, {}), new_tasks.get(task, {})
        counterpart_trials, difference = {}, "only_in_one_run"
        if not old_trials or not new_trials:
            old_task, new_task = old_unique.get(task[:3]), new_unique.get(task[:3])
            if old_task is not None and new_task is not None:
                counterpart_trials = new_tasks[new_task] if old_trials else old_tasks[old_task]
                difference = _task_difference(old_task, new_task)
        drift = _judge_drift(old_trials, new_trials)
        repeat_count = max(sum(map(len, old_trials.values())), sum(map(len, new_trials.values())))
        for trial in old_trials.keys() | new_trials.keys():
            old, new = old_trials.get(trial, []), new_trials.get(trial, [])
            blocked = before.blockers(task, trial) | after.blockers(task, trial)
            reason = next((item for item in _BLOCK_REASONS if item in blocked), None)
            if reason is None and (not old or not new):
                reason = difference if trial in counterpart_trials else "only_in_one_run"
            unordered_drift = trial is None and bool(drift)
            pairs = None if reason else _pairs(old, new, trial is None, drift)
            if pairs is None:
                reason = reason or ("grading_changed" if unordered_drift else "repeated_unpaired")
                before.unmatched[reason] += len(old)
                after.unmatched[reason] += len(new)
                continue

            before.unmatched["extra_repeats"] += max(0, len(old) - len(new))
            after.unmatched["extra_repeats"] += max(0, len(new) - len(old))
            for previous, latest in pairs:
                if _judge_conflict(previous, latest, drift) or (
                    unordered_drift and not (previous.independent_failure and latest.independent_failure)
                ):
                    before.unmatched["grading_changed"] += 1
                    after.unmatched["grading_changed"] += 1
                    continue
                category = _category(previous, latest)
                counts[category] += 1
                if category not in changes:
                    continue
                record = latest.record
                if link_display is not None:
                    link_display[record.id] = latest
                order = (latest.check, record.scenario, record.fixture_id, *(
                    latest.display.get(key) or 0 for key in ("user", "conversation", "turn", "attempt")
                ), record.id)
                changes[category].append((order, {
                    "check": latest.check, "scenario": record.scenario,
                    "fixture_id": record.fixture_id, "repeats": repeat_count,
                    "baseline_id": previous.record.id, "current_id": record.id,
                    **({"representative": True} if trial is None and repeat_count > 1 else {}),
                }))
    matched = sum(counts.values())
    return {
        "counts": counts,
        "scorable": {side: population.count for side, population in populations.items()},
        "coverage": {side: "known" if population.covered else "unavailable" for side, population in populations.items()},
        "unmatched": {
            **{side: population.count - matched for side, population in populations.items()},
            "reasons": {reason: {side: population.unmatched[reason] for side, population in populations.items()}
                        for reason in REASONS},
        },
        "changes": {category: [row for _, row in sorted(items, key=lambda pair: pair[0])]
                    for category, items in changes.items()},
        "method": METHOD,
    }


def total_answer_changes(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Sum per-target counts for the comparison summary."""
    entries = [entry for entry in entries if entry]
    if not entries:
        return None
    return {
        "counts": {category: sum(entry["counts"].get(category, 0) for entry in entries) for category in CATEGORIES},
        "unmatched": {side: sum(entry["unmatched"].get(side, 0) for entry in entries) for side in _SIDES},
        "scorable": {side: sum(entry.get("scorable", {}).get(side, 0) for entry in entries) for side in _SIDES},
        "coverage": {side: "unavailable" if any(entry.get("coverage", {}).get(side) != "known" for entry in entries)
                     else "known" for side in _SIDES},
    }
