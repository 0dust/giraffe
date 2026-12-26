"""Show which questions changed grade between two saved runs."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import comb
from typing import Any, NamedTuple

from . import states
from .answer_conditions import AnswerPosition, answer_position, logical_scope, scale_down_phases
from .client import completion_url
from .conditions import condition_for
from .deployment import sanitize
from .models import RequestRecord, RunReport
from .request_outcome import request_outcome
from .transport import inference_header_bindings

LOST, GAINED, MIXED = CHANGED = ("correct_to_incorrect", "incorrect_to_correct", "mixed")
DIRECTIONS = (*CHANGED, "unchanged", "unscored", "not_fully_compared")
SIDES = ("baseline", "current")
REASONS = {
    "only_in_one_run": "No matching attempt in the other run",
    "question_changed": "Question or answer key changed",
    "repeated_unpaired": "Repeats could not be aligned",
    "extra_repeats": "Extra observations of a matched question",
    "unidentified": "Task or role evidence incomplete",
    "task_compatibility_unknown": "Task constraints differ",
    "grading_changed": "Grading rules differ. Rerun with the same grading rules.",
    "missing_identity": "Saved question or grading identity missing",
}
METHOD = (
    "Attempts are paired when the saved question, workload role, task constraints and grading rules match. "
    "A question counts once, however many times it was asked. Serving and sampling can differ between runs, "
    "so an exact sign test compares how many questions were lost and gained. "
    "Repeat questions or use temperature 0 to separate a real change from random variation. "
    "Links for interchangeable repeats are representative."
)
_EXCLUDED_SCENARIOS = {*states.SETUP_PROBE_SCENARIOS, "client_cancel", "client_deadline", "sglang_cancel",
                       "backend_cancel", "recovery_prime"}
_GENERIC_CHECKS = {"access", "serving", "first_output", "generation"}


@dataclass
class SavedAnswers:
    """What a report records about all of its answers."""
    revisions: dict[str, int]
    judging: tuple | None
    phases: dict[str, str]
    citations: dict[str, set[str]]
    complete: bool


def saved_answers(report: RunReport) -> SavedAnswers:
    shared = {record.id for record in report.requests if len(record.check_ids) > 1}
    citations: dict[str, set[str]] = defaultdict(set)
    for check in report.checks:
        for request_id in shared.intersection(check.evidence_ids):
            citations[request_id].add(check.id)
    counts = report.observations.get("request_counts")
    return SavedAnswers(
        revisions=report.manifest.get("grading_versions") or {},
        judging=_judging_rules((report.manifest.get("request_pack") or {}).get("judging")),
        phases=scale_down_phases(report.checks),
        citations=citations,
        # Final accounting supersedes journal losses.
        complete=counts.get("complete") is True if counts else not report.observations.get("evidence_dropped_count"),
    )


def _judging_rules(policy: dict[str, Any] | None) -> tuple | None:
    if not policy:
        return None
    judges = []
    for judge in policy["settings"]["judges"]:
        key, headers = inference_header_bindings(judge["api_key_env"], judge["headers_env"])
        judges.append((judge["name"], completion_url(judge["url"]), judge["model"], key or "",
                       tuple(sorted((name.lower(), value) for name, value in headers.items()))))
    return (policy["prompt_version"], policy["voting_rule"], policy["settings"]["max_output_tokens"],
            tuple(sorted(judges)))


class _Task(NamedTuple):
    source: str
    scope: str
    fixture: str
    role: tuple
    question: str
    constraints: str
    grading: tuple

    @property
    def place(self) -> tuple:
        return self[:4]

    @property
    def asked(self) -> tuple:
        return self.fixture, self.source, self.question


class _Attempt(NamedTuple):
    record: RequestRecord
    position: AnswerPosition

    @property
    def score(self) -> bool | None:
        usable = request_outcome(self.record) == "ok" and self.record.evaluation_error is None
        return self.record.score if usable else None


@dataclass
class _Side:
    tasks: dict[_Task, dict[tuple | None, list[_Attempt]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(list)))
    unmatched: Counter = field(default_factory=Counter)
    left_over: set[tuple] = field(default_factory=set)
    scorable: int = 0
    covered: bool = True

    def leave(self, reason: str, question: tuple, attempts: int = 1) -> None:
        self.unmatched[reason] += attempts
        if attempts and question[-1] is not None:
            self.left_over.add(question)


def _scored(record: RequestRecord) -> bool | None:
    """Whether measured work asked for a grade. None means an older report did not record it."""
    owner, work = condition_for(record.scenario)["check"], record.workload
    if (record.identity is not None or record.intentional or owner == "prefill"
            or record.scenario in _EXCLUDED_SCENARIOS or record.scenario.startswith("load_calibration_")
            or (record.scenario == "initial" and not {"access", "serving"}.intersection(record.check_ids))
            or (owner == "consistency" and work.get("logprobs") is True and work.get("phase") == "priming")
            or (owner == "multi_user" and (record.scenario.endswith("_warmup") or work.get("phase") == "warmup"))):
        return False
    if record.score is not None or record.evaluation_error is not None:
        return True
    if record.answer_checked is not None:
        return record.answer_checked
    evidence = record.evaluation
    return None if evidence is None else evidence.scorer != "none" or evidence.must_not_contain is not None


def _collect(records: list[RequestRecord], run: SavedAnswers) -> _Side:
    side = _Side(covered=run.complete)
    for record in records:
        if not (scored := _scored(record)):
            side.covered &= scored is not None
            continue
        side.scorable += 1
        question, constraints = record.question_version, record.response_constraints_sha256
        if not run.revisions or (question is None and constraints is None):
            side.unmatched["missing_identity"] += 1
            continue
        source, position = record.workload.get("request_source", "builtin"), None
        tool_turns = "tools" in record.check_ids and record.workload.get("selection") == "conversation"
        if None not in (question, constraints) and not tool_turns:
            position = answer_position(record, run.phases)
        if position is None:
            side.leave("unidentified", (record.fixture_id, source, question))
            continue
        evidence = record.evaluation
        grading = (evidence.scorer, run.revisions.get(evidence.scorer, 1),
                   None if evidence.must_not_contain is None else run.revisions.get("none", 1),
                   run.judging if evidence.scorer == "judge" else None)
        task = _Task(source, logical_scope(record), record.fixture_id, position.role, question, constraints, grading)
        side.tasks[task][position.trial].append(_Attempt(record, position))
    return side


def _unique_tasks(tasks: dict[_Task, Any]) -> dict[tuple, _Task | None]:
    unique: dict[tuple, _Task | None] = {}
    for task in tasks:
        unique[task.place] = None if task.place in unique else task
    return unique


def _task_difference(old: _Task, new: _Task) -> str:
    if old.question != new.question:
        return "question_changed"
    return "task_compatibility_unknown" if old.constraints != new.constraints else "grading_changed"


def _pairs(old: list[_Attempt], new: list[_Attempt], ordered: bool) -> list[tuple[_Attempt, _Attempt]] | None:
    if ordered:
        return [(old[0], new[0])] if len(old) == len(new) == 1 else None
    # Any alignment gives the same totals when one side has a single grade. With unequal counts, keeping
    # only the pairs where the larger side is uniform would favor the run that sent fewer requests.
    uniform = [len({attempt.score for attempt in side}) == 1 for side in (old, new)]
    if all(uniform) or any(uniform) and len(old) == len(new):
        return list(zip(*(sorted(side, key=lambda attempt: attempt.record.id) for side in (old, new))))
    return None


def _judge_models(attempt: _Attempt) -> dict[str, str]:
    judgement = attempt.record.judgement
    return {vote.judge: vote.observed_model for vote in (judgement.votes if judgement else ()) if vote.observed_model}


def _judges_differ(old: _Attempt, new: _Attempt) -> bool:
    before, after = _judge_models(old), _judge_models(new)
    return any(before[judge] != after[judge] for judge in before.keys() & after.keys())


def _change(old: _Attempt, new: _Attempt) -> str:
    if old.score is None or new.score is None:
        return "unscored"
    return "unchanged" if old.score == new.score else LOST if old.score else GAINED


def _check(record: RequestRecord, run: SavedAnswers) -> str:
    checks = [check for check in record.check_ids if check in run.citations.get(record.id, ())] or record.check_ids
    specific = [check for check in checks if check not in _GENERIC_CHECKS]
    owner = condition_for(record.scenario)["check"]
    return owner if owner in specific else (specific or checks or [record.scenario])[0]


def _direction(changes: Counter) -> str:
    if changes[LOST] and changes[GAINED]:
        return MIXED
    return next((change for change in (LOST, GAINED, "unchanged") if changes[change]), "unscored")


def _question(fixture_id: str, pairs: list, run: SavedAnswers) -> dict[str, Any]:
    graded = [(old, new) for old, new, change, _ in pairs if change != "unscored"]
    attempts = []
    for old, new, change, representative in pairs:
        if change in CHANGED:
            record, check = new.record, _check(new.record, run)
            attempts.append(((check, record.scenario, new.position.order, record.id), {
                "change": change, "baseline_id": old.record.id, "current_id": record.id,
                "check": check, "scenario": record.scenario, "label": new.position.label,
                **({"representative": True} if representative else {}),
            }))
    return {
        "fixture_id": fixture_id,
        "baseline": {"correct": sum(old.score for old, _ in graded), "total": len(graded)},
        "current": {"correct": sum(new.score for _, new in graded), "total": len(graded)},
        "attempts": [attempt for _, attempt in sorted(attempts, key=lambda item: item[0])],
    }


def split_p_value(lost: int, gained: int) -> float | None:
    """Exact two-sided sign test on questions lost and gained."""
    changed = lost + gained
    if not changed:
        return None
    return min(1.0, 2 * sum(comb(changed, count) for count in range(max(lost, gained), changed + 1)) / 2 ** changed)


def answer_changes(current: list[RequestRecord], baseline: list[RequestRecord], *,
                   current_run: SavedAnswers, baseline_run: SavedAnswers) -> dict[str, Any] | None:
    """Pair one target's attempts, then count each question once."""
    before, after = _collect(baseline, baseline_run), _collect(current, current_run)
    if not (before.scorable or after.scorable) and before.covered and after.covered:
        return None
    old_unique, new_unique = _unique_tasks(before.tasks), _unique_tasks(after.tasks)
    questions: dict[tuple, list] = defaultdict(list)
    attempts = Counter()
    # A run that lost requests cannot show how many interchangeable repeats it made.
    complete = baseline_run.complete and current_run.complete
    for task in before.tasks.keys() | after.tasks.keys():
        old_trials, new_trials = before.tasks.get(task, {}), after.tasks.get(task, {})
        counterpart: dict[tuple | None, list[_Attempt]] = {}
        difference = "only_in_one_run"
        if not old_trials or not new_trials:
            old_task, new_task = old_unique.get(task.place), new_unique.get(task.place)
            if old_task and new_task:
                counterpart = after.tasks[new_task] if old_trials else before.tasks[old_task]
                difference = _task_difference(old_task, new_task)
        for trial in old_trials.keys() | new_trials.keys():
            old, new = old_trials.get(trial, []), new_trials.get(trial, [])
            pairs = _pairs(old, new, trial is not None) if old and new and (complete or trial is not None) else None
            if pairs is None:
                reason = ("repeated_unpaired" if old and new else
                          difference if trial in counterpart else "only_in_one_run")
                before.leave(reason, task.asked, len(old))
                after.leave(reason, task.asked, len(new))
                continue
            before.leave("extra_repeats", task.asked, len(old) - len(pairs))
            after.leave("extra_repeats", task.asked, len(new) - len(pairs))
            for previous, latest in pairs:
                if _judges_differ(previous, latest):
                    before.leave("grading_changed", task.asked)
                    after.leave("grading_changed", task.asked)
                    continue
                change = _change(previous, latest)
                attempts.update(("paired", change))
                questions[task.asked].append((previous, latest, change, max(len(old), len(new)) > 1))

    partial = before.left_over & after.left_over
    counts = Counter()
    changes: dict[str, list[dict[str, Any]]] = {direction: [] for direction in CHANGED}
    for question in sorted(questions.keys() | partial):
        pairs = questions[question]
        direction = _direction(Counter(change for _, _, change, _ in pairs))
        if question in partial and direction not in CHANGED:
            direction = "not_fully_compared"
        counts[direction] += 1
        if direction in changes:
            changes[direction].append(_question(question[0], pairs, current_run))
    sides = dict(zip(SIDES, (before, after)))
    return sanitize({
        "counts": {direction: counts[direction] for direction in DIRECTIONS},
        "attempts": {key: attempts[key] for key in ("paired", "unscored", LOST, GAINED)},
        "scorable": {name: side.scorable for name, side in sides.items()},
        "coverage": {name: "known" if side.covered else "unavailable" for name, side in sides.items()},
        "unmatched": {
            **{name: side.scorable - attempts["paired"] for name, side in sides.items()},
            "reasons": {reason: {name: side.unmatched[reason] for name, side in sides.items()} for reason in REASONS},
        },
        "split_p_value": split_p_value(counts[LOST], counts[GAINED]),
        "changes": changes,
    }, bounded=False)


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _rerun(sides: list[str], evidence: str) -> str:
    targets = " and ".join(f"the {side} target" for side in sides)
    return f"Rerun {targets} with this Giraffe version to record {evidence}." if sides else ""


def chance_text(changes: dict[str, Any]) -> str:
    """Say whether random variation could explain how the changed questions split."""
    lost, gained = changes["counts"][LOST], changes["counts"][GAINED]
    p_value, reasons = changes.get("split_p_value"), changes["unmatched"]["reasons"]
    # Which interchangeable repeats are left out depends on their grades. Scheduled ones are left out by position.
    if p_value is None or any((*reasons["extra_repeats"].values(), *reasons["repeated_unpaired"].values())):
        return ""
    if p_value < 0.05:
        split = (f"lost than random variation would usually explain ({lost:,} lost, {gained:,} gained)" if lost > gained
                 else f"gained than random variation would usually explain ({gained:,} gained, {lost:,} lost)")
        return f"More questions were {split}."
    if any(question["current"]["total"] >= 3 for rows in changes["changes"].values() for question in rows):
        return ""  # A test on questions cannot see repeats. Their fractions can.
    if lost + gained < 6:
        return "Too few changed questions to rule out random variation."
    return f"Random variation could explain this split ({lost:,} lost, {gained:,} gained)."


def describe_answer_changes(changes: dict[str, Any]) -> dict[str, Any]:
    """Add the wording shared by the terminal, CI, browser and portable report."""
    counts, attempts, unmatched, coverage = (changes[key] for key in ("counts", "attempts", "unmatched", "coverage"))
    comparable = attempts["paired"] > attempts["unscored"]
    headline = "Answer changes · No comparable grades"
    if comparable:
        headline = (f"Answer changes · {_count(counts[LOST], 'question')} correct → incorrect, "
                    f"{counts[GAINED]:,} incorrect → correct, {counts['unchanged']:,} unchanged"
                    + (f", {counts[MIXED]:,} mixed" if counts[MIXED] else "")
                    + (f", {counts['not_fully_compared']:,} not fully compared" if counts["not_fully_compared"] else ""))
    unknown = [side for side in SIDES if coverage[side] != "known"]
    reasons = unmatched["reasons"]
    return {
        **changes, "comparable": comparable, "headline": headline, "chance_text": chance_text(changes),
        "coverage_text": f"{_count(attempts['paired'], 'paired attempt')} · "
                         f"{sum(unmatched[side] for side in SIDES):,} {'recorded ' if unknown else ''}unmatched "
                         f"(baseline {unmatched['baseline']:,}, current {unmatched['current']:,}) · "
                         f"{attempts['unscored']:,} unscored",
        "candidate_text": " · ".join(
            f"{side.capitalize()} coverage unavailable" if side in unknown else
            f"{side.capitalize()} {_count(changes['scorable'][side], 'answer attempt')}"
            for side in SIDES) if unknown else "",
        "coverage_rerun": " ".join(filter(None, (
            _rerun([side for side in SIDES if reasons["missing_identity"][side]], "question and grading identity"),
            _rerun(unknown, "answer-attempt coverage")))),
        "unmatched_reasons": [f"{REASONS[reason]} · baseline {sides['baseline']:,}, current {sides['current']:,}"
                              for reason, sides in reasons.items() if any(sides.values())],
        "method": METHOD,
    }


def answer_change_targets(baseline: dict[str, Any]) -> list[dict[str, Any]]:
    """Every compared target, then targets that only the baseline measured."""
    return [
        {"target": sanitize(entry["target"], bounded=False), "baseline_only": key != "targets",
         "answer_changes": describe_answer_changes(entry["answer_changes"])}
        for key in ("targets", "baseline_only_answer_changes") for entry in baseline.get(key, ())
        if "answer_changes" in entry
    ]


def total_answer_changes(baseline: dict[str, Any]) -> dict[str, Any] | None:
    """Add up the targets for the comparison summary."""
    entries = [target["answer_changes"] for target in answer_change_targets(baseline)]
    if not entries:
        return None

    def add(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {key: add([row[key] for row in rows]) if isinstance(value, dict) else sum(row[key] for row in rows)
                for key, value in rows[0].items()}

    return describe_answer_changes({
        **{name: add([entry[name] for entry in entries]) for name in ("counts", "attempts", "scorable", "unmatched")},
        "coverage": {side: "known" if all(entry["coverage"][side] == "known" for entry in entries) else "unavailable"
                     for side in SIDES},
    })
