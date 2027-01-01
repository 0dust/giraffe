"""Saved runs and shorthand shared by the answer-change tests."""

from contextlib import ExitStack

from giraffe.answer_changes import GAINED, LOST
from giraffe.cli_parser import load_report
from giraffe.fixtures import score_response
from giraffe.models import RequestRecord, RequestSpec
from giraffe.question_identity import GRADING_VERSIONS, question_version
from giraffe.reporting import compare_baseline, write_report
from giraffe.runner import run_suite
from giraffe.scoring_facts import response_constraint_digest
from tests.sim_endpoint import SimEndpoint
from tests.test_reporting import make_report
from tests.test_workloads import config
from tests.virtual_clock import run_virtual

LABEL = "The box label is K7P4."


def question_spec(question="Private question", expected="Private expected", **options):
    return RequestSpec(**{
        "fixture_id": "arithmetic-v1", "scenario": "sustained", "check_ids": ["correctness"], "scorer": "exact",
        "messages": [{"role": "user", "content": question}], "expected": expected, **options,
    })


def recorded(run_id, index, spec, output, *, target="local"):
    """Score a reply the way a run does."""
    record = RequestRecord(
        id=f"{run_id}-{index}", target=target, fixture_id=spec.fixture_id, scenario=spec.scenario,
        condition_id=spec.condition_id, check_ids=spec.check_ids, started_at="2026-10-04T10:00:00Z",
        status="completed", http_status=200, valid=True, finish_reason="stop", stream_terminated=True,
        output=output, output_chars=len(output), elapsed_ms=100, first_output_ms=50,
        answer_checked=spec.answer_checked, response_constraints_sha256=response_constraint_digest({}),
        workload=spec.workload, load_point=spec.load_point,
    )
    record._generated_question = spec._generated_question
    record = score_response(spec, record)
    record.question_version = question_version(record)
    return record


def answer(run_id, index, correct, **options):
    spec = question_spec(**options)
    return recorded(run_id, index, spec, spec.expected if correct else "Private received")


def versioned_report(run_id, records=()):
    report = make_report(run_id, count=0)
    report.manifest["grading_versions"] = dict(GRADING_VERSIONS)
    report.manifest["config"].update(checks=["correctness"], retention="none")
    report.requests = list(records)
    return report


def graded(run_id, *attempts):
    """A report with one question per argument, given as its attempts: "11" is two correct answers."""
    return versioned_report(run_id, [
        answer(run_id, f"{number}-{attempt}", grade == "1", fixture_id=f"question-{number}",
               question=f"Private question {number}").model_copy(update={"answer_occurrence": attempt})
        for number, grades in enumerate(attempts) for attempt, grade in enumerate(grades)
    ])


def five_of_six(run_id, miss):
    return graded(run_id, *("0" if index == miss else "1" for index in range(6)))


def reloaded(report, directory):
    return load_report(write_report(report, directory))


async def saved_run(directory, settings, endpoint=SimEndpoint, **endpoint_options):
    with endpoint(**{"first_token_delay": .012, "chunk_delay": .008, **endpoint_options}) as server:
        report = await run_suite(config(server, **{"retention": "none", "max_memory_mb": 0, **settings}))
    return reloaded(report, directory)


def saved_pair(tmp_path, monkeypatch, *, fault_contains, baseline, current=None):
    """Run the baseline healthy, then the current run with wrong answers to one prompt."""
    async def run():
        return [await saved_run(tmp_path / side, settings, mode=mode, fault_contains=fault_contains)
                for side, mode, settings in (("baseline", "healthy", baseline),
                                             ("current", "wrong", baseline if current is None else current))]

    return run_virtual(monkeypatch, run())


def saved_target_pair(tmp_path, monkeypatch, *, fault_contains, settings, models):
    """As ``saved_pair``, with one endpoint for each named target."""
    async def run():
        reports = []
        for side, mode in (("baseline", "healthy"), ("current", "wrong")):
            with ExitStack() as stack:
                servers = [stack.enter_context(SimEndpoint(mode=mode, fault_contains=fault_contains,
                                                           first_token_delay=.012, chunk_delay=.008)) for _ in models]
                targets = [{"name": name, "url": server.url, "model": model}
                           for (name, model), server in zip(models.items(), servers, strict=True)]
                report = await run_suite(config(servers[0], retention="none", max_memory_mb=0, targets=targets, **settings))
            reports.append(reloaded(report, tmp_path / side))
        return reports

    return run_virtual(monkeypatch, run())


def changes_between(current, baseline):
    target, = compare_baseline(current, baseline).baseline["targets"]
    changes = target["answer_changes"]
    for side in ("baseline", "current"):
        assert changes["scorable"][side] == changes["attempts"]["paired"] + changes["unmatched"][side]
        assert changes["unmatched"][side] == sum(row[side] for row in changes["unmatched"]["reasons"].values())
    return changes


def questions(changes):
    """Questions lost, gained, mixed, unchanged and unscored. Leaves out those not fully compared."""
    return tuple(changes["counts"].values())[:5]


def attempts(changes):
    """Attempts lost, gained, unchanged and unscored."""
    totals = changes["attempts"]
    unchanged = totals["paired"] - totals["unscored"] - totals[LOST] - totals[GAINED]
    return totals[LOST], totals[GAINED], unchanged, totals["unscored"]


def unmatched(changes):
    return changes["unmatched"]["baseline"], changes["unmatched"]["current"]


def reasons(changes):
    """Unmatched attempts by reason, as (baseline, current)."""
    return {reason: tuple(sides.values()) for reason, sides in changes["unmatched"]["reasons"].items()
            if any(sides.values())}


def changed_attempts(changes, change=LOST):
    return [{**attempt, "fixture_id": question["fixture_id"]} for rows in changes["changes"].values()
            for question in rows for attempt in question["attempts"] if attempt["change"] == change]


def linked(changes, change=LOST):
    rows = [(attempt["baseline_id"], attempt["current_id"]) for attempt in changed_attempts(changes, change)]
    assert len(rows) == len(set(rows))
    return set(rows)
