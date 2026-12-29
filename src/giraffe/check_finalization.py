"""Apply live verdict blockers and bind saved evidence to the published result."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import reason_codes as rc, states
from .check_verdicts import server_stop_only
from .first_answer import (REASSESSMENT_KEY, REASSESSMENT_VERSION, first_answer_assessment_reason,
                           first_answer_inputs, first_answer_records, passing_blocker)
from .models import CheckResult, Reason, RequestRecord, RunConfig, planned_results
from .request_outcome import preparation_failure_reason

if TYPE_CHECKING:
    from .runner import _Run


def blocked_before_checks(config: RunConfig, summary: str) -> list[CheckResult]:
    """A suite prerequisite applies to every selected check, including optional checks."""
    checks = [CheckResult(id=check, title=title, target=target.name, required=True,
                          status="blocked", summary=summary, reasons=[rc.reason("run_blocked_before_check")])
              for target in config.targets
              for check, title in planned_results(config.checks, target.deployment.expected_placement).items()]
    for check in checks:
        rc.check_reasons(check, labelled=True)
    return checks


def apply_cancellation_unfinished(status: str, summary: str, metrics: dict,
                                  reasons: list[Reason]) -> tuple[str, str, list[Reason]]:
    """Keep measured failures while routing missing observations to the run's stop guidance."""
    sections = metrics["cancellation_results"]
    cause = metrics["mechanism_cause"]
    missing_first_followup = (cause == "not_exercised" and sections["client_cancelled"]["status"] == "pass"
                              and sections["followup"]["reason"] == "not_run")
    if status == "pass" or server_stop_only({"status": status, "cause": cause}):
        metrics["reason_code"] = "unfinished"
        return ("inconclusive", "This check was unfinished when a run budget or stop condition was reached.",
                rc.lead(rc.reason("unfinished"), reasons))
    if status == "inconclusive" and (cause == "followup_not_run" or missing_first_followup):
        metrics["reason_code"] = "unfinished"
        reasons = rc.lead(rc.reason("unfinished"), reasons)
    return status, summary, reasons


def apply_preparation_blockers(checks: list[CheckResult], target_records: list[RequestRecord]) -> None:
    # Apply this after verdict wording and across delegated/early check branches.
    # Check membership also covers local failures filtered out of timing evidence.
    for check in checks:
        preparation_only = (check.id == "cancellation" and check.status == "inconclusive"
                            and check.metrics.get("mechanism_cause") == "not_dispatched")
        if check.status != "pass" and not preparation_only:
            continue
        reassessment = check.metrics.get(REASSESSMENT_KEY)
        if reassessment is not None:
            preparation_reason = reassessment["completion"]["preparation_failure"]
        else:
            evidence = set(check.evidence_ids)
            preparation_reason = preparation_failure_reason(record for record in target_records
                if record.id in evidence or check.id in record.check_ids)
        if preparation_reason:
            if reassessment is not None:
                reassessment["reason"] = preparation_reason
            check.status = "inconclusive"
            check.summary = check.finding_summary = preparation_reason
            check.advice = None
            check.metrics["reason_code"] = "not_dispatched"
            check.reasons = rc.lead(rc.reason("not_dispatched"), check.reasons)
            if preparation_only:
                check.remediation = {"action": "review_check", "check": check.id, "code": "not_dispatched"}


def apply_client_errors(run: _Run, checks: list[CheckResult]) -> None:
    for check in checks:
        error = run.observations[check.target].get("client_error")
        if error and check.id in run.config.checks and check.status not in {"fail", "blocked"}:
            check.status, check.summary, check.advice, check.reasons = (
                "blocked", error, None, rc.lead(run.client_error_reasons.get(check.target), check.reasons))


def apply_interruptions(run: _Run, checks: list[CheckResult], target_abort_reasons: dict[str, str]) -> None:
    for check in checks:
        memory_interruption = (run.reason + ". This check was interrupted."
                               if (check.target, check.id) in run.memory_interrupted_checks else None)
        abort = target_abort_reasons.get(check.target)
        target_abort = abort + ". This check was interrupted." if abort else None
        reassessment = check.metrics.get(REASSESSMENT_KEY)
        if reassessment is not None:
            facts = reassessment["completion"]
            facts.update(memory_interruption=memory_interruption, target_abort=target_abort)
            if facts["unfinished"]:
                facts["unfinished_cause"] = abort or facts["unfinished_cause"] or run.reason
            if blocker := passing_blocker(check.status, memory_interruption, target_abort):
                reassessment["reason"] = blocker
        if passing_blocker(check.status, memory_interruption):
            check.status = "inconclusive"
            check.summary = memory_interruption
            # The latched stop leads, as in the sentence; the exceeded memory limit follows when it is another cause.
            context = (check.reasons if run.stop_cause.kind == states.STOP_KIND_MEMORY
                       else rc.lead(run.memory_limit_reason, check.reasons))
            check.reasons = rc.lead(run.stop_cause_reason(check.target), context)
        if passing_blocker(check.status, target_abort):
            check.status = "inconclusive"
            check.summary = target_abort
            check.reasons = rc.lead(run.endpoint_abort_reasons.get(check.target), check.reasons)


def bind_first_answer_inputs(config: RunConfig, checks: list[CheckResult], records: list[RequestRecord],
                             timing_health: dict, *, run_id: str) -> None:
    for check in checks:
        if (reassessment := check.metrics.get(REASSESSMENT_KEY)) is not None:
            facts = reassessment["completion"]
            reassessment["reason"] = first_answer_assessment_reason(
                check.status, reassessment["reason"], check.metrics.get("reason_code"), facts)
            selected = first_answer_records([r for r in records if r.target == check.target])
            limits = config.effective_check("first_output")["limits"]
            reassessment.update(version=REASSESSMENT_VERSION, inputs_sha256=first_answer_inputs(
                selected, facts, limits["first_output_ms"], limits["min_samples"], timing_health,
                check.metrics["timing_quality"]["threshold_ms"], check.finding_summary or check.summary,
                run_id=run_id, target=check.target))
