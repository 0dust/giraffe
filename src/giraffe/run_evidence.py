"""Bounded recorded scoring and run-stop evidence for availability explanations."""
from dataclasses import dataclass
from functools import cache


_STOP_MESSAGES = {
    "user_stop": "The run was stopped before this window finished.",
    "memory": "The run reached its memory limit before this window finished.",
    "endpoint_unresponsive": "The endpoint stopped responding, so the run stopped early.",
    "max_duration": "The run reached its maximum duration (--max-duration) before this window finished.",
    "request_budget": "The run used its request budget (--max-requests) before this window finished.",
    "error_threshold": "The run stopped after reaching its error threshold (--stop-after-errors).",
}


@cache
def _recorded_stop_codes():
    """Recorded stop kinds (states.STOP_KIND_*) -> explanation codes.

    Built lazily: states imports availability, which imports this module.
    rate_limit (states.STOP_KIND_RATE_LIMIT) has no run-level explanation.
    """
    from . import states
    return {states.STOP_KIND_USER: "user_stop", states.STOP_KIND_SHUTDOWN: "user_stop",
            states.STOP_KIND_CANCELLED: "user_stop",
            states.STOP_KIND_MEMORY: "memory",
            states.STOP_KIND_ENDPOINTS_UNRESPONSIVE: "endpoint_unresponsive",
            states.STOP_KIND_DURATION: "max_duration",
            states.STOP_KIND_REQUEST_BUDGET: "request_budget",
            states.STOP_KIND_ERROR_THRESHOLD: "error_threshold"}


def run_stop_cause(report, target=None):
    """Classify recorded stop metadata without copying free-form messages."""
    from . import states
    observations = report.observations
    from .stop_cause import stop_kind_of
    kind = stop_kind_of(report)
    if kind is not None:
        # The recorded latch decides; only per-target endpoint aborts stay target-scoped.
        code = _recorded_stop_codes().get(kind)
        if code not in {"user_stop", "memory"} and (observations.get("target_abort_reasons") or {}).get(target):
            code = "endpoint_unresponsive"
        return (code, _STOP_MESSAGES[code]) if code else None
    if report.abort_reason in {states.STOP_CANCELLED_BY_USER, states.STOP_RUN_CANCELLED} or observations.get("user_stop_scope"):
        return "user_stop", _STOP_MESSAGES["user_stop"]
    if observations.get("resources", {}).get("memory_limit_reached"):
        return "memory", _STOP_MESSAGES["memory"]
    if (observations.get("target_abort_reasons") or {}).get(target):
        return "endpoint_unresponsive", _STOP_MESSAGES["endpoint_unresponsive"]
    if "max_duration_seconds" in report.limits_reached or report.abort_reason == states.STOP_MAX_DURATION:
        return "max_duration", _STOP_MESSAGES["max_duration"]
    if (report.abort_reason == states.STOP_REQUEST_BUDGET or observations.get("request_limit_scopes")
            or "max_requests" in report.limits_reached):
        return "request_budget", _STOP_MESSAGES["request_budget"]
    if report.abort_reason == states.STOP_ERROR_THRESHOLD:
        return "error_threshold", _STOP_MESSAGES["error_threshold"]
    return None


def run_stop_action(code):
    return {
        "user_stop": "Rerun to let it finish.",
        "max_duration": "Raise Maximum duration (--max-duration) or lower the request count, then rerun.",
        "request_budget": "Raise Maximum requests (--max-requests), then rerun.",
        "error_threshold": "Fix the request errors, or raise --stop-after-errors, then rerun.",
        "endpoint_unresponsive": "Check the endpoint is reachable, then rerun.",
        "memory": "Raise the memory limit or reduce concurrency, then rerun.",
    }[code]


# Inference budgets and target health do not shorten the post-request judge phase.
# The runner only skips/cancels judging for its stop event or memory limit.
STOP_PHASES = {
    "user_stop": frozenset({"requests", "judging"}),
    "memory": frozenset({"requests", "judging"}),
    "max_duration": frozenset({"requests"}),
    "request_budget": frozenset({"requests"}),
    "error_threshold": frozenset({"requests"}),
    "endpoint_unresponsive": frozenset({"requests"}),
}


def stop_ends_phase(stop, phase):
    return bool(stop and phase in STOP_PHASES[stop[0]])


def judging_stop_cause(report, target, stop):
    """What ended judging for ``target``: the run's latched stop when it ends judging,
    otherwise a memory guardrail recorded as interrupting this target's checks.

    The latched stop still owns run status; this only explains unjudged replies.
    """
    if stop_ends_phase(stop, "judging"):
        return stop
    interrupted = (report.observations.get("resources") or {}).get("memory_interrupted_checks") or []
    if any(isinstance(item, dict) and (target is None or item.get("target") == target) for item in interrupted):
        return "memory", _STOP_MESSAGES["memory"]
    return None


def cancelled_by_stop(record):
    # The runner's recorded flag is canonical, including imported probe records
    # whose termination reason was not retained. Traffic shares this vocabulary.
    from . import states
    from .traffic import AUTHORITATIVE_TERMINATION_REASONS
    if record.intentional:
        return False
    return (record.status in {states.REQUEST_CANCELLED, states.REQUEST_TIMEOUT}
            and record.termination_reason in AUTHORITATIVE_TERMINATION_REASONS)


def request_phase_end_ms(report, target):
    """Use recorded monotonic evidence before the wall-clock report finish."""
    ends = [r.completed_ms for r in report.requests if r.target == target
            and cancelled_by_stop(r) and r.completed_ms is not None]
    if ends:
        return min(ends)
    duration = report.observations.get("inference_duration_seconds")
    if isinstance(duration, (int, float)):
        return duration * 1000
    from datetime import datetime
    try:
        return (datetime.fromisoformat(report.finished_at.replace("Z", "+00:00"))
                - datetime.fromisoformat(report.started_at.replace("Z", "+00:00"))).total_seconds() * 1000
    except ValueError:
        return None


@dataclass(frozen=True)
class RunEvidence:
    stop: tuple | None
    scoring: tuple
    judging_stop: tuple | None = None

    @classmethod
    def from_report(cls, report, target, good):
        from .scoring_facts import scoring_facts
        stop = run_stop_cause(report, target)
        return cls(stop, tuple(scoring_facts(record) for record in good), judging_stop_cause(report, target, stop))
