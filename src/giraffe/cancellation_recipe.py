"""The requests the cancellation check sends to one target.

Planned conditions, the request-plan rows and the cancellation executor take
each step's count, and whether the step runs, from this recipe. The executor
still selects fixtures and sequences its steps itself; a test keeps that order
equal to the recipe's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

BACKEND_STEP = "backend_cancellation"


def server_evidence_configured(options: Mapping[str, Any]) -> bool:
    """Whether a server trace or log is configured, so the server-stop probe fixtures are built.

    Whether probes are sent to a target is ``server_probes``; this only gates fixture building.
    """
    return bool(options["trace_file"] or options["server_log"])


def server_probes(config: Any, target: Any) -> bool:
    """Whether server-stop probes are sent to ``target``: the run's own eligibility rule, shared by the plan."""
    from .backend_cancellation import server_stop_blocker
    return server_stop_blocker(config, target)[0] is None


@dataclass(frozen=True)
class RecipeStep:
    scenario: str
    count: int
    kind: Literal["exact", "upper_bound"]


def cancellation_recipe(options: Mapping[str, Any], limits_fixtures: Sequence[Any], *,
                        probes_server: bool) -> tuple[RecipeStep, ...]:
    """The requests the cancellation check sends to one target, in send order.

    ``options`` is ``config.effective_check("cancellation")`` and
    ``limits_fixtures`` is the caller's built-in ``limits`` fixture list. Every
    step except ``BACKEND_STEP`` is an executor scenario with an exact count per
    target. ``BACKEND_STEP`` is present only when ``probes_server`` (``server_probes``
    for the target) and is identified by its plan row id, not by an executor scenario; its count is an upper bound for the whole stage, because
    ``backend_cancellation.py`` runs its own loop and decides at run time which
    requests it sends.
    """
    samples = options["samples"]
    normal = sum(spec.cancel_after_ms is None and not spec.fixture_id.startswith("limits.stop_control")
                 for spec in limits_fixtures)
    cancelled = sum(spec.cancel_after_ms is not None for spec in limits_fixtures)
    steps = [RecipeStep("stop_control", 1, "exact"),
             RecipeStep("limits", max(samples, normal), "exact")]
    if cancelled:
        steps += [RecipeStep("cancellation_baseline", 1, "exact"),
                  RecipeStep("client_cancel", cancelled, "exact")]
    steps.append(RecipeStep("cancellation_probe", samples, "exact"))
    if cancelled:
        steps.append(RecipeStep("client_deadline", 1, "exact"))
    if probes_server:
        steps.append(RecipeStep(BACKEND_STEP, 3 * samples, "upper_bound"))
    return tuple(steps)
