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


def probe_runtime(config: Any, target: Any) -> str | None:
    """The runtime that will be probed, or None if the run sends no server-stop requests."""
    from .backend_cancellation import server_stop_blocker
    reason, runtime = server_stop_blocker(config, target)
    return runtime if reason is None else None


def server_request_bound(samples: int, runtime: str | None) -> int:
    """Each probe has a follow-up. Only Ollama also needs an uncancelled reference."""
    if runtime is None:
        return 0
    return samples * (3 if runtime == "ollama" else 2)


def any_server_probes(config: Any) -> bool:
    """Whether any target is sent server-stop probes, so their fixtures are built."""
    return any(probe_runtime(config, target) for target in config.targets)


@dataclass(frozen=True)
class RecipeStep:
    scenario: str
    count: int
    kind: Literal["exact", "upper_bound"]


def cancellation_recipe(options: Mapping[str, Any], limits_fixtures: Sequence[Any], *,
                        runtime: str | None = None) -> tuple[RecipeStep, ...]:
    """The requests the cancellation check sends to one target, in send order.

    ``options`` is ``config.effective_check("cancellation")`` and
    ``limits_fixtures`` is the caller's built-in ``limits`` fixture list. Every
    step except ``BACKEND_STEP`` is an executor scenario with an exact count per
    target. ``BACKEND_STEP`` is present only for a probe-eligible runtime, identified
    by its plan row id. Its count is an upper bound for the whole stage because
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
    if runtime is not None:
        steps.append(RecipeStep(BACKEND_STEP, server_request_bound(samples, runtime), "upper_bound"))
    return tuple(steps)
