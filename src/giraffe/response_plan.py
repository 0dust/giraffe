"""Resolve shared response batches without building fixtures or opening clients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .check_catalog import selected_work
from .models import RunConfig


@dataclass(frozen=True)
class ResponseBatch:
    scenario: Literal["initial", "warm", "generation"]
    fixture_key: Literal["short", "generation"]
    count: int
    max_output_tokens: int
    request_timeout_seconds: float
    timeout_check: str | None
    output_cap_check: str | None


def _override_owner(config: RunConfig, checks: tuple[str, ...], setting: str) -> str | None:
    return next((check for check in checks if check in config.checks
                 and (options := config.test_options.get(check)) is not None
                 and getattr(options, setting) is not None), None)


def initial_response_batch(config: RunConfig) -> ResponseBatch:
    """Also used for restart readiness when no response check was selected."""
    settings = config.effective_initial()
    shared = ("serving", "first_output")
    timeout_checks = ("access",) if "access" in config.checks else shared
    return ResponseBatch("initial", "short", 1, settings["max_output_tokens"], settings["request_timeout_seconds"],
                         _override_owner(config, timeout_checks, "request_timeout_seconds"),
                         _override_owner(config, shared, "max_output_tokens"))


def response_batches(config: RunConfig) -> tuple[ResponseBatch, ...]:
    work = selected_work(config.checks)
    batches = []
    if "initial" in work:
        batches.append(initial_response_batch(config))
    if "warm" in work:
        settings = config.effective_response()
        shared = ("serving", "first_output")
        batches.append(ResponseBatch("warm", "short", settings["samples"], settings["max_output_tokens"],
                                     settings["request_timeout_seconds"],
                                     _override_owner(config, shared, "request_timeout_seconds"),
                                     _override_owner(config, shared, "max_output_tokens")))
    if "generation" in work:
        settings = config.effective_check("generation")
        batches.append(ResponseBatch("generation", "generation", settings["samples"], settings["max_output_tokens"],
                                     settings["request_timeout_seconds"],
                                     _override_owner(config, ("generation",), "request_timeout_seconds"),
                                     _override_owner(config, ("generation",), "max_output_tokens")))
    return tuple(batches)
