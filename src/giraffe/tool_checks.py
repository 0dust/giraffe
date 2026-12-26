from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Literal

from giraffe.models import RequestRecord, RunConfig, ToolConversationFixture, ToolFixture

from . import question_data
from .request_outcome import request_outcome
from .states import REQUEST_OUTCOME_ERRORS


@cache
def _default_tool_fixture() -> ToolFixture:
    return ToolFixture.model_validate(question_data.data("tool.json"))


def default_tool_fixture() -> ToolFixture:
    return _default_tool_fixture().model_copy(deep=True)


def resolved_tool_fixtures(config: RunConfig) -> list[ToolFixture]:
    if config.tool_checks and config.tool_checks.fixtures:
        return config.tool_checks.fixtures
    if config.tool_checks and config.tool_checks.conversations:
        return []
    return [default_tool_fixture()]


def resolved_tool_modes(config: RunConfig) -> list[str]:
    if config.tool_checks and config.tool_checks.modes is not None:
        return config.tool_checks.modes
    return ["complete", "stream"] if config.stream else ["complete"]


@dataclass(frozen=True)
class ToolCase:
    """One fixture in one response mode, and how often it is sent."""

    kind: Literal["conversation", "response", "forced"]
    fixture: ToolFixture | ToolConversationFixture
    mode: str
    scenario: str
    attempts: int
    requests: int  # per attempt; an upper bound for conversations

    @property
    def planned(self) -> int:
        return self.attempts * self.requests


def tool_cases(config: RunConfig) -> list[ToolCase]:
    """Every configured case once, in send order."""
    attempts = config.effective_check("tools")["samples"]
    modes = resolved_tool_modes(config)
    cases = [ToolCase("conversation", fixture, mode, f"tools_{fixture.fixture_id}_{mode}_turn0",
                      attempts, len(fixture.steps) + 1)
             for fixture in (config.tool_checks.conversations if config.tool_checks else [])
             for mode in modes]
    custom = bool(config.tool_checks and config.tool_checks.fixtures)
    for forced in (False, True) if config.forced_tool_diagnostic else (False,):
        for fixture in resolved_tool_fixtures(config):
            if forced and fixture.choice:
                continue
            prefix = f"tools_{fixture.fixture_id}" if custom else "tools"
            choice = "forced" if forced else fixture.choice.mode if fixture.choice else "auto"
            cases.extend(ToolCase("forced" if forced else "response", fixture, mode, f"{prefix}_{choice}_{mode}",
                                  1 if forced else attempts, 1) for mode in modes)
    return cases


def tool_schedule(config: RunConfig, given_up: Collection[str] = ()) -> Iterator[ToolCase]:
    """Attempts in send order: rounds over every case, so a stopped run covers each case before repeating one.

    Cases whose scenario the caller adds to ``given_up`` are left out of later rounds.
    """
    cases = tool_cases(config)
    pending = [case for case in cases if case.kind != "forced"]
    for _ in range(config.effective_check("tools")["samples"]):
        yield from pending
        pending = [case for case in pending if case.scenario not in given_up]
        if not pending:
            break
    yield from (case for case in cases if case.kind == "forced")


def got_no_answer(record: RequestRecord) -> bool:
    """Whether an attempt ended in a request error or could not be prepared; both spend the run's error allowance."""
    outcome = request_outcome(record)
    return outcome in REQUEST_OUTCOME_ERRORS or outcome == "not_dispatched"


def is_discovery_rejection(record: RequestRecord) -> bool:
    expectation = record.evaluation.tool_expectation if record.evaluation else None
    return bool(expectation and expectation.choice and expectation.choice.support == "discover"
                and record.tool_evaluation and record.tool_evaluation.support == "rejected")
