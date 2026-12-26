from __future__ import annotations

from functools import cache

from giraffe.models import RequestRecord, RunConfig, ToolFixture

from . import question_data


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


def is_discovery_rejection(record: RequestRecord) -> bool:
    expectation = record.evaluation.tool_expectation if record.evaluation else None
    return bool(expectation and expectation.choice and expectation.choice.support == "discover"
                and record.tool_evaluation and record.tool_evaluation.support == "rejected")
