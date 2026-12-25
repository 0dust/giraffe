"""Shared messages for setup and gateway probes."""

from functools import cache

from . import question_data


@cache
def _probe(fixture_id: str) -> tuple[tuple[str, str], ...]:
    case = question_data.case("probes.json", fixture_id)
    if case.scorer != "none" or case.model_fields_set != {"fixture_id", "messages", "scorer"}:
        raise ValueError(f"Probe {fixture_id} must contain only unscored messages")
    return tuple((message.role, message.content) for message in case.messages)


def probe_messages(fixture_id: str) -> list[dict[str, str]]:
    return [{"role": role, "content": content} for role, content in _probe(fixture_id)]
