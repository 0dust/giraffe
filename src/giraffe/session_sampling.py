"""Deterministic session plans, independent of worker order and response timing."""

import random

from .question_data import data
from .question_templates import fragment, template
from .session_metrics import workload_plan

_SOURCE = data("sessions.json")
_VALUE = template(_SOURCE["seeded_value"], index="04d", mode="")
_FIRST = template(_SOURCE["first_instruction"], value="")
_LATER = fragment(_SOURCE["later_instruction"])
_PADDING = fragment(_SOURCE["padding"])
_PADDED_TURN = template(_SOURCE["padded_turn"], filler="", prompt="")


def session_value(index: int, mode: str) -> str:
    return _VALUE.format(index=index, mode=mode)


def session_prompt(prompt, turn, value):
    return prompt + (_FIRST.format(value=value) if turn == 0 else _LATER)


def session_plan(settings):
    sampling = settings.sampling
    plans = []
    mixed = settings.profile == "performance"
    conversations = ([("live", index, workload) for index, workload in
                      enumerate(workload_plan(settings.workloads, settings.sessions))] if mixed else
                     [(mode, index, None) for mode in settings.modes for index in range(settings.sessions)])
    for mode, index, workload in conversations:
        seed = sampling.seed if sampling else 42
        turns = conversation_turns(settings, workload,
            f"{seed}:{index}" if mixed else f"{seed}:{mode}:{index}")
        plans.append({"workload": workload, "turns": turns, **({"mode": mode, "index": index} if not mixed else {})})
    return plans


def conversation_turns(settings, workload, seed):
    """Sample one history using only its logical identity, never peer progress."""
    sampling = settings.sampling
    mixed = settings.profile == "performance"
    rng = random.Random(seed)

    def sample(field, default):
        distribution = getattr(sampling, field) if sampling else None
        return (rng.choices(distribution.values, weights=distribution.weights, k=1)[0]
                if distribution else default)

    count = int(sample("turn_count", len(workload.turns))) if mixed else len(settings.turns)
    turns = []
    for turn in range(count):
        turns.append({
            "think_time_seconds": sample("think_time_seconds", settings.delay_seconds) if turn else 0,
            "input_tokens": sample("input_tokens", None),
            "output_tokens": int(sample("output_tokens", (workload.max_tokens if workload else None) or settings.max_tokens)),
        })
    return turns


async def prepare_session_input(run, target, prompt, tokens):
    from .local_tokenizer import prepare_messages

    def build_messages(chars):
        filler = (_PADDING * (chars // len(_PADDING) + 1))[:chars]
        content = _PADDED_TURN.format(filler=filler, prompt=prompt) if chars else prompt
        return [{"role": "user", "content": content}]

    return await prepare_messages(run, target, "session_input", build_messages, int(tokens),
                                  tolerance=.05, content_only=True)
