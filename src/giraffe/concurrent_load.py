"""Load-test prompt preparation and window measurement helpers shared with Multi-user."""
from __future__ import annotations

import math
import re
import uuid
from giraffe.stats import distribution

from giraffe.models import RequestSpec
from giraffe.local_tokenizer import prepare_messages
from giraffe.question_data import data
from giraffe.question_identity import bind_generated_question
from giraffe.question_templates import fragment, template

def context_window(target, observation=None):
    deployment = (observation or {}).get("deployment") or {}
    facts = deployment.get("fields", {}).get("serving.context_limit", {})
    for kind in ("reported", "configured"):
        fact = facts.get(kind, {})
        value = fact.get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value), f"deployment.fields.serving.context_limit.{kind} ({fact.get('provenance', kind)})"
    serving = target.deployment.serving
    value = serving.get("context_limit")
    if isinstance(value, dict):
        value = value.get("value")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return int(value), "deployment.serving.context_limit"
    return None, None


_LOAD = data("load.json")
_LOAD_EXPECTED = fragment(_LOAD["expected"])
_NONCE = template(_LOAD["nonce_line"], nonce="")
_NONCE_BEFORE, _NONCE_AFTER = _NONCE.format(nonce="\0").split("\0")
_LOAD_FILLER = fragment(_LOAD["filler"])
_LOAD_FACT = template(_LOAD["fact"], label="").format(label=_LOAD_EXPECTED)
_LOAD_INSTRUCTION = fragment(_LOAD["instruction"])
_LOAD_SHORT = _LOAD_INSTRUCTION + fragment(_LOAD["short_suffix"])
_LOAD_LONG = _LOAD_INSTRUCTION + fragment(_LOAD["long_suffix"])


def nonce_prefix(nonce):
    """Cache-busting first line shared by Load and Multi-user prompts."""
    return _NONCE.format(nonce=nonce)


def nonce_pattern(pattern):
    """Wrap a nonce pattern with the same literal delimiters as the renderer."""
    return re.escape(_NONCE_BEFORE) + f"({pattern})" + re.escape(_NONCE_AFTER)


def _task_text(variant):
    instruction = _LOAD_SHORT if variant == "short_answer" else _LOAD_LONG
    return _LOAD_FACT + instruction


def prompt(filler_chars, variant, *, nonce=None):
    filler = (_LOAD_FILLER * (filler_chars // len(_LOAD_FILLER) + 1))[:filler_chars]
    return nonce_prefix(nonce or uuid.uuid4().hex) + filler + _task_text(variant)


def prompt_overhead(variant):
    return math.ceil(len(prompt(0, variant)) / 4)


def window_cause(reason):
    reason = (reason or "").lower()
    if any(word in reason for word in ("budget", "allowance")):
        return "budget_limited"
    if any(word in reason for word in ("time limit", "duration", "deadline")):
        return "time_limited"
    return "run_stopped"


def make_spec(settings, shape, scenario, point, filler_chars, *, calibration=False, request_timeout_seconds=None, nonce=None):
    input_size, output_size = shape.split("_")
    variant = "short_answer" if output_size == "short" else "long_output"
    input_tokens = getattr(settings.profile, input_size).input_tokens
    text = prompt(filler_chars, variant, nonce=nonce)
    cap = 1 if calibration else getattr(settings.profile, output_size).output_tokens
    request = RequestSpec(fixture_id=f"load.{shape}.{variant}", scenario=scenario, check_ids=["load"],
        messages=[{"role": "user", "content": text}], scorer="none" if calibration else "label", expected=None if calibration else _LOAD_EXPECTED,
        input_chars=len(text), max_tokens=cap, requested_input_tokens=input_tokens,
        requested_output_tokens=cap, request_timeout_seconds=request_timeout_seconds, load_point=point)
    if not calibration:
        bind_generated_question(
            request, start=-len(_task_text(variant)), generator="load.v1",
            shape=shape, variant=variant, requested_input_tokens=input_tokens,
            nonce_template=_NONCE, filler_template=_LOAD_FILLER,
        )
    return request


async def calibrate(run, target, client, settings, size, variant):
    """Prepare prompt length locally; this compatibility entry point sends no requests."""
    nonce = uuid.uuid4().hex
    result = await prepare_messages(
        run, target, f"load_preparation_{size}_{variant}",
        lambda chars: [{"role": "user", "content": prompt(chars, variant, nonce=nonce)}],
        getattr(settings.profile, size).input_tokens,
        tolerance=settings.input_token_tolerance,
    )
    # Runtime requests retain unique nonces to avoid artificial prefix-cache hits.
    # This count is preparation provenance; returned usage still qualifies results.
    result.pop("messages", None)
    result.update(size=size, variant=variant, count_scope="reference_prompt_with_same_width_nonce")
    return result


class OutputProgress:
    def __init__(self, changed):
        self.first = False
        self.chunks = 0
        self.changed = changed

    def set(self):
        self.first = True
        self.changed.set()

    def on_answer_chunk(self):
        self.chunks += 1
        self.changed.set()


def _distribution(values):
    summary = distribution(values)
    return {key: summary[key] for key in ("median", "min", "max")}


def inflight(records, start, end):
    area, events = 0., []
    if start is not None and end is not None:
        for r in records:
            a, b = max(start, r.dispatch_ms if r.dispatch_ms is not None else start), min(end, r.completed_ms if r.completed_ms is not None else end)
            if b > a:
                area += b - a
                events.extend(((a, 1), (b, -1)))
    active = peak = 0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):
        active += delta
        peak = max(peak, active)
    average = area / (end - start) if start is not None and end > start else 0
    return average, peak


def later_reservation(config):
    from giraffe.planning import count_plan
    later = [c for c in config.checks if c in {"sessions", "consistency", "tools"}]
    plan = count_plan(config.model_copy(update={"checks": later, "restart_target": None}))
    probes = 0
    if "sessions" in later and config.sessions:
        probes += sum(r["id"] == "sessions" and r["requests_per_target"] is None for r in plan["rows"])
    return plan["known_per_target"] + probes


def aggregate(statuses):
    return next((status for status in ('fail', 'blocked', 'inconclusive', 'pass') if status in statuses), 'inconclusive')
