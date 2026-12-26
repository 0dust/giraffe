"""Read an answer's planned position from what its workload saved on the request."""
from __future__ import annotations

import re
from functools import partial
from typing import NamedTuple

from .conditions import condition_display_name, condition_for
from .models import CheckResult, RequestRecord
from .pack_results import SERIAL_PASS, repeat_pass_label

_PHASES = {
    "baseline": "Baseline phase", "probe": "Probe phase", "measurement": "Measurement",
    "drain": "Drain", "post_removal": "After removal",
}


class AnswerPosition(NamedTuple):
    role: tuple
    trial: tuple | None  # None marks interchangeable repeats.
    label: str
    order: tuple[int, ...] = ()


def logical_scope(record: RequestRecord) -> str:
    """Correctness and JSON scenarios name their concurrency, which can differ between runs."""
    return re.sub(r"^(correctness|json)_c[0-9]+$", r"\1", record.scenario)


def scale_down_phases(checks: list[CheckResult]) -> dict[str, str]:
    """Map follow-up request IDs to the window that the Scale-down check assigned them."""
    phases = {}
    for check in checks:
        if check.id == "scale_down":
            capacity = (check.metrics.get("results") or {}).get("capacity") or {}
            windows = (capacity.get("metrics") or {}).get("windows") or {}
            for phase in ("drain", "post_removal"):
                for request_id in (windows.get(phase) or {}).get("request_ids") or ():
                    phases[request_id] = phase
    return phases


def answer_position(record: RequestRecord, phases: dict[str, str]) -> AnswerPosition | None:
    scenario, work, occurrence = record.scenario, record.workload, record.answer_occurrence
    owner = condition_for(scenario)["check"]
    position = partial(_position, scenario)
    if owner == "load":
        return _load_position(record)
    if owner == "multi_user":
        return _multi_user_position(record)
    if owner == "scale_down":
        if scenario != "scale_down_followup":
            return position((), None)
        if (phase := phases.get(record.id)) is None:
            return None
        return position((phase,), (occurrence, record.scheduled_offset_ms), _PHASES[phase],
                        _rate(record.traffic_rate_rps), attempt=occurrence + 1)
    if owner == "consistency":
        if "corpus_index" not in work:
            return position((work.get("level"),), None)
        return position((work["level"], work["input_bucket"]), (work["round"], work["corpus_index"]),
                        attempt=work["round"] + 1)
    if owner == "sessions":
        return position((work.get("mode"),), None)
    if occurrence is None:
        return position((), None, _rate(record.traffic_rate_rps))
    labels = ()
    if scenario == "pack_control":
        labels = (SERIAL_PASS,)
    elif scenario == "pack_loaded":
        labels = (repeat_pass_label(work.get("concurrency")), _concurrency(work.get("concurrency")))
    elif level := re.fullmatch(r"(?:correctness|json)_c([0-9]+)", scenario):
        labels = (_concurrency(int(level[1])),)
    return position((), (occurrence,), *labels, attempt=occurrence + 1)


def _position(scenario: str, role: tuple, trial: tuple | None, *labels: str | None, **numbers: int) -> AnswerPosition:
    parts = [*filter(None, labels), *(f"{name.capitalize()} {number:,}" for name, number in numbers.items())]
    return AnswerPosition(role, trial, " · ".join(parts) or condition_display_name(scenario), tuple(numbers.values()))


def _rate(rate: float | None) -> str | None:
    return f"{rate:g} requests/s" if rate else None


def _concurrency(level: int | None) -> str | None:
    return f"Concurrency {level:,}" if level else None


def _load_position(record: RequestRecord) -> AnswerPosition | None:
    point, position = record.load_point or {}, partial(_position, record.scenario)
    role = tuple(point.get(key) for key in ("type", "workload", "interference_mode", "shape", "role", "pattern", "phase"))
    labels = (_PHASES.get(point.get("phase")), _rate(point.get("rate")), _concurrency(point.get("level")))
    if point.get("pattern") in ("concurrent", "interference"):
        return position(role, None, *labels)
    if record.answer_occurrence is None:
        return None
    # Bursts share offsets, and changed arrival settings can move an offer to another time.
    trial = (record.answer_occurrence, record.scheduled_offset_ms, point.get("origin"), point.get("burst_index"))
    return position(role, trial, *labels, attempt=record.answer_occurrence + 1)


def _multi_user_position(record: RequestRecord) -> AnswerPosition | None:
    work, position = record.workload, partial(_position, record.scenario)
    if "user_id" not in work:
        return None
    scenario, population = work["scenario"], work["population"]
    # Custom fixtures can carry their own role. Only matched windows record a matched sequence.
    matched = "matched_work_sequence" in work
    policy = tuple(work.get(key) if matched else None for key in ("role", "trigger", "heavy_profile"))
    role = (scenario, population, work["user_id"], work["profile"], *policy)
    labels = (_PHASES["measurement"], f"{population:,} user{'s' if population != 1 else ''}")
    user = int(work["user_id"].rpartition("-")[2])
    if scenario in ("arrivals", "recovery"):
        index = work["offer_index"]
        trial = (index, record.scheduled_offset_ms, work["origin"])
        if scenario == "recovery":
            trial = (*trial, work["work_sequence"], work["matched_work_sequence"])
        return position(role, trial, *labels, user=user, attempt=index + 1)
    if scenario == "repeated_conversations":
        conversation, turn = work["conversation_sequence"], work["turn_id"]
        return position((*role, work["mode"]), (conversation, turn), *labels,
                        user=user, conversation=conversation, turn=turn + 1)
    sequence = work["matched_work_sequence" if matched else "request_sequence"]
    return position((*role, "cancellation_role" in work), (sequence,), *labels, user=user, attempt=sequence)
