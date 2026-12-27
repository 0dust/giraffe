"""Measure request-attributed prompt processing for unique prompts and exact repeats."""
from __future__ import annotations

import math
import re
import secrets
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from itertools import chain

from pydantic import ValidationError

from giraffe import reason_codes as rc, states
from giraffe.concurrent_load import nonce_pattern
from giraffe.deployment import sanitize
from giraffe.load_observations import WINDOW_TOLERANCE_MS
from giraffe.models import CheckResult, Prefill, RequestRecord, RequestSpec, _check_config
from giraffe.request_measurements import (
    consistent_prompt_counts,
    prompt_work,
    qualified_first_output,
    qualified_token_mark,
)
from giraffe.request_outcome import request_outcome
from giraffe.response_evaluation import context_rejection
from giraffe.stats import median
from giraffe.telemetry import read_vllm_prefill, vllm_prefill_interval

COLD, CACHE_HIT = "cold", "cache_hit"
PLANNED_CACHE = {COLD: "unique", CACHE_HIT: "repeat"}
CONDITION_LABELS = {COLD: "Cold", CACHE_HIT: "Cache hit"}
PLANNED_LABELS = {COLD: "Unique prompt", CACHE_HIT: "Exact repeat"}
DEFINITION_ID = "prefill-v4"
PREFILL_SCOPE = "per_request"
SERVER_WIDE_SOURCE, SERVER_WIDE_SCOPE = "vllm.metrics", "server_wide"
THRESHOLDS = {"cold_max_cached_fraction": .10, "cache_hit_min_cached_fraction": .50}
INPUT_TOKEN_TOLERANCE = .1
# Ollama keeps about half its context window when it shortens a prompt; complete prompts stay near the prepared count.
MIN_COMPLETE_INPUT_FRACTION = .75
_NONCE_OPENING = re.compile(nonce_pattern(r"[0-9]{32}"))

EXCLUSION_TEXT = {
    "no_engine_timing": "no request-attributed engine timing",
    "no_engine_build": "no qualifying llama.cpp build reported",
    "mixed_engine_builds": "different engines or builds",
    "cancelled": "cancelled after sending",
    "inconsistent_timing": "invalid or inconsistent engine timing",
    "partial_reuse": "cache reuse outside the condition",
    "failed": "request failed",
    "context_rejected": "rejected for context length",
    "context_truncated": "input shortened to fit the context window",
    "window_exceeded": "exceeds the context window",
    "not_sent": "not sent",
}


def saved_settings(config: dict) -> Prefill | None:
    """Validate the saved settings without filling in missing measurement parameters."""
    if not isinstance(config, dict) or not isinstance(checks := config.get("checks"), list) or "prefill" not in checks:
        return None
    raw = config.get("prefill")
    if not isinstance(raw, dict) or not {"input_tokens", "cold_repeats", "max_tokens"} <= raw.keys():
        return None
    try:
        return Prefill.model_validate(raw)
    except ValidationError:
        return None


def scenario(condition: str, length: int) -> str:
    return f"prefill_{condition}_{length}"


def _fixture_id(length: int) -> str:
    return f"prefill.{length}.v1"


def _nonce() -> str:
    # Decimal digits keep nonce width and the built-in tokenizer's count stable.
    return f"{secrets.randbelow(10**32):032d}"


def prompt_messages(filler_chars: int, nonce: str) -> list[dict]:
    from giraffe.concurrent_load import prompt

    return [{"role": "user", "content": prompt(filler_chars, "short_answer", nonce=nonce)}]


def shape_messages(spec: RequestSpec) -> list[dict] | None:
    """Normalize only the opening nonce of a dedicated prefill request."""
    length = spec.requested_input_tokens
    if (spec.identity is not None or spec.check_ids != ["prefill"] or spec.scorer != "none"
            or length is None or spec.workload.get("prefill_length") != length
            or spec.workload.get("prefill_definition") != DEFINITION_ID
            or spec.fixture_id != _fixture_id(length)
            or spec.scenario not in {scenario(condition, length) for condition in PLANNED_CACHE}
            or len(spec.messages) != 1):
        return None
    message = spec.messages[0]
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, str):
        return None
    nonce = _NONCE_OPENING.match(content)
    if nonce is None:
        return None
    start, end = nonce.span(1)
    return [{**message, "content": content[:start] + "0" * (end - start) + content[end:]}]


def length_requests(config, length, unique_messages, input_counts, *, tokenizer, token_count_scope):
    """Build requests from the actual sized prompts, then repeat the final prompt."""
    prompts = iter(unique_messages)
    for order in range(len(input_counts) + 1):
        condition = COLD if order < len(input_counts) else CACHE_HIT
        if condition == COLD:
            messages = next(prompts)
            input_tokens = input_counts[order]
        yield RequestSpec(
            fixture_id=_fixture_id(length), scenario=scenario(condition, length), check_ids=["prefill"],
            messages=[dict(message) for message in messages], scorer="none",
            input_chars=sum(len(message["content"]) for message in messages),
            max_tokens=config.prefill.max_tokens, requested_input_tokens=length,
            request_timeout_seconds=config.request_timeout_seconds,
            workload={"prefill_length": length, "planned_cache": PLANNED_CACHE[condition], "order": order,
                      "prefill_definition": DEFINITION_ID, "local_input_tokens": input_tokens,
                      "token_count_scope": token_count_scope, "tokenizer": tokenizer},
        )


def _context_window(config, target, observation):
    from giraffe.concurrent_load import context_window

    deployed = ((observation.get("deployment") or {}).get("fields") or {}).get("serving.context_limit", {})
    if (deployed.get("reported") or {}).get("status") == "stale":
        probe = config._preflight_context_windows.get(target.name)
        if probe and type(probe.get("value")) is int and probe["value"] > 0 and probe.get("source"):
            try:
                collected = datetime.fromisoformat(probe["collected_at"])
                age = (datetime.now(timezone.utc) - collected).total_seconds()
            except (KeyError, TypeError, ValueError):
                pass
            else:
                if 0 <= age <= 3600:
                    return probe["value"], f"preflight {probe['source']}"
    return context_window(target, observation)


def _reports_vllm(run, target):
    from giraffe.check_verdicts import target_engines

    if engines := target_engines(run, target):
        return "vllm" in engines
    # A later failed scrape forgets the detected profile, so look at every snapshot.
    return any(str(snapshot.get("profile")).startswith("vllm")
               for snapshot in run.observations[target.name]["serving_telemetry"]["snapshots"])


async def execute(run, target, client):
    from giraffe.local_tokenizer import prepare_messages

    config = _check_config(run.config, "prefill")
    settings = config.prefill
    observation = run.observations[target.name]
    entries = observation["prefill"] = {}
    server_wide = observation.setdefault("prefill_server_wide", {}) if _reports_vllm(run, target) else None
    failed_read = None
    window, window_source = _context_window(run.config, target, observation)
    for length in settings.input_tokens:
        run.plan_condition(target.name, scenario(COLD, length), planned=settings.cold_repeats)
        run.plan_condition(target.name, scenario(CACHE_HIT, length), planned=1)

    try:
        for length in settings.input_tokens:
            if not run.allowed(target.name):
                run.unfinished[target.name].add("prefill")
                break
            entry = entries[length] = {"requested_input_tokens": length, "window": window, "window_source": window_source}
            builders = tuple(partial(prompt_messages, nonce=_nonce()) for _ in range(settings.cold_repeats))
            preparation = await prepare_messages(
                run, target, f"prefill_preparation_{length}", builders[0], length,
                tolerance=INPUT_TOKEN_TOLERANCE, allowance="prefill", additional_builders=builders[1:],
            )
            entry.update(local_input_tokens=preparation.get("input_tokens"), tokenizer=preparation.get("tokenizer"),
                         token_count_scope=preparation.get("token_count_scope"))
            if preparation["status"] != "calibrated":
                entry.update(exclusion="not_sent", reason=preparation.get("reason") or "Local prompt sizing was unavailable.")
                continue

            counts = preparation["input_counts"]
            if len(counts) != len(builders) or any(abs(count - length) > length * INPUT_TOKEN_TOLERANCE for count in counts):
                entry.update(exclusion="not_sent", reason="Local prompt sizing missed the requested length tolerance.")
                continue
            if window is not None and max(counts) + settings.max_tokens > window:
                entry.update(exclusion="window_exceeded", reason=(
                    f"Up to {max(counts):,} input tokens plus the {settings.max_tokens}-token output cap "
                    f"exceed the {window:,}-token context window."
                ))
                continue

            unique_messages = chain(
                [preparation["messages"]], (builder(preparation["filler_chars"]) for builder in builders[1:]),
            )
            # One failed read ends them all, so a slow metrics endpoint cannot use up the time for requests.
            answered = set()
            before = failed_read or (await read_vllm_prefill(run, target) if server_wide is not None else None)
            for request in length_requests(config, length, unique_messages, counts, tokenizer=entry["tokenizer"],
                                           token_count_scope=entry["token_count_scope"]):
                if before is not None and request.workload["planned_cache"] == PLANNED_CACHE[CACHE_HIT]:
                    after = before if "reason" in before else await read_vllm_prefill(run, target)
                    # Saved reports turn keys into strings; use them here too so both read alike.
                    server_wide[str(length)] = vllm_prefill_interval(before, after, answered)
                    if "reason" in after and failed_read is None:
                        failed_read = {"reason": f"Giraffe stopped reading vLLM's metrics after a failed read. {after['reason']}"}
                record = await run.request(target, client, request)
                if record is None:
                    run.unfinished[target.name].add("prefill")
                    entry.update(exclusion="not_sent", reason="The run stopped before this length finished.")
                    return
                if context_rejection(record):
                    entry.update(exclusion="context_rejected", reason="The server rejected this prompt for context length.")
                    return
                answered.add(record.observed_model)
    finally:
        for length in settings.input_tokens:
            for condition in PLANNED_CACHE:
                run.finish_condition(target.name, scenario(condition, length))


def cache_matches(planned, processed, cached):
    """Classify validated token counts with a positive total against the planned condition."""
    fraction = cached / (processed + cached)
    if planned == "unique":
        return fraction <= THRESHOLDS["cold_max_cached_fraction"]
    return planned == "repeat" and fraction >= THRESHOLDS["cache_hit_min_cached_fraction"]


def context_truncated(record: RequestRecord) -> bool:
    """Whether Ollama silently shortened the prompt, which it still answers with HTTP 200."""
    evidence = record.prefill or record.prefill_prompt_counts
    received, prepared = record.input_tokens, record.workload.get("local_input_tokens")
    return (evidence is not None and evidence.source == "ollama.timings"
            and type(received) is int and type(prepared) is int
            and received < prepared * MIN_COMPLETE_INPUT_FRACTION)


def _rate_observation(record: RequestRecord) -> tuple[float | None, str | None]:
    if context_rejection(record):
        return None, "context_rejected"
    if record.sent is not True:
        return None, "not_sent"
    if record.status == states.REQUEST_CANCELLED:
        return None, "cancelled"
    if record.status != states.REQUEST_COMPLETED or record.http_status != 200:
        return None, "failed"
    if context_truncated(record):
        return None, "context_truncated"
    if record.prefill is None:
        return None, "no_engine_timing"
    if record.check_ids != ["prefill"] or (record.prefill.source == "llamacpp.timings" and (
            record.prefill_build is None or record.prefill_build_sha256 != record.prefill_build.binding_sha256)):
        return None, "no_engine_build"
    counts = prompt_work(record, allow_budget_exhausted=True)
    duration, elapsed = record.prefill.duration_ms, record.elapsed_ms
    if (record.workload.get("prefill_definition") != DEFINITION_ID or counts is None
            or not math.isfinite(elapsed) or elapsed <= 0 or duration > elapsed + WINDOW_TOLERANCE_MS):
        return None, "inconsistent_timing"
    # Both engines end their prompt timer by the time they produce the first generated token.
    marks = (record.first_token_ms, record.first_reasoning_ms, record.first_output_ms)
    if any(not qualified_token_mark(mark, elapsed) or duration > mark + WINDOW_TOLERANCE_MS
           for mark in marks if mark is not None):
        return None, "inconsistent_timing"
    if not cache_matches(record.workload.get("planned_cache"), *counts):
        return None, "partial_reuse"
    rate = counts[0] * 1000 / duration
    if not math.isfinite(rate) or rate <= 0:
        return None, "inconsistent_timing"
    return rate, None


def prefill_rate(record: RequestRecord) -> float | None:
    """Rate for the planned cache condition, with compatible request evidence."""
    return _rate_observation(record)[0]


def _first_answer_cache(record):
    """Whether a possible first answer matches the plan, and whether cache counts verify it."""
    if (record.sent is not True or record.http_status != 200 or record.status != states.REQUEST_COMPLETED
            or request_outcome(record) != "ok" or not qualified_first_output(record) or context_truncated(record)):
        return False, False
    planned = record.workload.get("planned_cache")
    counts = consistent_prompt_counts(record)
    if counts is None:
        return False, False
    processed, cached = counts
    if processed is None or cached is None:
        return True, False
    matches = cache_matches(planned, processed, cached)
    return matches, matches


def _condition(rows, condition, planned, entry):
    rows = [record for record in rows if record.workload.get("planned_cache") == PLANNED_CACHE[condition]]
    samples, rates, first_answers = [], [], []
    builds = set()
    verified = 0
    excluded: Counter[str] = Counter()
    for record in rows:
        rate, exclusion = _rate_observation(record)
        if exclusion:
            excluded[exclusion] += 1
        else:
            rates.append(rate)
            samples.append(record.prefill)
            builds.add(record.prefill_build_sha256)
        answer, confirmed = _first_answer_cache(record)
        if answer:
            first_answers.append(record.first_output_ms)
            verified += confirmed

    if len(builds) > 1:
        excluded["mixed_engine_builds"] = len(samples)
        samples.clear()
        rates.clear()
    if missing := planned - len(rows):
        code = "window_exceeded" if entry.get("exclusion") == "window_exceeded" else "not_sent"
        excluded[code] += missing
    counts = "; ".join(f"{EXCLUSION_TEXT[code]} in {count} of {planned}" for code, count in excluded.items())
    label = CONDITION_LABELS[condition]
    sent_description = "unique prompts" if condition == COLD else "exact repeats"
    if not (samples or verified):
        label = PLANNED_LABELS[condition]
        if first_answers:
            label += " · cache unverified"
    input_median = median(e.processed_tokens + e.cached_tokens for e in samples)
    requested = entry["requested_input_tokens"]
    notes = [f"Excluded: {counts}."] if samples and counts else []
    if input_median is not None and abs(input_median - requested) > requested * INPUT_TOKEN_TOLERANCE:
        notes.append(f"The engine counted a median of {input_median:,.0f} input tokens for a {requested:,}-token request.")
    if samples and samples[0].source == "ollama.timings":
        # Ollama drops the fraction, so each true duration is under one millisecond longer.
        slowest = median(e.processed_tokens * 1000 / (e.duration_ms + 1) for e in samples)
        if (overstatement := median(rates) / slowest - 1) > .01:
            notes.append("Ollama reports whole milliseconds, so this rate may be overstated "
                         f"by up to about {overstatement:.0%}.")
    reason = None
    if not samples:
        reason = (entry.get("reason") if not rows else None) or counts
    return {
        "state": states.PREFILL_MEASURED if samples else states.PREFILL_UNAVAILABLE,
        "median_tokens_per_second": median(rates), "n": len(samples), "planned": planned,
        "source": samples[0].source if samples else None, "scope": PREFILL_SCOPE if samples else None,
        "input_tokens_median": input_median,
        "processed_tokens_median": median(e.processed_tokens for e in samples),
        "cached_tokens_median": median(e.cached_tokens for e in samples),
        "prompt_ms_median": median(e.duration_ms for e in samples),
        "first_output_median_ms": median(first_answers), "first_output_n": len(first_answers),
        "first_output_verified_n": verified,
        "first_output_text": f"First answer over {len(first_answers):,} {sent_description}; {verified:,} confirmed by cache counts.",
        "label": label, "excluded": dict(excluded),
        "reason": reason, "notes": notes,
        "request_ids": [record.id for record in rows],
    }


def _server_wide_exclusion(reading, records, planned):
    if reason := reading.get("reason"):
        return reason
    requests, computed, seconds = (reading.get(key) for key in ("requests", "computed_tokens", "prefill_seconds"))
    unusable = "vLLM recorded no usable prefill work for this length."
    if (type(requests) is not int or type(computed) is not int or type(seconds) is not float
            or not math.isfinite(seconds) or computed <= 0 or seconds <= 0):
        return unusable
    if len(records) != planned or any(
            record.sent is not True or record.status != states.REQUEST_COMPLETED or record.http_status != 200
            or not record.input_tokens for record in records):
        return "Not every unique prompt completed with token usage."
    if requests != planned:
        return (f"vLLM recorded {requests:,} finished requests while Giraffe sent {planned:,}. "
                + ("Other requests finished on this server." if requests > planned else
                   "The metrics endpoint does not cover every request."))
    # vLLM labels its metrics with the name its responses use, except for adapters.
    model = reading.get("model")
    if not model or any(record.observed_model != model for record in records):
        answered = ", ".join(sorted({sanitize(record.observed_model or "") for record in records}))
        return (f"vLLM's metrics are for model {model or 'unknown'}, but the responses name {answered or 'no model'}. "
                "An adapter, a gateway alias or another server's metrics can cause this.")
    prompt_tokens = sum(record.input_tokens for record in records)
    if computed > prompt_tokens or not cache_matches(PLANNED_CACHE[COLD], computed, prompt_tokens - computed):
        return f"vLLM computed {computed:,} of the {prompt_tokens:,} prompt tokens, so these prompts were not cold."
    # vLLM fills reported cached counts from the value behind its histogram. A response that omits its count
    # can account for any part of its own prompt.
    cached = prompt_tokens - computed
    bounds = [(0, record.input_tokens) if record.cached_prompt_tokens is None else (record.cached_prompt_tokens,) * 2
              for record in records]
    if (any(consistent_prompt_counts(record) is None for record in records)
            or not sum(low for low, _ in bounds) <= cached <= sum(high for _, high in bounds)):
        return f"vLLM's metrics count {cached:,} cached prompt tokens, which does not match the cached counts in its responses."
    # Each prefill ends at the first token, so it cannot outlast the client's earliest mark.
    longest = sum(min(mark for mark in (record.first_token_ms, record.first_reasoning_ms, record.first_output_ms,
                                        record.elapsed_ms) if mark is not None) + WINDOW_TOLERANCE_MS for record in records)
    if not seconds * 1000 <= longest:
        return "vLLM's prefill time exceeds the time Giraffe measured for these requests."
    if not math.isfinite(computed / seconds):
        return unusable
    return None


def server_wide_row(reading, records, planned):
    """vLLM's pooled rate over one length's unique prompts. Never a sample, and never compared."""
    reason = _server_wide_exclusion(reading, records, planned)
    row = {"state": states.PREFILL_UNAVAILABLE if reason else states.PREFILL_MEASURED,
           "source": SERVER_WIDE_SOURCE, "scope": SERVER_WIDE_SCOPE, "reason": reason}
    if reason is None:
        row.update({key: reading[key] for key in ("requests", "computed_tokens", "prefill_seconds")},
                   tokens_per_second=reading["computed_tokens"] / reading["prefill_seconds"])
    return row


@dataclass(frozen=True)
class ValidatedCondition:
    expected: dict
    rate_matches: bool
    first_output_matches: bool


def validated_condition_summary(
    summary: dict, rows: Iterable[RequestRecord], *, condition: str, length: int, planned: int,
    window_exceeded: bool = False,
) -> ValidatedCondition | None:
    """Require coverage and independently validate each measurement against the same records."""
    if not isinstance(summary, dict):
        return None
    entry = {"requested_input_tokens": length}
    if window_exceeded:
        entry["exclusion"] = "window_exceeded"
    expected = _condition(rows, condition, planned, entry)
    ids, saved_ids = expected["request_ids"], summary.get("request_ids")
    if (len(ids) > planned or len(set(ids)) != len(ids) or not isinstance(saved_ids, list)
            or len(saved_ids) != len(ids) or any(not isinstance(record_id, str) for record_id in saved_ids)
            or Counter(saved_ids) != Counter(ids)):
        return None

    def fields_match(fields):
        for field in fields:
            if field not in summary or summary[field] != expected[field]:
                return False
            value, correct = summary[field], expected[field]
            if field in {"n", "planned", "first_output_n", "first_output_verified_n"} and type(value) is not int:
                return False
            if isinstance(correct, (int, float)) and type(value) not in (int, float):
                return False
        return True

    excluded = summary.get("excluded")
    exclusions_match = (isinstance(excluded, dict) and all(type(count) is int for count in excluded.values())
                        and excluded == expected["excluded"])
    rate_matches = exclusions_match and fields_match((
        "state", "n", "planned", "source", "scope", "input_tokens_median", "processed_tokens_median",
        "cached_tokens_median", "prompt_ms_median", "median_tokens_per_second",
    ))
    first_output_matches = fields_match(("first_output_median_ms", "first_output_n", "first_output_verified_n"))
    return ValidatedCondition(expected, rate_matches, first_output_matches)


def condition_summary_matches(
    summary: dict, rows: Iterable[RequestRecord], *, condition: str, length: int, planned: int,
    include_first_output: bool = False, window_exceeded: bool = False,
) -> bool:
    """Check saved aggregates and covered request IDs against the supplied records."""
    validated = validated_condition_summary(
        summary, rows, condition=condition, length=length, planned=planned, window_exceeded=window_exceeded,
    )
    return (validated is not None and validated.rate_matches
            and (not include_first_output or validated.first_output_matches))


def summary_text(lengths):
    parts = []
    for entry in lengths:
        cold = entry["conditions"][COLD]
        state, reason = cold["state"], cold["reason"]
        parts.append(f"{entry['requested_input_tokens']:,} tokens: {state}" + (f" ({reason})" if reason else ""))
    return " · ".join(parts)


def result(run, target):
    settings = _check_config(run.config, "prefill").prefill
    entries = run.observations[target.name].get("prefill", {})
    server_wide = run.observations[target.name].get("prefill_server_wide")
    records = [record for record in run.records if record.target == target.name and "prefill" in record.check_ids]
    lengths = []
    context_rejected_at = next((length for length, entry in entries.items()
                                if entry.get("exclusion") == "context_rejected"), None)
    for length in settings.input_tokens:
        entry = entries.get(length, {"requested_input_tokens": length, "reason": (
            "A smaller prompt was rejected for context length."
            if context_rejected_at is not None else "The run stopped before this length."
        )})
        rows = [record for record in records if record.workload.get("prefill_length") == length]
        lengths.append({
            "requested_input_tokens": length,
            **{key: entry.get(key) for key in ("local_input_tokens", "tokenizer", "token_count_scope", "window", "window_source")},
            "conditions": {COLD: _condition(rows, COLD, settings.cold_repeats, entry),
                           CACHE_HIT: _condition(rows, CACHE_HIT, 1, entry)},
            **({} if server_wide is None else {"server_wide": server_wide_row(
                server_wide.get(str(length)) or {"reason": entry.get("reason") or "The run stopped before this length finished."},
                [record for record in rows if record.workload.get("planned_cache") == PLANNED_CACHE[COLD]],
                settings.cold_repeats,
            )}),
        })
    metrics = {"prefill": {"definition": {"id": DEFINITION_ID, "thresholds": dict(THRESHOLDS)}, "lengths": lengths}}
    summary = summary_text(lengths)
    complete = all(
        not (row["excluded"].keys() & {"not_sent", "window_exceeded", "cancelled"})
        for length in lengths for row in length["conditions"].values()
    )
    if context_rejected_at is not None and any(
        row["excluded"].get("not_sent")
        for length in lengths if length["requested_input_tokens"] >= context_rejected_at
        for row in length["conditions"].values()
    ):
        note = "The server rejected a prompt for context length before the check finished."
        metrics["prefill"]["note"] = note
        summary += f" · {note}"
    unfinished = "prefill" in run.unfinished[target.name]
    measured = all(length["conditions"][COLD]["state"] == states.PREFILL_MEASURED for length in lengths)
    if unfinished:
        metrics["reason_code"] = "unfinished"
    return CheckResult(id="prefill", title="Prompt processing speed", target=target.name,
                       status="pass" if complete and measured and not unfinished else "inconclusive", summary=summary,
                       reasons=[rc.reason("unfinished")] if unfinished else [], metrics=metrics,
                       required=False, evidence_ids=[record.id for record in records])
