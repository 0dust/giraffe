"""Prompt processing speed: engine-reported prefill rate per prompt length.

Each length sends ``cold_repeats`` prompts with a fresh first line, then one
byte-identical repeat of the last. A response becomes a cold or cache-hit sample
only when the engine's own timing and cache counts support that condition
(definition ``prefill-v1``). Classification is stored on each record when it
arrives; results, comparisons and exports read it and never classify again.
"""

from __future__ import annotations

import asyncio
import re
import statistics
import uuid
from collections import Counter

from giraffe import clock, states
from giraffe.display_format import number
from giraffe.models import CheckResult, RequestSpec

COLD, CACHE_HIT = "cold", "cache_hit"
CONDITIONS = (COLD, CACHE_HIT)
PLANNED_CACHE = {COLD: "unique", CACHE_HIT: "repeat"}
# The cache band that confirms each condition (records' workload.prefill_cache).
CONDITION_CACHE = {COLD: "uncached", CACHE_HIT: "cached"}
CONDITION_LABELS = {COLD: "Cold", CACHE_HIT: "Cache hit"}
# Any threshold change must change the definition id: stored classifications are the source of truth.
DEFINITION_ID = "prefill-v1"
THRESHOLDS = {"cold_max_cached_fraction": .10, "cache_hit_min_cached_fraction": .50, "rate_agreement": .01}
# Placeholder nonce of the runtime width, so local sizing counts the sent prompt length.
PLACEHOLDER_NONCE = "0" * 32
# Same input-length tolerance as the Load test's local sizing.
INPUT_TOKEN_TOLERANCE = .1
QUALIFYING_OUTCOMES = {"ok", "invalid", "budget_exhausted"}
# Engines' own system_fingerprint: llama.cpp b<build>-<commit>, Ollama fp_ollama. Positive evidence when the target
# names no engine; a fingerprint naming a different engine than the target's disqualifies the timings.
LLAMACPP_BUILD = re.compile(r"^b\d+-[0-9a-f]+$")
OLLAMA_FINGERPRINT = "fp_ollama"
CACHED_USAGE = "usage.prompt_tokens_details.cached_tokens"
# Single producer of every source's label, scope, definition and reference; results emit them in
# metrics.prefill.sources and renderers read them from there. A per-request source with versions qualifies only those.
PREFILL_SOURCES = {
    "llamacpp.timings": {
        "engine": "llamacpp", "scope": "per_request", "label": "llama.cpp timings · per request",
        "definition": "timings.prompt_n / (timings.prompt_ms / 1000)",
        "reference": "llama.cpp tools/server/README.md response timings (prompt_n, cache_n, prompt_ms, prompt_per_second)",
    },
    "ollama.timings": {
        "engine": "ollama", "scope": "per_request", "label": "Ollama timings · per request",
        "definition": "(usage.prompt_tokens − usage.prompt_tokens_details.cached_tokens) / (timings.prompt_ms / 1000)",
        "reference": ("Ollama openai/openai.go ToTimings and ToUsage, middleware/openai.go, llm/llama_server.go "
                      "(PromptEvalCount = cache_n + prompt_n), api/types.go Metrics prompt eval rate"),
        "versions": ("0.40.17", "0.40.18", "0.40.19", "0.40.20", "0.40.21", "0.40.22"),
        "verification": "0.40.17: live run and source, 2026-12-12; 0.40.18–0.40.22: those code paths unchanged since 0.40.17",
    },
    "llamacpp.metrics": {
        "engine": "llamacpp", "scope": "server_wide", "label": "llama.cpp /metrics · server-wide",
        "definition": "Δ llamacpp:prompt_tokens_total / Δ llamacpp:prompt_seconds_total across each length's cold requests",
        "reference": "llama.cpp tools/server/README.md /metrics contract",
        "help": "Prompt tokens over prompt seconds counted by the server during this length's cold requests. "
                "Includes any other traffic; never compared.",
    },
    "vllm.metrics": {
        "engine": "vllm", "scope": "server_wide", "label": "vLLM /metrics · server-wide · summed request prefill time",
        "definition": ("Δ vllm:request_prefill_kv_computed_tokens_sum / Δ vllm:request_prefill_time_seconds_sum across "
                       "each length's cold requests, with equal Δ _count"),
        "reference": ("vLLM vllm/v1/metrics/loggers.py and vllm/v1/metrics/stats.py (observed at request finish; "
                      "request_prefill_kv_computed_tokens since 0.13.0)"),
        "help": "New (uncached) prompt tokens over summed per-request prefill time, from requests that finished during "
                "this length's cold block. Overlapping requests add their time; includes other traffic; never compared.",
    },
    "mtplx.latest": {
        "engine": "mtplx", "scope": "latest_request", "label": "MTPLX latest request",
        "definition": "mtplx_latest_prefill_tokens_per_second of the latest completed request on the server",
        "reference": "MTPLX mtplx/server/openai.py",
        "help": "The server's latest completed request, not linked to these requests; never compared.",
    },
}
# Per-request source by engine, from the table above.
TIMINGS_SOURCES = {spec["engine"]: source for source, spec in PREFILL_SOURCES.items() if spec["scope"] == "per_request"}
SOURCE_FIELDS = ("label", "scope", "definition", "reference", "help", "versions", "verification")
# Server-wide counter families: tokens and seconds, then (vLLM) each histogram's request count.
SERVER_COUNTERS = {"llamacpp.metrics": ("prompt_tokens", "prompt_seconds"),
                   "vllm.metrics": ("prefill_computed_tokens_sum", "prefill_seconds_sum",
                                    "prefill_computed_tokens_count", "prefill_seconds_count")}
SERVER_MISSING = {
    "llamacpp.metrics": "Fresh prompt token and prompt second counters were not available before and after this length.",
    "vllm.metrics": ("Fresh vllm:request_prefill_kv_computed_tokens and vllm:request_prefill_time_seconds histograms "
                     "were not available before and after this length; the token histogram needs vLLM 0.13.0 or later."),
}
# The telemetry profile picks the server-wide source when known, otherwise the identified engine.
SERVER_PROFILES = {"llamacpp": "llamacpp.metrics", "vllm-v1": "vllm.metrics", "vllm-legacy": "vllm.metrics"}
SERVER_ENGINES = {"llamacpp": "llamacpp.metrics", "vllm": "vllm.metrics"}
# vLLM observes a request when it finishes, which can land after the client read its last chunk.
LATE_SCRAPE_SECONDS = .5
# An exclusion that stops the length and every longer one: (entry reason, reason for the lengths not sent).
STOPPING = {
    "context_rejected": ("The server rejected this prompt for context length.",
                         "Not sent: a smaller prompt was rejected for context length."),
    "context_truncated": ("The server counted far fewer input tokens than were sent.",
                          "Not sent: a smaller prompt came back shortened."),
}
EXCLUSION_TEXT = {
    "no_engine_timing": "no engine timing",
    "unqualified_engine": "engine timing not qualified for this engine",
    "unqualified_version": "engine version not qualified",
    "inconsistent_timing": "inconsistent engine timing",
    "partial_reuse": "cache reuse outside the condition",
    "failed": "request failed",
    "context_rejected": "rejected for context length",
    "context_truncated": "input shortened by the server",
    "window_exceeded": "exceeds the context window",
    "not_sent": "not sent",
}


def scenario(condition: str, length: int) -> str:
    return f"prefill_{condition}_{length}"


def prompt_messages(filler_chars: int, nonce: str) -> list[dict]:
    from giraffe.concurrent_load import prompt

    return [{"role": "user", "content": prompt(filler_chars, "short_answer", nonce=nonce)}]


def length_requests(config, length: int, filler_chars: int, *, nonce=lambda: uuid.uuid4().hex,
                    preparation: dict | None = None) -> list[RequestSpec]:
    """One length's requests: unique cold prompts, then an exact repeat of the last."""
    settings = config.prefill
    preparation = preparation or {}
    requests = []
    for index in range(settings.cold_repeats + 1):
        condition = COLD if index < settings.cold_repeats else CACHE_HIT
        messages = prompt_messages(filler_chars, nonce()) if condition == COLD else [dict(m) for m in requests[-1].messages]
        requests.append(RequestSpec(
            fixture_id=f"prefill.{length}.v1", scenario=scenario(condition, length), check_ids=["prefill"],
            messages=messages, scorer="none", input_chars=sum(len(m["content"]) for m in messages),
            max_tokens=settings.max_tokens, requested_input_tokens=length,
            request_timeout_seconds=config.request_timeout_seconds,
            workload={"prefill_length": length, "planned_cache": PLANNED_CACHE[condition], "order": index,
                      "local_input_tokens": preparation.get("input_tokens"),
                      "token_count_scope": preparation.get("token_count_scope"),
                      "tokenizer": preparation.get("tokenizer")}))
    return requests


def prefill_requests(config, filler_chars_by_length: dict[int, int], *, nonce=lambda: uuid.uuid4().hex):
    """Every request Prompt processing speed sends, given each length's prepared filler size."""
    return [request for length in config.prefill.input_tokens
            for request in length_requests(config, length, filler_chars_by_length[length], nonce=nonce)]


def _fingerprint_engine(evidence) -> str | None:
    """The engine a response's own system_fingerprint names, if it is a known marker."""
    build = evidence.build or ""
    return "ollama" if build == OLLAMA_FINGERPRINT else "llamacpp" if LLAMACPP_BUILD.match(build) else None


def timings_source(evidence, engine: str | None) -> str | None:
    """The single per-request source resolver: the identified engine, or with none the response's own fingerprint,
    names llama.cpp or Ollama, and no fingerprint names a different engine. Version qualification is separate."""
    marker = _fingerprint_engine(evidence)
    if engine is not None and marker not in {None, engine}:
        return None
    return TIMINGS_SOURCES.get(engine or marker)


def _unqualified_engine(evidence, engine):
    """Why timings_source found no source: the facts it read, restated."""
    if engine is None:
        return "Response carried a timings field, but neither the target nor the response identified llama.cpp or Ollama."
    if _fingerprint_engine(evidence) is not None:
        return f"Response system_fingerprint {evidence.build} names a different engine than the identified {engine}."
    return f"Response carried a timings field; engine identified as {engine}."


def _llamacpp_timings(record, evidence):
    """llama.cpp: prompt_n newly processed, cache_n reused, prompt_ms; its own rate and usage must agree."""
    processed, cached, duration, reported = evidence.prompt_n, evidence.cache_n, evidence.prompt_ms, evidence.prompt_per_second
    if None in (processed, cached, duration, reported) or processed <= 0 or duration <= 0:
        return "Engine timing omitted new tokens, cached tokens, duration or rate."
    computed = processed / (duration / 1000)
    if abs(reported - computed) > THRESHOLDS["rate_agreement"] * computed:
        return (f"Engine reported {reported:,.1f} tokens/s; "
                f"{processed:,} new tokens in {duration:,.1f} ms is {computed:,.1f} tokens/s.")
    if record.input_tokens != processed + cached:
        usage = "no usage.prompt_tokens" if record.input_tokens is None else f"usage.prompt_tokens {record.input_tokens:,}"
        return f"Engine reported {usage}; new plus cached tokens are {processed + cached:,}."
    return processed, cached, duration


def _ollama_timings(record, evidence):
    """Ollama: usage.prompt_tokens and timings.prompt_n both count the whole prompt, cached_tokens the reused part,
    timings.prompt_ms the prompt time in whole milliseconds."""
    total, cached = record.input_tokens, record.cached_prompt_tokens if record.cache_source == CACHED_USAGE else None
    if total is None or cached is None or evidence.prompt_ms is None:
        return "Engine omitted usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens or timings.prompt_ms."
    if evidence.prompt_n != total:
        reported = "no timings.prompt_n" if evidence.prompt_n is None else f"timings.prompt_n {evidence.prompt_n:,}"
        return f"Engine reported {reported}; usage.prompt_tokens is {total:,}."
    if total - cached <= 0:
        return f"Engine reported {cached:,} cached of {total:,} prompt tokens."
    return total - cached, cached, evidence.prompt_ms


INTERPRETERS = {"llamacpp.timings": _llamacpp_timings, "ollama.timings": _ollama_timings}

def cache_band(fraction: float) -> str:
    """The definition's cache bands: at most 10% cached is uncached, at least 50% cached, otherwise partial."""
    if fraction <= THRESHOLDS["cold_max_cached_fraction"]:
        return "uncached"
    return "cached" if fraction >= THRESHOLDS["cache_hit_min_cached_fraction"] else "partial"


# A per-request source's own cache counts in its raw timings, as (cached, new); Ollama's timings carry none
# (its cached tokens are usage's, read below as the usage source).
TIMINGS_CACHE = {"llamacpp.timings": lambda evidence: (evidence.cache_n, evidence.prompt_n)}


def cache_state(record, engine: str | None) -> tuple[str, str | None]:
    """Return (state, source): the cached share from qualified engine timings and from usage, independent of rate validity.

    Present sources in different bands are ``conflicting``; no source is ``unknown``. A rate-qualified sample
    can be conflicting here, since its rate reads timings only; first answers need every source to agree."""
    bands = {}
    evidence = record.prefill
    reader = TIMINGS_CACHE.get(timings_source(evidence, engine)) if evidence is not None else None
    cached, new = reader(evidence) if reader else (None, None)
    if isinstance(cached, int) and isinstance(new, int) and cached + new > 0:
        bands["timings"] = cache_band(cached / (cached + new))
    cached, total = record.cached_prompt_tokens, record.input_tokens
    if isinstance(cached, int) and isinstance(total, int) and 0 <= cached <= total and total > 0:
        bands["usage"] = cache_band(cached / total)
    if not bands:
        return "unknown", None
    agreed = set(bands.values())
    return (agreed.pop() if len(agreed) == 1 else "conflicting"), "+".join(bands)


def classify(record, engine: str | None, engine_version: dict | None = None):
    """Return (condition, exclusion, detail, interpreted) for one terminal prefill record under ``prefill-v1``.

    ``interpreted`` holds the source and its normalized new and cached tokens and duration when the source
    qualified and its fields were consistent; otherwise None."""
    from giraffe.check_verdicts import ENGINE_NAMES
    from giraffe.request_outcome import request_outcome
    from giraffe.runner import _context_rejection

    if _context_rejection(record):
        return None, "context_rejected", None, None
    outcome = request_outcome(record)
    if outcome in states.REQUEST_OUTCOME_EXCLUDED - QUALIFYING_OUTCOMES:
        # Stopped, cancelled or never dispatched by Giraffe: no server outcome to report.
        return None, "not_sent", None, None
    if record.http_status != 200 or outcome not in QUALIFYING_OUTCOMES:
        return None, "failed", None, None
    evidence = record.prefill
    if evidence is None:
        return None, "no_engine_timing", None, None
    source = timings_source(evidence, engine)
    if source is None:
        return None, "unqualified_engine", _unqualified_engine(evidence, engine), None
    local = record.workload.get("local_input_tokens")
    if (source == "ollama.timings" and local and record.input_tokens is not None
            and record.input_tokens < local * (1 - INPUT_TOKEN_TOLERANCE)):
        # Ollama shifts an over-long prompt to fit its context without an error; needs no timing semantics.
        return None, "context_truncated", (
            f"Ollama counted {record.input_tokens:,} input tokens for a prompt prepared as ~{local:,} tokens. Ollama "
            "shortens prompts longer than its context window (num_ctx / OLLAMA_CONTEXT_LENGTH) without an error."), None
    spec = PREFILL_SOURCES[source]
    if (versions := spec.get("versions")) is not None:
        name, version = ENGINE_NAMES[spec["engine"]], (engine_version or {}).get("version")
        checked = f"checked versions: {versions[0]}–{versions[-1]}"
        if version is None:
            reason = (engine_version or {}).get("reason") or "no version was reported or configured"
            return None, "unqualified_version", (f"{name} version unknown: {reason}. Set deployment.runtime.version "
                                                 f"to the running version; {checked}."), None
        if version not in versions:
            return None, "unqualified_version", f"{name} {version} has not been checked; {checked}.", None
    interpreted = INTERPRETERS[source](record, evidence)
    if isinstance(interpreted, str):
        return None, "inconsistent_timing", interpreted, None
    processed, cached, duration = interpreted
    fields = {"source": source, "processed_tokens": processed, "cached_tokens": cached, "duration_ms": duration}
    band, planned = cache_band(cached / (processed + cached)), record.workload.get("planned_cache")
    condition = next((c for c in CONDITIONS if PLANNED_CACHE[c] == planned and CONDITION_CACHE[c] == band), None)
    if condition is None:
        return None, "partial_reuse", None, fields
    if condition == COLD and not duration:
        return None, "inconsistent_timing", f"Engine reported 0 ms prompt time for {processed:,} new tokens.", None
    return condition, None, None, fields


def classification(record, engine: str | None, engine_version: dict | None = None) -> dict:
    """Workload fields stored on each prefill record when it arrives, before persistence; the record's evidence
    gains its source's interpreted fields here too, so both are written in one place."""
    condition, exclusion, detail, interpreted = classify(record, engine, engine_version)
    if interpreted:
        record.prefill = record.prefill.model_copy(update=interpreted)
    cache, source = cache_state(record, engine)
    fields = {"prefill_condition": condition, "prefill_exclusion": exclusion, "prefill_definition": DEFINITION_ID,
              "prefill_cache": cache}
    if source:
        fields["prefill_cache_source"] = source
    if detail:
        fields["prefill_detail"] = detail
    return fields


def _telemetry_profile(run, target):
    if target.metrics_profile != "unknown":
        return target.metrics_profile
    snapshots = run.observations[target.name]["serving_telemetry"]["snapshots"]
    return next((snap.get("profile") for snap in reversed(snapshots)
                 if snap.get("profile") not in {None, "unknown"}), None)


async def _scrape(run, target, phase):
    """Explicit telemetry scrape; None when the run's sample limit stopped it."""
    from giraffe.runner import _metrics

    data = run.observations[target.name]["serving_telemetry"]
    count = len(data["snapshots"])
    await _metrics(run, target, phase)
    return data["snapshots"][-1] if len(data["snapshots"]) > count else None


async def _pause(run, seconds):
    """Wait unless the run stops or reaches its deadline first; True when it may continue."""
    try:
        async with asyncio.timeout(max(0, min(seconds, run.deadline - clock.monotonic()))):
            await run.stop.wait()
    except TimeoutError:
        pass
    return not run.stop.is_set() and clock.monotonic() < run.deadline


async def _resolve_version(run, target):
    """The engine version, once per run: deployment discovery's reported value, then a configured one, then one
    /api/version read on a direct server that may be Ollama. The reading alone never identifies Ollama."""
    from giraffe.check_verdicts import behind_gateway, server_engine
    from giraffe.deployment import read_ollama_version

    fact = ((run.observations[target.name].get("deployment") or {}).get("fields") or {}).get("runtime.version") or {}
    values = [((fact.get(kind) or {}).get("value"), kind) for kind in ("reported", "configured")]
    for value, kind in [*values, (target.deployment.runtime.get("version"), "configured")]:
        if isinstance(value, str) and value:
            return {"version": value.removeprefix("v") if kind == "configured" else value, "provenance": kind, "reason": None}
    if behind_gateway(run, target):
        return {"version": None, "provenance": None, "reason": "the target is behind a gateway, so /api/version was not read"}
    if server_engine(run, target) not in {None, "ollama"}:
        return {"version": None, "provenance": None, "reason": None}
    if version := await read_ollama_version(target, run.config, deadline=run.deadline, stop=run.stop):
        return {"version": version, "provenance": "reported", "reason": None}
    return {"version": None, "provenance": None, "reason": "/api/version reported no version"}


def _server_source(profile, engine):
    return SERVER_PROFILES.get(profile) or SERVER_ENGINES.get(engine)


def _server_row(source):
    return {"source": source, "scope": PREFILL_SOURCES[source]["scope"], "state": states.PREFILL_UNAVAILABLE,
            "tokens_per_second": None, "token_delta": None, "seconds_delta": None, "requests_delta": None,
            "notes": [], "reason": None}


def _server_rate(source, before, after, expected):
    """Server-wide rate over one cold block; vLLM's histograms must count both the same requests and all of
    the block's answered requests."""
    from giraffe.telemetry import _counter_intervals

    row = _server_row(source)
    if before is None or after is None:
        return row | {"reason": "The run's telemetry sample limit was reached before this length's scrapes."}
    families = SERVER_COUNTERS[source]
    intervals, _ = _counter_intervals([before, after], list(families))
    if not intervals:
        return row | {"reason": SERVER_MISSING[source]}
    _, deltas = intervals[0]
    tokens, seconds, *counts = (sum(deltas[family].values()) for family in families)
    row |= {"token_delta": tokens, "seconds_delta": seconds}
    if counts:
        computed, timed = counts
        if computed != timed:
            return row | {"reason": (f"The server's prefill time and computed-token histograms counted different "
                                     f"requests ({timed:,.0f} and {computed:,.0f}) during this length.")}
        row["requests_delta"] = int(timed)
        if timed < expected:
            return row | {"reason": f"The server had recorded {timed:,.0f} of {expected:,} of these requests."}
        if timed > expected:
            row["notes"] = [f"Includes {timed - expected:,.0f} other finished requests."]
    if seconds <= 0:
        return row | {"reason": "The server's prompt seconds did not advance during this length."}
    return row | {"state": states.PREFILL_MEASURED, "tokens_per_second": tokens / seconds}


async def _server_aggregate(run, target, source, scraped, before, expected, length):
    """The server-wide row for one length, read before its repeat request is sent."""
    from giraffe.check_verdicts import ENGINE_NAMES

    if not scraped:
        return _server_row(source) | {"reason": f"{ENGINE_NAMES[PREFILL_SOURCES[source]['engine']]} /metrics was not scraped."}
    row = _server_rate(source, before, await _scrape(run, target, f"prefill_{length}_after"), expected)
    if row["requests_delta"] is not None and row["requests_delta"] < expected:
        if not await _pause(run, LATE_SCRAPE_SECONDS):
            return _server_row(source) | {"reason": "The run stopped before this length's server-wide reading."}
        row = _server_rate(source, before, await _scrape(run, target, f"prefill_{length}_late"), expected)
    return row


def _latest_receipt(snapshot):
    from giraffe.telemetry import _derive_mtplx

    row = {"source": "mtplx.latest", "scope": PREFILL_SOURCES["mtplx.latest"]["scope"],
           "state": states.PREFILL_UNAVAILABLE, "tokens_per_second": None, "reason": None}
    if snapshot is None:
        return row | {"reason": "The run's telemetry sample limit was reached before the receipt scrape."}
    derived = _derive_mtplx([snapshot]).get("mtplx_latest_prefill_tokens_per_second")
    if derived is None or derived["value"] is None:
        return row | {"reason": (derived or {}).get("reason") or "The server reported no latest prefill rate."}
    return row | {"state": states.PREFILL_MEASURED, "tokens_per_second": derived["value"]}


async def execute(run, target, client):
    from giraffe.check_verdicts import server_engine
    from giraffe.concurrent_load import context_window
    from giraffe.local_tokenizer import prepare_messages
    from giraffe.runner import _check_config

    config = _check_config(run.config, "prefill")
    settings = config.prefill
    observation = run.observations[target.name]
    data = observation["prefill"] = {"lengths": [], "latest_receipt": None, "engine": None, "server_source": None}
    window, _ = context_window(target, observation)
    profile = _telemetry_profile(run, target)
    server = _server_source(profile, server_engine(run, target))
    scraped = server is not None and SERVER_PROFILES.get(profile) == server
    if not scraped and server != "vllm.metrics":
        server = None  # Only vLLM, with no per-request timing, shows an unscraped server-wide row.
    # Resolved once: the server-wide rows and the per-request rows' reasons read this same source.
    data["server_source"] = server
    for length in settings.input_tokens:
        run.plan_condition(target.name, scenario(COLD, length), planned=settings.cold_repeats)
        run.plan_condition(target.name, scenario(CACHE_HIT, length), planned=1)

    def finalize(record):
        # Runs before the record is persisted, so the journal and report carry one classification.
        record.workload.update(classification(record, server_engine(run, target), data["engine"]))

    stopped = None
    try:
        # Stored once: classification and the result read this same value.
        data["engine"] = await _resolve_version(run, target)
        for length in settings.input_tokens:
            entry = {"requested_input_tokens": length, "local_input_tokens": None, "tokenizer": None,
                     "token_count_scope": None, "exclusion": None, "reason": None, "aggregate": None}
            data["lengths"].append(entry)
            if stopped:
                entry.update(exclusion="not_sent", reason=stopped)
                continue
            if not run.allowed(target.name):
                run.unfinished[target.name].add("prefill")
                stopped = "The run stopped before this length."
                entry.update(exclusion="not_sent", reason=stopped)
                continue
            preparation = await prepare_messages(
                run, target, f"prefill_preparation_{length}",
                lambda chars: prompt_messages(chars, PLACEHOLDER_NONCE), length, tolerance=INPUT_TOKEN_TOLERANCE,
                allowance="prefill")
            entry.update(local_input_tokens=preparation.get("input_tokens"), tokenizer=preparation.get("tokenizer"),
                         token_count_scope=preparation.get("token_count_scope"))
            if preparation["status"] != "calibrated":
                entry.update(exclusion="not_sent", reason=preparation.get("reason") or "Local prompt preparation was unavailable.")
                continue
            if window is not None and preparation["input_tokens"] + settings.max_tokens > window:
                entry.update(exclusion="window_exceeded", reason=(
                    f"{preparation['input_tokens']:,} input tokens plus the {settings.max_tokens}-token output cap "
                    f"exceed the {window:,}-token context window."))
                continue
            before = await _scrape(run, target, f"prefill_{length}_before") if scraped else None
            answered = 0
            for request in length_requests(config, length, preparation["filler_chars"], preparation=preparation):
                if request.workload["planned_cache"] == "repeat" and server:
                    # The server-wide delta covers the cold block only.
                    entry["aggregate"] = await _server_aggregate(run, target, server, scraped, before, answered, length)
                record = await run.request(target, client, request, finalize_record=finalize)
                if record is None:
                    run.unfinished[target.name].add("prefill")
                    entry.update(exclusion="not_sent", reason="The run stopped before this length finished.")
                    stopped = "The run stopped before this length."
                    break
                answered += request.workload["planned_cache"] == "unique" and record.http_status == 200
                if (exclusion := record.workload.get("prefill_exclusion")) in STOPPING:
                    entry.update(exclusion=exclusion, reason=STOPPING[exclusion][0])
                    stopped = STOPPING[exclusion][1]
                    break
        if profile == "mtplx":
            data["latest_receipt"] = _latest_receipt(await _scrape(run, target, "prefill_latest"))
    finally:
        for length in settings.input_tokens:
            for condition in CONDITIONS:
                run.finish_condition(target.name, scenario(condition, length))


def _median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def _rate(record):
    """Engine rate of a qualified sample; None for a cache hit whose engine reported 0 ms."""
    evidence = record.prefill
    return evidence.processed_tokens / (evidence.duration_ms / 1000) if evidence.duration_ms else None


def first_answer_rows(rows, condition, *, verified=False):
    """Answered requests of a condition with a client-observed first answer, whatever their engine timing.

    Cache counts that contradict the condition (another band, or sources that disagree) are left out: such a
    response is not a cold or cache-hit first answer. ``verified`` keeps only responses whose cache counts confirm
    the condition, the cohort a baseline compares; the display also keeps responses with no cache counts. A prompt the
    server shortened is not a first answer for its length either."""
    from giraffe.request_outcome import request_outcome

    allowed = {CONDITION_CACHE[condition]} | (set() if verified else {"unknown"})
    return [r for r in rows if r.workload.get("planned_cache") == PLANNED_CACHE[condition]
            and request_outcome(r) == "ok" and r.first_output_ms is not None
            and r.workload.get("prefill_cache") in allowed
            and r.workload.get("prefill_exclusion") != "context_truncated"]


def first_answer_text(condition: str, row: dict) -> str:
    """The first-answer cohort sentence, an indented terminal line and the UI's first-answer tooltip."""
    compared = (f"{number(row['first_output_verified_n'])} with cache counts confirming a cold prompt are compared "
                "with a baseline" if condition == COLD else "cache-hit timing is never compared")
    return f"First answer over {number(row['first_output_n'])} responses; {compared}."


def _condition(rows, condition, planned, entry, server=None):
    planned_rows = [r for r in rows if r.workload.get("planned_cache") == PLANNED_CACHE[condition]]
    answered = first_answer_rows(rows, condition)
    qualified = [r for r in planned_rows if r.workload.get("prefill_condition") == condition]
    excluded = Counter(r.workload.get("prefill_exclusion") or "partial_reuse"
                       for r in planned_rows if r.workload.get("prefill_condition") != condition)
    if missing := planned - len(planned_rows):
        code = entry["exclusion"] if entry["exclusion"] in {"window_exceeded", "not_sent"} else "not_sent"
        excluded[code] += missing
    evidence = [r.prefill for r in qualified]
    sources = {e.source for e in evidence}
    source = next(iter(sources)) if len(sources) == 1 else None
    value = {
        "state": states.PREFILL_MEASURED if qualified else states.PREFILL_UNAVAILABLE,
        "median_tokens_per_second": _median([_rate(r) for r in qualified]),
        "n": len(qualified), "planned": planned, "source": source,
        "scope": PREFILL_SOURCES[source]["scope"] if source else None,
        "input_tokens_median": _median([r.input_tokens for r in qualified]),
        "processed_tokens_median": _median([e.processed_tokens for e in evidence]),
        "cached_tokens_median": _median([e.cached_tokens for e in evidence]),
        "prompt_ms_median": _median([e.duration_ms for e in evidence]),
        "first_output_median_ms": _median([r.first_output_ms for r in answered]), "first_output_n": len(answered),
        "first_output_verified_n": len(first_answer_rows(rows, condition, verified=True)),
        "excluded": dict(excluded), "reason": None, "notes": [],
        "request_ids": [r.id for r in planned_rows],
    }
    counts = "; ".join(f"{EXCLUSION_TEXT[code]} in {count} of {planned}" for code, count in excluded.items())
    if not qualified:
        value["reason"] = (entry["reason"] if entry["exclusion"] and not planned_rows else
                           "vLLM reports no per-request prefill timing."
                           if server == "vllm.metrics" and set(excluded) == {"no_engine_timing"} else counts)
    elif counts:
        value["notes"].append(f"Excluded: {counts}.")
    if (median := value["input_tokens_median"]) is not None:
        requested = entry["requested_input_tokens"]
        if abs(median - requested) > requested * INPUT_TOKEN_TOLERANCE:
            value["notes"].append(f"The engine counted a median of {median:,.0f} input tokens for a "
                                  f"{requested:,}-token request.")
    if condition == COLD and source == "ollama.timings" and (ms := value["prompt_ms_median"]) < 100:
        value["notes"].append(f"Ollama reports prompt time in whole milliseconds; at {ms:,.0f} ms this rate "
                              f"may be overstated by up to {1 / ms:.1%}.")
    if condition == COLD and excluded.get("partial_reuse"):
        reuse = any(r.prefill is not None and r.prefill.source == "llamacpp.timings" for r in planned_rows)
        value["notes"].append(
            f"{excluded['partial_reuse']} unique prompts reported more than "
            f"{THRESHOLDS['cold_max_cached_fraction']:.0%} cached tokens."
            + (" llama.cpp --cache-reuse can reuse matching chunks after a changed first line." if reuse else ""))
    if condition == CACHE_HIT and excluded.get("partial_reuse"):
        value["notes"].append(f"The exact repeat reported less than {THRESHOLDS['cache_hit_min_cached_fraction']:.0%} cached tokens.")
    details = list(dict.fromkeys(r.workload["prefill_detail"] for r in planned_rows if r.workload.get("prefill_detail")))
    value["notes"].extend(details[:2])
    return value


def length_label(length: int) -> str:
    return f"{length:,} tokens"


def summary_text(lengths) -> str:
    parts = []
    for entry in lengths:
        cold, aggregate = entry["conditions"][COLD], entry["aggregate"]
        state = cold["state"]
        text = f"{length_label(entry['requested_input_tokens'])}: {state}"
        if state == states.PREFILL_UNAVAILABLE:
            text += f" ({cold['reason'].rstrip('.')})" if cold["reason"] else ""
            if aggregate and aggregate["state"] == states.PREFILL_MEASURED:
                text += f" · server-wide {number(aggregate['tokens_per_second'])} tok/s"
        parts.append(text)
    return " · ".join(parts)


def result(run, target):
    from giraffe.check_verdicts import ENGINE_NAMES, server_engine

    settings = run.config.prefill
    data = run.observations[target.name].get("prefill") or {"lengths": [], "latest_receipt": None, "engine": None}
    version = data.get("engine") or {}
    engine = server_engine(run, target)
    records = [r for r in run.records if r.target == target.name and "prefill" in r.check_ids]
    entries = {entry["requested_input_tokens"]: entry for entry in data["lengths"]}
    lengths = []
    for length in settings.input_tokens:
        entry = entries.get(length) or {"requested_input_tokens": length, "local_input_tokens": None,
                                        "tokenizer": None, "token_count_scope": None, "exclusion": "not_sent",
                                        "reason": "The run stopped before this length.", "aggregate": None}
        rows = [r for r in records if r.workload.get("prefill_length") == length]
        lengths.append({
            "requested_input_tokens": length, "local_input_tokens": entry["local_input_tokens"],
            "tokenizer": entry["tokenizer"], "token_count_scope": entry["token_count_scope"],
            "conditions": {COLD: _condition(rows, COLD, settings.cold_repeats, entry, data.get("server_source")),
                           CACHE_HIT: _condition(rows, CACHE_HIT, 1, entry, data.get("server_source"))},
            "aggregate": entry["aggregate"],
        })
    measured = bool(lengths) and all(entry["conditions"][COLD]["state"] == states.PREFILL_MEASURED for entry in lengths)
    # A build is llama.cpp's own fingerprint on its qualified timings, never another engine's marker.
    builds = sorted({r.prefill.build for r in records
                     if r.prefill is not None and r.prefill.source == "llamacpp.timings" and r.prefill.build})
    engine_source = None
    if engine is None and any(LLAMACPP_BUILD.match(build) for build in builds):
        # Plain llama-server declares nothing; its own build marker on qualified samples identifies it.
        engine, engine_source = "llamacpp", "build_marker"
    # One display label for the terminal and the UI.
    engine_label = ("Not identified" if engine is None else ENGINE_NAMES.get(engine, engine)
                    + (" (build marker)" if engine_source == "build_marker" else ""))
    rows = [row for entry in lengths for row in (*entry["conditions"].values(), entry["aggregate"] or {})]
    used = dict.fromkeys(row["source"] for row in [*rows, data.get("latest_receipt") or {}] if row.get("source"))
    sources = {source: {key: list(value) if isinstance(value, tuple) else value
                        for key, value in PREFILL_SOURCES[source].items() if key in SOURCE_FIELDS} for source in used}
    metrics = {"prefill": {
        "definition": {"id": DEFINITION_ID, "thresholds": dict(THRESHOLDS)}, "engine": engine,
        "engine_source": engine_source, "engine_label": engine_label,
        "engine_version": version.get("version"), "engine_version_source": version.get("provenance"),
        "builds": builds, "sources": sources, "lengths": lengths, "latest_receipt": data.get("latest_receipt"),
    }}
    if not measured and "prefill" in run.unfinished[target.name]:
        metrics["reason_code"] = "unfinished"
    return CheckResult(id="prefill", title="Prompt processing speed", target=target.name,
                       status="pass" if measured else "inconclusive", summary=summary_text(lengths),
                       metrics=metrics, required=False, evidence_ids=[r.id for r in records])
