"""Prompt processing speed: engine-reported prefill rate per prompt length.

Each length sends ``cold_repeats`` prompts with a fresh first line, then one
byte-identical repeat of the last. A response becomes a cold or cache-hit sample
only when the engine's own timing and cache counts support that condition
(definition ``prefill-v1``). Classification is stored on each record when it
arrives. Results and comparisons verify the saved classifications against the
recorded evidence.
"""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter

from giraffe import reason_codes as rc, states
from giraffe.display_format import number
from giraffe.models import CheckResult, RequestSpec, _check_config
from giraffe.request_outcome import request_outcome
from giraffe.stats import median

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
QUALIFIED_ENGINES = {"llamacpp"}
# llama.cpp's own system_fingerprint, b<build>-<commit>: positive evidence when the target names no engine.
LLAMACPP_BUILD = re.compile(r"b[0-9]+-[0-9a-f]+")
PREFILL_SOURCES = {
    "llamacpp.timings": {
        "engine": "llamacpp", "scope": "per_request",
        "definition": "timings.prompt_n / (timings.prompt_ms / 1000)",
        "reference": "llama.cpp tools/server/README.md response timings (prompt_n, cache_n, prompt_ms, prompt_per_second)",
    },
    "llamacpp.metrics": {
        "engine": "llamacpp", "scope": "server_wide",
        "definition": "Δ llamacpp:prompt_tokens_total / Δ llamacpp:prompt_seconds_total across each length's cold requests",
        "reference": "llama.cpp tools/server/README.md /metrics contract",
    },
    "mtplx.latest": {
        "engine": "mtplx", "scope": "latest_request",
        "definition": "mtplx_latest_prefill_tokens_per_second of the latest completed request on the server",
        "reference": "MTPLX mtplx/server/openai.py",
    },
}
EXCLUSION_TEXT = {
    "no_engine_timing": "no engine timing",
    "unqualified_engine": "engine timing not qualified for this engine",
    "inconsistent_timing": "inconsistent engine timing",
    "partial_reuse": "cache reuse outside the condition",
    "failed": "request failed",
    "context_rejected": "rejected for context length",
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


def timings_source(evidence, engine: str | None) -> str | None:
    """``llamacpp.timings`` when the target identifies llama.cpp, or, with no engine identified, the build marker does."""
    if engine in QUALIFIED_ENGINES or (engine is None and LLAMACPP_BUILD.fullmatch(evidence.build or "")):
        return "llamacpp.timings"
    return None


def timing_counts(evidence, engine: str | None = None) -> tuple[int, int] | None:
    """(new, cached) prompt tokens from qualified engine timings, or None: the one reader of timing token counts.

    Timings qualify by ``evidence.source``, set when the record arrives, before it is classified; an ``engine``
    instead qualifies them for that engine. Partial timings (either count missing) are no timing evidence at all."""
    if evidence is None or not (evidence.source if engine is None else timings_source(evidence, engine)):
        return None
    return _timing_token_counts(evidence)


def _timing_token_counts(evidence) -> tuple[int, int] | None:
    processed, cached = evidence.processed_tokens, evidence.cached_tokens
    if type(processed) is not int or type(cached) is not int or min(processed, cached) < 0:
        return None
    total = processed + cached
    try:
        return (processed, cached) if total > 0 and math.isfinite(total) else None
    except OverflowError:
        return None


def cache_band(fraction: float) -> str:
    """The definition's cache bands: at most 10% cached is uncached, at least 50% cached, otherwise partial."""
    if fraction <= THRESHOLDS["cold_max_cached_fraction"]:
        return "uncached"
    return "cached" if fraction >= THRESHOLDS["cache_hit_min_cached_fraction"] else "partial"


def _response_engine(record, engine: str | None) -> str | None:
    # An Ollama response uses a similar timings payload. Its own marker takes
    # precedence over a declaration for this request.
    return "ollama" if record._system_fingerprint == "fp_ollama" else engine


def cache_state(record, engine: str | None) -> tuple[str, str | None]:
    """Return (state, source): the cached share from qualified engine timings and from usage, independent of rate validity.

    Present sources in different bands are ``conflicting``; no source is ``unknown``. A rate-qualified sample
    can be conflicting here, since its rate reads timings only; first answers need every source to agree."""
    bands = {}
    if counts := timing_counts(record.prefill, _response_engine(record, engine)):
        bands["timings"] = _timing_cache_band(counts)
    cached, total = record.cached_prompt_tokens, record.input_tokens
    if isinstance(cached, int) and isinstance(total, int) and 0 <= cached <= total and total > 0:
        bands["usage"] = cache_band(cached / total)
    if not bands:
        return "unknown", None
    agreed = set(bands.values())
    return (agreed.pop() if len(agreed) == 1 else "conflicting"), "+".join(bands)


def _positive_rate(tokens, seconds) -> float | None:
    try:
        rate = tokens / seconds if tokens > 0 and seconds > 0 and math.isfinite(seconds) else None
    except OverflowError:
        return None
    return rate if rate is not None and math.isfinite(rate) and rate > 0 else None


def _timing_rate(record, counts) -> tuple[float | None, str | None]:
    evidence = record.prefill
    duration, reported = evidence.duration_ms, evidence.reported_tokens_per_second
    if counts is None or duration is None or reported is None:
        return None, "Engine timing omitted or invalidated new tokens, cached tokens, duration or rate."
    processed, cached = counts
    try:
        computed = _positive_rate(processed, duration / 1000)
        finite_reported = math.isfinite(reported)
    except OverflowError:
        computed, finite_reported = None, False
    if computed is None or not finite_reported or reported <= 0:
        return None, "Engine timing did not yield a finite positive rate."
    if abs(reported - computed) > THRESHOLDS["rate_agreement"] * computed:
        return None, (f"Engine reported {reported:,.1f} tokens/s; "
                      f"{processed:,} new tokens in {duration:,.1f} ms is {computed:,.1f} tokens/s.")
    if record.input_tokens != processed + cached:
        usage = "no usage.prompt_tokens" if record.input_tokens is None else f"usage.prompt_tokens {record.input_tokens:,}"
        return None, f"Engine reported {usage}; new plus cached tokens are {processed + cached:,}."
    return computed, None


def _timing_cache_band(counts: tuple[int, int]) -> str:
    processed, cached = counts
    return cache_band(cached / (processed + cached))


def classify(record, engine: str | None) -> tuple[str | None, str | None, str | None]:
    """Return (condition, exclusion, detail) for one terminal prefill record under ``prefill-v1``."""
    from giraffe.response_evaluation import context_rejection

    if context_rejection(record):
        return None, "context_rejected", None
    outcome = request_outcome(record)
    if outcome in states.REQUEST_OUTCOME_EXCLUDED - QUALIFYING_OUTCOMES:
        # Stopped, cancelled or never dispatched by Giraffe: no server outcome to report.
        return None, "not_sent", None
    if record.http_status != 200 or outcome not in QUALIFYING_OUTCOMES:
        return None, "failed", None
    evidence = record.prefill
    if evidence is None:
        return None, "no_engine_timing", None
    engine = _response_engine(record, engine)
    if timings_source(evidence, engine) is None:
        return None, "unqualified_engine", (
            f"Response carried a timings field; engine identified as {engine}." if engine is not None else
            "Response carried a timings field, but neither the target nor the response identified llama.cpp.")
    # Engine qualification can use the target declaration or the current response's build.
    counts = _timing_token_counts(evidence)
    rate, detail = _timing_rate(record, counts)
    if rate is None:
        return None, "inconsistent_timing", detail
    band, planned = _timing_cache_band(counts), record.workload.get("planned_cache")
    condition = next((c for c in CONDITIONS if PLANNED_CACHE[c] == planned and CONDITION_CACHE[c] == band), None)
    return (condition, None, None) if condition else (None, "partial_reuse", None)


def prefill_rate(record) -> float | None:
    """Read a saved prefill-v1 sample after checking its numerical evidence."""
    fields = record.workload
    condition = fields.get("prefill_condition")
    if (fields.get("prefill_definition") != DEFINITION_ID or condition not in CONDITIONS
            or fields.get("planned_cache") != PLANNED_CACHE[condition] or fields.get("prefill_exclusion") is not None
            or record.http_status != 200 or request_outcome(record) not in QUALIFYING_OUTCOMES
            or record.prefill is None or record.prefill.source != "llamacpp.timings"):
        return None
    counts = timing_counts(record.prefill)
    if counts is None or _timing_cache_band(counts) != CONDITION_CACHE[condition]:
        return None
    return _timing_rate(record, counts)[0]


def classification(record, engine: str | None) -> dict:
    """Workload fields stored on each prefill record when it arrives, before persistence."""
    condition, exclusion, detail = classify(record, engine)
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


def _server_rate(before, after):
    from giraffe.telemetry import _counter_intervals

    source = PREFILL_SOURCES["llamacpp.metrics"]
    row = {"source": "llamacpp.metrics", "scope": source["scope"], "state": states.PREFILL_UNAVAILABLE,
           "tokens_per_second": None, "token_delta": None, "seconds_delta": None, "reason": None}
    if before is None or after is None:
        return row | {"reason": "The run's telemetry sample limit was reached before this length's scrapes."}
    intervals, _ = _counter_intervals([before, after], ["prompt_tokens", "prompt_seconds"])
    if not intervals:
        return row | {"reason": "Fresh prompt token and prompt second counters were not available before and after this length."}
    _, deltas = intervals[0]
    tokens, seconds = sum(deltas["prompt_tokens"].values()), sum(deltas["prompt_seconds"].values())
    if seconds <= 0:
        return row | {"token_delta": tokens, "seconds_delta": seconds,
                      "reason": "The server's prompt seconds counter did not advance during this length."}
    rate = _positive_rate(tokens, seconds)
    if rate is None:
        return row | {"reason": "The server counters did not yield a finite positive rate during this length."}
    return row | {"state": states.PREFILL_MEASURED, "tokens_per_second": rate,
                  "token_delta": tokens, "seconds_delta": seconds}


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
    from giraffe.concurrent_load import context_window_fact
    from giraffe.local_tokenizer import prepare_messages

    config = _check_config(run.config, "prefill")
    settings = config.prefill
    observation = run.observations[target.name]
    data = observation["prefill"] = {"lengths": [], "latest_receipt": None}
    window, source, fact = context_window_fact(target, observation)
    profile = _telemetry_profile(run, target)
    for length in settings.input_tokens:
        run.plan_condition(target.name, scenario(COLD, length), planned=settings.cold_repeats)
        run.plan_condition(target.name, scenario(CACHE_HIT, length), planned=1)

    def finalize(record):
        # Runs before the record is persisted, so the journal and report carry one classification.
        engine = server_engine(run, target)
        if record.prefill is not None:
            record.prefill.source = timings_source(record.prefill, _response_engine(record, engine))
        record.workload.update(classification(record, engine))
        if record.prefill is not None and record.prefill.source is None:
            record.prefill.build = None

    stopped = None
    try:
        for length in settings.input_tokens:
            entry = {"requested_input_tokens": length, "local_input_tokens": None, "tokenizer": None,
                     "token_count_scope": None, "exclusion": None, "reason": None, "aggregate": None,
                     "window": window, "window_source": None}
            data["lengths"].append(entry)
            if not stopped and not run.allowed(target.name):
                run.unfinished[target.name].add("prefill")
                stopped = "The run stopped before this length."
            preparation = None if stopped else await prepare_messages(
                run, target, f"prefill_preparation_{length}",
                lambda chars: prompt_messages(chars, PLACEHOLDER_NONCE), length, tolerance=INPUT_TOKEN_TOLERANCE,
                allowance="prefill")
            entry["window_source"] = trusted_window_source(fact) if source else None
            if preparation is None:
                entry.update(exclusion="not_sent", reason=stopped)
                continue
            entry.update(local_input_tokens=preparation.get("input_tokens"), tokenizer=preparation.get("tokenizer"),
                         token_count_scope=preparation.get("token_count_scope"))
            if preparation["status"] != "calibrated":
                entry.update(exclusion="not_sent", reason=preparation.get("reason") or "Local prompt preparation was unavailable.")
                continue
            # A skipped length has no request record. Keep its prepared shape for saved comparisons.
            entry["input_chars"] = sum(len(m["content"]) for m in preparation["messages"])
            if window is not None and preparation["input_tokens"] + settings.max_tokens > window:
                entry.update(exclusion="window_exceeded", reason=(
                    f"{preparation['input_tokens']:,} input tokens plus the {settings.max_tokens}-token output cap "
                    f"exceed the {window:,}-token context window."))
                continue
            before = await _scrape(run, target, f"prefill_{length}_before") if profile == "llamacpp" else None
            for request in length_requests(config, length, preparation["filler_chars"], preparation=preparation):
                if request.workload["planned_cache"] == "repeat" and profile == "llamacpp":
                    # The server-wide delta covers the cold block only.
                    entry["aggregate"] = _server_rate(before, await _scrape(run, target, f"prefill_{length}_after"))
                record = await run.request(target, client, request, finalize_record=finalize)
                if record is None:
                    run.unfinished[target.name].add("prefill")
                    entry.update(exclusion="not_sent", reason="The run stopped before this length finished.")
                    stopped = "The run stopped before this length."
                    break
                if record.workload.get("prefill_exclusion") == "context_rejected":
                    entry.update(exclusion="context_rejected",
                                 reason="The server rejected this prompt for context length.")
                    stopped = "Not sent: a smaller prompt was rejected for context length."
                    break
        if profile == "mtplx":
            data["latest_receipt"] = _latest_receipt(await _scrape(run, target, "prefill_latest"))
    finally:
        for length in settings.input_tokens:
            for condition in CONDITIONS:
                run.finish_condition(target.name, scenario(condition, length))


def first_answer_rows(rows, condition, *, verified=False):
    """Answered requests of a condition with a client-observed first answer, whatever their engine timing.

    Cache counts that contradict the condition (another band, or sources that disagree) are left out: such a
    response is not a cold or cache-hit first answer. Both cohorts require the saved cache band to agree with
    the recorded counts. ``verified`` keeps only confirmed responses, while the display also keeps responses
    with no cache counts."""
    allowed = (CONDITION_CACHE[condition],) if verified else (CONDITION_CACHE[condition], "unknown")
    return [r for r in rows if r.workload.get("planned_cache") == PLANNED_CACHE[condition]
            and request_outcome(r) == "ok" and r.first_output_ms is not None
            and r.first_output_ms >= 0 and math.isfinite(r.first_output_ms)
            and r.workload.get("prefill_cache") in allowed
            and cache_state(r, None)[0] == r.workload["prefill_cache"]]


def first_answer_text(condition: str, row: dict) -> str:
    """The first-answer cohort sentence, stored on each condition: an indented terminal line and the UI's tooltip."""
    verified = number(row["first_output_verified_n"])
    if condition == COLD:
        return (f"First answer over {number(row['first_output_n'])} unique prompts; {verified} with cache counts "
                "confirming a cold prompt are compared with a baseline.")
    return (f"First answer over {number(row['first_output_n'])} exact repeats; {verified} with cache counts "
            "confirming reuse; cache-hit timing is never compared.")


def condition_label(condition: str, row: dict) -> str:
    """The row label, stored on each condition for the terminal and the UI: "Cold" or "Cache hit" only when at
    least one response confirms that cache condition, otherwise what was sent, marked unverified."""
    if row["n"] or row["first_output_verified_n"] or not row["first_output_n"]:
        return CONDITION_LABELS[condition]
    return f"{'Unique prompt' if condition == COLD else 'Exact repeat'} · cache unverified"


def new_tokens(record) -> int | None:
    """Newly processed prompt tokens, from the same sources in the same order as ``cache_state``:
    qualified engine timings, else usage prompt tokens minus usage cached tokens."""
    if counts := timing_counts(record.prefill):
        return counts[0]
    cached, total = record.cached_prompt_tokens, record.input_tokens
    if isinstance(cached, int) and isinstance(total, int) and 0 <= cached <= total:
        return total - cached
    return None


def trusted_window_source(fact) -> str:
    """Where a context window came from, and whether it is direct server evidence: ``reported`` only for a fresh
    report from the running server (``runtime_reported``, or this run's own preflight probe from under an hour ago),
    ``stale`` or ``unverified`` for other reports, ``configured`` for user-supplied metadata, ``declared`` for the
    target's own ``deployment.serving.context_limit``."""
    from giraffe.deployment import collection_age_seconds

    if fact is None:
        return "declared"
    if fact["kind"] != "reported":
        return "configured"
    status = fact.get("status")
    age = collection_age_seconds(fact.get("collected_at"))
    if status == "stale" or (age is not None and age >= 3600):
        return "stale"
    if age is None or age < 0:
        return "unverified"
    if status == "runtime_reported" or str(fact.get("provenance", "")).startswith("preflight "):
        return "reported"
    return "unverified"


def rate_limited(record) -> bool:
    """HTTP 429: the server or a gateway shed load. Never a failed prompt and never an error; it leaves that length
    not comparable."""
    return record.http_status == 429


def shorter_timeout(current, old) -> tuple[float, float] | None:
    """(current, baseline) request timeout when the current one is shorter: timeouts then count on neither side."""
    if not current or not old:
        return None
    timeouts = min(r.request_timeout_seconds for r in current), max(r.request_timeout_seconds for r in old)
    return timeouts if timeouts[0] < timeouts[1] else None


def _condition(rows, condition, planned, entry):
    planned_rows = [r for r in rows if r.workload.get("planned_cache") == PLANNED_CACHE[condition]]
    answered = first_answer_rows(rows, condition)
    samples = [(r, rate) for r in planned_rows if r.workload.get("prefill_condition") == condition
               and (rate := prefill_rate(r)) is not None]
    qualified = [r for r, _ in samples]
    qualified_ids = {r.id for r in qualified}
    excluded = Counter(
        r.workload.get("prefill_exclusion") or (
            "inconsistent_timing" if r.workload.get("prefill_condition") == condition else "partial_reuse"
        ) for r in planned_rows if r.id not in qualified_ids)
    if missing := planned - len(planned_rows):
        code = entry["exclusion"] if entry["exclusion"] in {"window_exceeded", "not_sent"} else "not_sent"
        excluded[code] += missing
    evidence = [r.prefill for r in qualified]
    value = {
        "state": states.PREFILL_MEASURED if qualified else states.PREFILL_UNAVAILABLE,
        "median_tokens_per_second": median(rate for _, rate in samples),
        "n": len(qualified), "planned": planned, "source": "llamacpp.timings" if qualified else None,
        "scope": PREFILL_SOURCES["llamacpp.timings"]["scope"] if qualified else None,
        "input_tokens_median": median([r.input_tokens for r in qualified]),
        "processed_tokens_median": median([e.processed_tokens for e in evidence]),
        "cached_tokens_median": median([e.cached_tokens for e in evidence]),
        "prompt_ms_median": median([e.duration_ms for e in evidence]),
        "first_output_median_ms": median([r.first_output_ms for r in answered]), "first_output_n": len(answered),
        "first_output_verified_n": len(first_answer_rows(rows, condition, verified=True)),
        "excluded": dict(excluded), "reason": None, "notes": [],
        "request_ids": [r.id for r in planned_rows],
    }
    counts = "; ".join(f"{EXCLUSION_TEXT[code]} in {count} of {planned}" for code, count in excluded.items())
    if not qualified:
        value["reason"] = entry["reason"] if entry["exclusion"] and not planned_rows else counts
    elif counts:
        value["notes"].append(f"Excluded: {counts}.")
    if (input_median := value["input_tokens_median"]) is not None:
        requested = entry["requested_input_tokens"]
        if abs(input_median - requested) > requested * INPUT_TOKEN_TOLERANCE:
            value["notes"].append(f"The engine counted a median of {input_median:,.0f} input tokens for a "
                                  f"{requested:,}-token request.")
    if condition == COLD and excluded.get("partial_reuse"):
        value["notes"].append(
            f"{excluded['partial_reuse']} unique prompts reported more than "
            f"{THRESHOLDS['cold_max_cached_fraction']:.0%} cached tokens. "
            "llama.cpp --cache-reuse can reuse matching chunks after a changed first line.")
    if condition == CACHE_HIT and excluded.get("partial_reuse"):
        value["notes"].append(f"The exact repeat reported less than {THRESHOLDS['cache_hit_min_cached_fraction']:.0%} cached tokens.")
    details = list(dict.fromkeys(r.workload["prefill_detail"] for r in planned_rows if r.workload.get("prefill_detail")))
    value["notes"].extend(details[:2])
    value.update(label=condition_label(condition, value), first_output_text=first_answer_text(condition, value))
    return value


def _engine_version(run, target):
    fields = (run.observations[target.name].get("deployment") or {}).get("fields", {})
    fact = fields.get("runtime.version", {})
    for kind in ("reported", "configured"):
        if isinstance(value := (fact.get(kind) or {}).get("value"), str) and value:
            return value
    version = target.deployment.runtime.get("version")
    return version if isinstance(version, str) and version else "not reported"


def length_label(length: int) -> str:
    return f"{length:,} tokens"


def summary_text(lengths) -> str:
    parts = []
    for entry in lengths:
        cold = entry["conditions"][COLD]
        state = cold["state"]
        parts.append(f"{length_label(entry['requested_input_tokens'])}: {state}"
                     + (f" ({cold['reason']})" if state == states.PREFILL_UNAVAILABLE and cold["reason"] else ""))
    return " · ".join(parts)


def result(run, target):
    from giraffe.check_verdicts import ENGINE_NAMES, server_engine

    settings = run.config.prefill
    data = run.observations[target.name].get("prefill") or {"lengths": [], "latest_receipt": None}
    records = [r for r in run.records if r.target == target.name and "prefill" in r.check_ids]
    entries = {entry["requested_input_tokens"]: entry for entry in data["lengths"]}
    lengths = []
    for length in settings.input_tokens:
        entry = entries.get(length) or {"requested_input_tokens": length, "local_input_tokens": None,
                                        "tokenizer": None, "token_count_scope": None, "exclusion": "not_sent",
                                        "reason": "The run stopped before this length.", "aggregate": None,
                                        "window": None, "window_source": None}
        rows = [r for r in records if r.workload.get("prefill_length") == length]
        lengths.append({
            "requested_input_tokens": length, "local_input_tokens": entry["local_input_tokens"],
            "input_chars": entry.get("input_chars"),
            "tokenizer": entry["tokenizer"], "token_count_scope": entry["token_count_scope"],
            "conditions": {COLD: _condition(rows, COLD, settings.cold_repeats, entry),
                           CACHE_HIT: _condition(rows, CACHE_HIT, 1, entry)},
            "aggregate": entry["aggregate"], "window": entry["window"], "window_source": entry["window_source"],
        })
    measured = bool(lengths) and all(entry["conditions"][COLD]["state"] == states.PREFILL_MEASURED for entry in lengths)
    # Builds only from qualified samples: an unqualified engine's response is not a llama.cpp build.
    builds = sorted({r.prefill.build for r in records
                     if r.workload.get("prefill_condition") and r.prefill is not None and r.prefill.build})
    engine, engine_source = server_engine(run, target), None
    if engine is None and any(LLAMACPP_BUILD.fullmatch(build) for build in builds):
        # Plain llama-server declares nothing; its own build marker on qualified samples identifies it.
        engine, engine_source = "llamacpp", "build_marker"
    # One display label for the terminal and the UI.
    engine_label = ("Not identified" if engine is None else ENGINE_NAMES.get(engine, engine)
                    + (" (build marker)" if engine_source == "build_marker" else ""))
    metrics = {"prefill": {
        "definition": {"id": DEFINITION_ID, "thresholds": dict(THRESHOLDS)}, "engine": engine,
        "engine_source": engine_source, "engine_label": engine_label, "engine_version": _engine_version(run, target),
        "builds": builds, "source_reference": PREFILL_SOURCES["llamacpp.timings"]["reference"],
        "lengths": lengths, "latest_receipt": data.get("latest_receipt"),
    }}
    unfinished = "prefill" in run.unfinished[target.name]
    missing = any(row["excluded"].get("not_sent") for length in lengths for row in length["conditions"].values())
    summary = summary_text(lengths)
    if missing and any(entry["exclusion"] == "context_rejected" for entry in entries.values()):
        summary += " · The server rejected a prompt for context length before the check finished."
    if unfinished:
        metrics["reason_code"] = "unfinished"
    return CheckResult(id="prefill", title="Prompt processing speed", target=target.name,
                       status="pass" if measured and not missing and not unfinished else "inconclusive",
                       summary=summary, reasons=[rc.reason("unfinished")] if unfinished else [],
                       metrics=metrics, required=False, evidence_ids=[r.id for r in records])
