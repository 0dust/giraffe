"""Alternate two models over the same questions and pair their answer times within one run."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Iterator

import httpx

from .answer_workload import answer_specs
from .check_verdicts import access_remedy
from .client import LLMClient, completion_url
from .fixtures import builtin_fixtures, custom_fixtures_used, load_custom_fixtures, short_fixtures
from .models import RequestRecord, RequestSpec, RunConfig, Target, _check_config
from .request_outcome import dispatched_count, request_outcome
from .request_pack import pack_specs
from .resources import PhaseSampler
from .runner import _Run, attach_memory_sampler, model_identity_warnings
from .starting_gpu_memory import check_starting_gpu_memory, starting_gpu_memory_block
from .stats import median, request_stats

DEFAULT_ROUNDS = 8
MAX_ROUNDS = 100
# Two equally fast models win every one of 6 pairs 3% of the time (2 x 0.5^6), and of 5 pairs 6%.
MINIMUM_PAIRS = 6
WARMUP_MAX_TOKENS = 32
MEASURED, WARMUP = "paired", "paired_warmup"
RATIO = "B time / A time; above 1, A was faster"
SIDES = ("a", "b")


class ComparisonConfig(RunConfig):
    """A run configuration whose judge-scored questions stay unscored, so it needs no judge."""

    def validate_active_judges(self) -> None:
        pass


def comparison_config(values: dict) -> RunConfig:
    """Validate a run configuration as a comparison of its two targets on the Answer correctness questions."""
    config = ComparisonConfig.model_validate(values | {"checks": ["correctness"]})
    if len(config.targets) != 2:
        raise ValueError(f"compare-models needs exactly two targets, and the configuration has {len(config.targets)}")
    return config


def comparison_cases(config: RunConfig) -> list[RequestSpec]:
    """The questions Answer correctness would send, asking a streaming server to count its output tokens."""
    if not (specs := pack_specs(config)):
        custom = load_custom_fixtures(config.custom_fixtures) if custom_fixtures_used(config) else []
        specs = answer_specs(_check_config(config, "correctness"), "correctness", custom, builtin_fixtures)
    cases = []
    for index, spec in enumerate(specs):
        options = config.request_options | spec.options
        if spec.stream:
            options.setdefault("stream_options", {"include_usage": True})
        cases.append(spec.model_copy(update={
            "scenario": MEASURED, "check_ids": ["correctness"], "options": options,
            "workload": spec.workload | {"paired_case": index}}))
    return cases


def schedule(rounds: int, cases: int) -> Iterator[tuple[int, int, tuple[int, int]]]:
    """Yield each pair's round, case and target order. The first target alternates by round and by case."""
    for number in range(rounds):
        for case in range(cases):
            yield number, case, (0, 1) if (number + case) % 2 == 0 else (1, 0)


def comparison_plan(config: RunConfig, rounds: int) -> dict:
    cases = comparison_cases(config)
    total = 4 * len(cases) * rounds
    warnings = []
    if rounds < MINIMUM_PAIRS:
        warnings.append(f"{rounds} rounds can't reach the {MINIMUM_PAIRS} complete pairs each case needs, "
                        "so the result will be inconclusive.")
    if config.max_requests is not None and config.max_requests < total:
        warnings.append(f"max_requests is {config.max_requests}, below the {total} planned, so the run will stop early.")
    return {**_identity(config), "rounds": rounds, "minimum_pairs": MINIMUM_PAIRS,
            "cases": [spec.fixture_id for spec in cases], "planned_total": total, "warnings": warnings}


async def compare_models(config: RunConfig, rounds: int,
                         on_round: Callable[[int], None] = lambda number: None) -> dict:
    """Run the comparison. Cancelling the task ends it with the pairs completed so far."""
    cases = comparison_cases(config)
    run = _Run(config, None, None)
    # A placement read would share the server with the measured request that follows it.
    run.placement_tasks = dict.fromkeys((target.name for target in config.targets))
    first, second = config.targets
    stopped, interrupted = None, False
    with PhaseSampler("traffic") as sampler:
        attach_memory_sampler(run, sampler)
        try:
            stopped = starting_gpu_memory_block(await check_starting_gpu_memory(config))
            if stopped is None:
                async with _client(run, first) as a, _client(run, second) as b:
                    stopped = await _send(run, cases, rounds, (a, b), on_round)
        except asyncio.CancelledError:
            asyncio.current_task().uncancel()
            stopped, interrupted = "Stopped before every round finished.", True
        finally:
            sampler.detach()
    return summarize(config, cases, rounds, run.records, stopped=stopped, interrupted=interrupted)


def _client(run: _Run, target: Target) -> LLMClient:
    client = LLMClient(target, run.config, max_connections=run.connection_limits[target.name])
    client.logprob_budget = run.logprob_budget
    client.on_response = lambda: run.endpoint_response(target.name)
    return client


async def _send(run: _Run, cases: list[RequestSpec], rounds: int, clients: tuple[LLMClient, LLMClient],
                on_round: Callable[[int], None]) -> str | None:
    """Send every pair in order, one request at a time. Return why it ended early, or None."""
    def stop_reason() -> str | None:
        return next(filter(None, (run.stop_reason(target.name) for target in run.config.targets)), None)

    warmup = short_fixtures(run.config)[0].model_copy(update={
        "scenario": WARMUP, "check_ids": ["correctness"], "scorer": "none", "expected": None,
        "expected_provided": False, "max_tokens": WARMUP_MAX_TOKENS})
    for number, case, order in schedule(rounds, len(cases)):
        for side in order:
            target = run.config.targets[side]
            for spec in (warmup, cases[case]):
                record = None
                if stop_reason() is None:
                    record = await run.request(target, clients[side], spec.model_copy(update={
                        "workload": spec.workload | {"paired_round": number, "paired_case": case}}))
                # A run limit cancels the request it interrupts, which may be the last one.
                if record is None or request_outcome(record) == "cancelled":
                    return (f"Stopped in round {number + 1} of {rounds}, {'before' if record is None else 'during'} "
                            f"a request to {target.name}: {stop_reason() or 'the request was not completed'}.")
                if spec is warmup and not _loaded(record):
                    break
        if case == len(cases) - 1:
            on_round(number + 1)
    return None


def _loaded(warmup: RequestRecord) -> bool:
    # A reasoning model may spend the whole warm-up cap thinking, which still loads it.
    return request_outcome(warmup) in {"ok", "budget_exhausted"}


def _identity(config: RunConfig) -> dict:
    return {side: {"target": target.name, "model": target.model}
            for side, target in zip(SIDES, config.targets, strict=True)}


def summarize(config: RunConfig, cases: list[RequestSpec], rounds: int, records: list[RequestRecord], *,
              stopped: str | None = None, interrupted: bool = False) -> dict:
    sides = {target.name: side for side, target in zip(SIDES, config.targets, strict=True)}
    sent = {(record.scenario, sides[record.target], record.workload["paired_round"], record.workload["paired_case"]):
            record for record in records}
    reasons = [stopped] if stopped else []
    reasons += [reason for side, target in zip(SIDES, config.targets, strict=True)
                if (reason := _never_loaded(config, target, [
                    record for (scenario, owner, *_), record in sent.items() if scenario == WARMUP and owner == side]))]
    same_model = _same_model(config, records)
    if same_model:
        reasons.append(same_model)
    results = [{"case": spec.fixture_id, **_case_result(sent, rounds, index, blocked=same_model is not None)}
               for index, spec in enumerate(cases)]
    if short := sum(case["complete_pairs"] < MINIMUM_PAIRS for case in results):
        reasons.append(f"{short} of {len(results)} cases have fewer than {MINIMUM_PAIRS} complete pairs.")
    return {
        "status": "inconclusive" if reasons else "measured", "reasons": reasons, "interrupted": interrupted,
        **_identity(config), "rounds": rounds, "minimum_pairs": MINIMUM_PAIRS, "ratio": RATIO,
        "requests": {"planned": 4 * len(cases) * rounds, "sent": dispatched_count(records)},
        "cases": results, "warnings": model_identity_warnings(config, records),
    }


def _case_result(sent: dict, rounds: int, case: int, *, blocked: bool) -> dict:
    pairs, counted, one_cut, both_cut = [], {side: [] for side in SIDES}, 0, 0
    measured = {side: [] for side in SIDES}
    outcomes = {side: Counter() for side in SIDES}
    orders = {number: order for number, index, order in schedule(rounds, case + 1) if index == case}
    for number in range(rounds):
        records = {side: sent.get((MEASURED, side, number, case)) for side in SIDES}
        pair = {"round": number + 1, "first": SIDES[orders[number][0]], "ratio": None}
        for side, record in records.items():
            if record is not None:
                measured[side].append(record)
                outcome = request_outcome(record)
            else:
                warmup = sent.get((WARMUP, side, number, case))
                outcome = "not_sent" if warmup is None or _loaded(warmup) else "warmup_failed"
            outcomes[side][outcome] += 1
            pair[side] = {"outcome": outcome, "ms": record.elapsed_ms if outcome == "ok" else None,
                          "cut": record is not None and record.finish_reason == "length"}
        pairs.append(pair)
        if any(pair[side]["outcome"] != "ok" for side in SIDES):
            continue
        if pair["a"]["cut"] != pair["b"]["cut"]:
            # A cut reply's time ends at the output limit, so it isn't comparable with a finished one.
            one_cut += 1
            continue
        both_cut += pair["a"]["cut"]
        pair["ratio"] = pair["b"]["ms"] / pair["a"]["ms"]
        for side in SIDES:
            counted[side].append(records[side])
    ratios = [pair["ratio"] for pair in pairs if pair["ratio"] is not None]
    wins = {"a": sum(ratio > 1 for ratio in ratios), "b": sum(ratio < 1 for ratio in ratios),
            "ties": sum(ratio == 1 for ratio in ratios)}
    return {
        "status": "inconclusive" if blocked or len(ratios) < MINIMUM_PAIRS else "measured",
        "complete_pairs": len(ratios), "median_ratio": median(ratios), "wins": wins,
        "one_reply_cut": one_cut, "both_replies_cut": both_cut,
        **{side: _side_result(counted[side], measured[side], outcomes[side]) for side in SIDES}, "pairs": pairs,
    }


def _side_result(counted: list[RequestRecord], measured: list[RequestRecord], outcomes: Counter) -> dict:
    """Times and tokens describe the counted pairs; answers and outcomes describe every measured request."""
    stats = request_stats(measured)
    return {
        "median_ms": median([record.elapsed_ms for record in counted]),
        "median_completion_tokens": _reported_median(counted, "completion_tokens"),
        "median_cached_prompt_tokens": _reported_median(counted, "cached_prompt_tokens"),
        "correct": stats["correct"], "scored": stats["scored"], "outcomes": dict(outcomes),
    }


def _reported_median(records: list[RequestRecord], field: str) -> float | None:
    return median([value for record in records if (value := getattr(record, field)) is not None])


def _never_loaded(config: RunConfig, target: Target, warmups: list[RequestRecord]) -> str | None:
    if not warmups or any(map(_loaded, warmups)) or request_outcome(warmups[-1]) == "cancelled":
        return None
    last = warmups[-1]
    detail = f"HTTP {last.http_status}" if last.http_status else request_outcome(last)
    if last.server_message and config.retention != "none":
        detail += f", {last.server_message!r}"
    reason = (f"{target.name} never answered a warm-up request for {target.model!r} (last: {detail}). "
              "Giraffe names the model in each request and leaves loading it to the server.")
    if remedy := access_remedy(warmups):
        reason += f" {remedy[0].upper()}{remedy[1:]}, then rerun."
    return reason


def _same_model(config: RunConfig, records: list[RequestRecord]) -> str | None:
    """Why the two sides can't be told apart, when one server answers both names with one model."""
    a, b = config.targets
    if httpx.URL(completion_url(a.url)) != httpx.URL(completion_url(b.url)) or a.model == b.model:
        return None
    observed = [{record.observed_model for record in records
                 if record.scenario == MEASURED and record.target == target.name and record.observed_model}
                for target in (a, b)]
    if len(observed[0]) != 1 or observed[0] != observed[1]:
        return None
    return (f"The server at both targets reported {min(observed[0])!r} for requests naming {a.model!r} and {b.model!r}, "
            "so the ratio may compare one model with itself. It may serve only one model and ignore the name.")
