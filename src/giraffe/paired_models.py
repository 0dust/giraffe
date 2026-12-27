"""Alternate two models over the same questions and pair their answer times within one run."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Coroutine
from itertools import count, product

import httpx
from pydantic import field_validator

from . import states
from .answer_workload import answer_specs
from .check_verdicts import access_remedy
from .client import LLMClient, completion_url
from .fixtures import builtin_fixtures, custom_fixtures_used, load_custom_fixtures
from .models import CheckOptions, RequestRecord, RequestSpec, RunConfig, Target, _check_config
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
# A warm-up asks for plain text. These options describe the answer to the measured question, and a server can
# reject them with other messages.
WARMUP_OPTIONS = dict.fromkeys(("tools", "tool_choice", "parallel_tool_calls", "response_format"))
MEASURED, WARMUP = "paired", "paired_warmup"
RATIO = "B time / A time; above 1, A was faster"
SIDES = ("a", "b")


class ComparisonConfig(RunConfig):
    """A run configuration checked only for what a comparison uses.

    Judge-scored questions stay unscored, so it needs no judge. Requests go one at a time for the chosen rounds, so
    the Answer correctness ``samples`` and ``concurrency`` can't conflict with the run limit or a request pack.
    """

    @field_validator("test_options")
    @classmethod
    def drop_ignored_overrides(cls, test_options: dict[str, CheckOptions]) -> dict[str, CheckOptions]:
        if options := test_options.get("correctness"):
            used = options.model_dump(exclude_unset=True, exclude={"samples", "concurrency"})
            return test_options | {"correctness": CheckOptions.model_validate(used)}
        return test_options

    def validate_active_judges(self) -> None:
        pass


def comparison_config(values: dict) -> RunConfig:
    """Validate a run configuration as a comparison of its two targets on the Answer correctness questions."""
    config = ComparisonConfig.model_validate(values | {"checks": ["correctness"]})
    if len(config.targets) != 2:
        raise ValueError(f"compare-models needs exactly two targets, and the configuration has {len(config.targets)}")
    for target in config.targets:
        try:
            _endpoint(target)
        except httpx.InvalidURL as error:
            raise ValueError(f"Target {target.name} has an invalid url: {error}") from None
    return config


def _endpoint(target: Target) -> httpx.URL:
    return httpx.URL(completion_url(target.url))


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


def pair_order(number: int, case: int) -> tuple[int, int]:
    """The order of the two targets in one pair. The first alternates by round and by case."""
    return (0, 1) if (number + case) % 2 == 0 else (1, 0)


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
                         on_round: Callable[[int], None] = lambda number: None,
                         on_server_message: Callable[[str, str], None] = lambda target, message: None) -> dict:
    """Run the comparison. Cancelling the task ends it with the pairs completed so far.

    ``on_server_message`` gets a target and its server's own words when that target never loaded. The result
    leaves them out because they can contain private values.
    """
    cases = comparison_cases(config)
    run = _Run(config, None, None)
    # A placement read would share the server with the measured request that follows it.
    run.placement_tasks = dict.fromkeys((target.name for target in config.targets))
    first, second = config.targets
    stopped, interrupted = None, False
    with PhaseSampler("traffic") as sampler:
        apply_samples = attach_memory_sampler(run, sampler)
        try:
            stopped = starting_gpu_memory_block(await check_starting_gpu_memory(config))
            if stopped is None:
                async with _client(run, first) as a, _client(run, second) as b:
                    stopped = await _send_watched(run, _send(run, cases, rounds, (a, b), on_round))
                    # As in giraffe run, passing the time or memory limit during traffic counts even when the last
                    # reply arrives before the limit can interrupt it, or before the next memory sample.
                    if stopped is None:
                        sampler.sample()
                        apply_samples()
                        if passed := _limits_passed(run):
                            stopped = f"A limit was passed before the last reply finished: {'; '.join(passed)}."
        except asyncio.CancelledError:
            asyncio.current_task().uncancel()
            stopped, interrupted = "Stopped before every round finished.", True
        finally:
            sampler.detach()
    for target in config.targets:
        last = _failed_warmup(run.records, target)
        if last is not None and last.server_message and config.retention != "none":
            on_server_message(target.name, last.server_message)
    return summarize(config, cases, rounds, run.records, stopped=stopped, interrupted=interrupted)


def _limits_passed(run: _Run) -> list[str]:
    """The time and memory limits passed. ``run.reason`` keeps only the first cause, which may be another one.

    Time counts up to the last reply, not the clock now, which includes writing progress to the terminal.
    """
    limit = run.config.max_duration_seconds
    late = limit is not None and run.records[-1].completed_ms >= limit * 1000
    passed = [states.STOP_MAX_DURATION] if late else []
    if run.memory_limit_reached:
        memory = run.memory_limit_reason.params
        passed.append(f"memory limit reached: RAM grew by {memory['growth_mib']:,} MiB, "
                      f"over the {memory['limit_mib']:,} MiB limit")
    return passed


def _client(run: _Run, target: Target) -> LLMClient:
    client = LLMClient(target, run.config, max_connections=run.connection_limits[target.name])
    client.logprob_budget = run.logprob_budget
    client.on_response = lambda: run.endpoint_response(target.name)
    return client


async def _send_watched(run: _Run, schedule: Coroutine[None, None, str | None]) -> str | None:
    """Send the schedule under the run's monitor, which cancels it when a limit is passed during a request."""
    task = asyncio.create_task(schedule)
    run.target_tasks = dict.fromkeys((target.name for target in run.config.targets), task)
    monitor = asyncio.create_task(run.monitor([task]))
    try:
        return await task
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)


def _warmup_specs(cases: list[RequestSpec]) -> list[RequestSpec]:
    """For each question, an unscored request that differs from it only in its messages and answer format.

    Keeping the question's limits and other options means the server accepts one whenever it accepts the other.
    The messages match no measured question, so a warm-up can't put one in the server's prompt cache.
    """
    measured = [message.get("content") for case in cases for message in case.messages]
    prompt = next(text for number in count(1) if (text := f"Reply with the number {number}.") not in measured)
    return [case.model_copy(update={
        "scenario": WARMUP, "messages": [{"role": "user", "content": prompt}], "input_chars": len(prompt),
        "options": case.options | WARMUP_OPTIONS, "scorer": "none", "expected": None, "expected_provided": False,
        "rubric": None, "tool_expectation": None, "schema_": None, "must_not_contain": None}) for case in cases]


async def _send(run: _Run, cases: list[RequestSpec], rounds: int, clients: tuple[LLMClient, LLMClient],
                on_round: Callable[[int], None]) -> str | None:
    """Send every pair in order, one request at a time. Return why it ended early, or None."""
    def stop_reason() -> str | None:
        return next(filter(None, (run.stop_reason(target.name) for target in run.config.targets)), None)

    def unsent_reason(target: Target) -> str:
        if run.remaining(target.name) == 0:
            return f"it used its share of max_requests ({run.quotas[target.name]} of {run.config.max_requests})"
        return "the request was not completed"

    warmups = _warmup_specs(cases)
    for number, case in product(range(rounds), range(len(cases))):
        for side in pair_order(number, case):
            target = run.config.targets[side]
            for spec in (warmups[case], cases[case]):
                record, interrupted = None, False
                if stop_reason() is None:
                    try:
                        record = await run.request(target, clients[side], spec.model_copy(update={
                            "workload": spec.workload | {"paired_round": number, "paired_case": case}}))
                    except asyncio.CancelledError:
                        # Without a limit to report, the caller cancelled the run.
                        if stop_reason() is None:
                            raise
                        interrupted = True
                # The time limit instead ends the request with a cancelled record. Either may hit the last one.
                interrupted = interrupted or record is not None and request_outcome(record) == "cancelled"
                if record is None or interrupted:
                    return (f"Stopped in round {number + 1} of {rounds}, {'during' if interrupted else 'before'} "
                            f"a request to {target.name}: {stop_reason() or unsent_reason(target)}.")
                if spec is warmups[case] and not _loaded(record):
                    break
        if case == len(cases) - 1:
            on_round(number + 1)
    return None


def _loaded(warmup: RequestRecord) -> bool:
    # A reasoning model may spend the whole output limit thinking, which still loads it.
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
    reasons += [reason for target in config.targets if (reason := _never_loaded(records, target))]
    a, b = config.targets
    one_endpoint = a.model != b.model and _endpoint(a) == _endpoint(b)
    results = [{"case": spec.fixture_id, **_case_result(sent, rounds, index, one_endpoint=one_endpoint)}
               for index, spec in enumerate(cases)]
    short = [case for case in results if case["status"] == "inconclusive"]
    if any(case["same_model_pairs"] for case in short):
        reasons.append(f"The server reported the same model for requests naming {a.model!r} and {b.model!r}, so those "
                       "pairs are left out. It may ignore the requested name.")
    if any(case["warmup_model_differs"] for case in short):
        reasons.append("The server reported different models for a warm-up and the measured request after it, so "
                       "those pairs are left out. The measured time may include loading the model.")
    if short:
        reasons.append(f"{len(short)} of {len(results)} cases have fewer than {MINIMUM_PAIRS} complete pairs.")
    return {
        "status": "inconclusive" if reasons else "measured", "reasons": reasons, "interrupted": interrupted,
        **_identity(config), "rounds": rounds, "minimum_pairs": MINIMUM_PAIRS, "ratio": RATIO,
        "requests": {"planned": 4 * len(cases) * rounds, "sent": dispatched_count(records)},
        "cases": results, "warnings": model_identity_warnings(config, records, every_name=True),
    }


def _case_result(sent: dict, rounds: int, case: int, *, one_endpoint: bool) -> dict:
    """Pair one question's replies. ``one_endpoint`` means one server was asked for two different models."""
    pairs, counted, both_cut = [], {side: [] for side in SIDES}, 0
    measured = {side: [] for side in SIDES}
    outcomes = {side: Counter() for side in SIDES}
    for number in range(rounds):
        records = {side: sent.get((MEASURED, side, number, case)) for side in SIDES}
        pair = {"round": number + 1, "first": SIDES[pair_order(number, case)[0]], "ratio": None, "left_out": None}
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
            pair["left_out"] = "incomplete"
        elif one_endpoint and records["a"]._observed_models & records["b"]._observed_models:
            pair["left_out"] = "same_model"
        elif any(_model_changed(sent[WARMUP, side, number, case], records[side]) for side in SIDES):
            pair["left_out"] = "warmup_model_differs"
        elif pair["a"]["cut"] != pair["b"]["cut"]:
            # A cut reply's time ends at the output limit, so it isn't comparable with a finished one.
            pair["left_out"] = "one_reply_cut"
        if pair["left_out"]:
            continue
        both_cut += pair["a"]["cut"]
        pair["ratio"] = pair["b"]["ms"] / pair["a"]["ms"]
        for side in SIDES:
            counted[side].append(records[side])
    left_out = Counter(pair["left_out"] for pair in pairs)
    ratios = [pair["ratio"] for pair in pairs if pair["ratio"] is not None]
    wins = {"a": sum(ratio > 1 for ratio in ratios), "b": sum(ratio < 1 for ratio in ratios),
            "ties": sum(ratio == 1 for ratio in ratios)}
    return {
        "status": "inconclusive" if len(ratios) < MINIMUM_PAIRS else "measured",
        "complete_pairs": len(ratios), "median_ratio": median(ratios), "wins": wins,
        "same_model_pairs": left_out["same_model"], "warmup_model_differs": left_out["warmup_model_differs"],
        "one_reply_cut": left_out["one_reply_cut"], "both_replies_cut": both_cut,
        **{side: _side_result(counted[side], measured[side], outcomes[side]) for side in SIDES}, "pairs": pairs,
    }


def _model_changed(warmup: RequestRecord, measured: RequestRecord) -> bool:
    names = warmup._observed_models, measured._observed_models
    return all(names) and names[0] != names[1]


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


def _warmups(records: list[RequestRecord], target: Target) -> list[RequestRecord]:
    return [record for record in records if record.scenario == WARMUP and record.target == target.name]


def _failed_warmup(records: list[RequestRecord], target: Target) -> RequestRecord | None:
    """The target's last warm-up when none of them loaded its model."""
    warmups = _warmups(records, target)
    if not warmups or any(map(_loaded, warmups)) or request_outcome(warmups[-1]) == "cancelled":
        return None
    return warmups[-1]


def _never_loaded(records: list[RequestRecord], target: Target) -> str | None:
    if (last := _failed_warmup(records, target)) is None:
        return None
    detail = f"HTTP {last.http_status}" if last.http_status else request_outcome(last)
    reason = (f"{target.name} never answered a warm-up request for {target.model!r} (last: {detail}). "
              "Giraffe names the model in each request and leaves loading it to the server.")
    if remedy := access_remedy(_warmups(records, target)):
        reason += f" {remedy[0].upper()}{remedy[1:]}, then rerun."
    return reason
