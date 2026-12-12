"""Opt-in workloads on the suite's shared budget. No tools or server commands execute."""

from __future__ import annotations

import asyncio
import random
import uuid
from collections import Counter

from giraffe import clock, reason_codes as rc
from giraffe.fixtures import final_answer, reasoning_budget
from giraffe.logprob_workload import corpus_width, refill, sample_count
from giraffe.request_outcome import request_outcome
from giraffe.states import REQUEST_OUTCOME_ERRORS
from giraffe.overlap import NEEDS_STREAM, evidenced_overlap, scheduling_delay_windows
from giraffe.models import INTERNAL_CHECK_NAMES as CHECK_NAMES, CORE_CHECKS, CheckResult, RequestSpec, ToolExpectation
from giraffe.tool_checks import default_tool_fixture, is_discovery_rejection, resolved_tool_fixtures, resolved_tool_modes

# ToolEvaluation's checked components, in model order.
TOOL_COMPONENTS = ("choice", "arguments", "task", "protocol", "calls", "content")

# One settings block can drive multiple selectable workloads.
WORKLOAD_CHECKS = {
    "prefix": {"prefix"},
    "sessions": {"sessions"},
    "multi_user": {"multi_user"},
    "gateway_access": {"gateway_access"},
    "gateway_policy": {"gateway_policy"},
    "gateway_attribution": {"gateway_attribution"},
    "consistency": {"consistency"}, "tool_calling": {"tools"},
    "forced_tool_diagnostic": {"tools"}, "tool_checks": {"tools"},
    "load_test": {"load"},
    "scale_down": {"scale_down"},
}




def spec(prompt, scenario, check, *, expected=None, max_tokens=24,
         request_timeout_seconds=None, options=None, **workload):
    return RequestSpec(
        fixture_id=f"{scenario}.v1",
        scenario=scenario,
        check_ids=[check],
        messages=[{"role": "user", "content": prompt}],
        scorer="exact" if expected is not None else "none",
        expected=expected,
        input_chars=len(prompt),
        max_tokens=max_tokens,
        request_timeout_seconds=request_timeout_seconds,
        options=options or {},
        workload=workload,
    )


def deterministic_options(config, options=None):
    options = dict(options or {})
    if "temperature" not in config.request_options:
        options.setdefault("temperature", 0)
    return options


def consistency_options(config, options=None):
    options = dict(options or {})
    settings = config.consistency
    if "temperature" in settings.model_fields_set:
        options["temperature"] = settings.temperature
    if settings.seed is not None:
        options["seed"] = settings.seed
    return deterministic_options(config, options)


COPY_PASSAGES = (
    "At sunrise, Mira opened the garden gate and placed a blue notebook beside the fountain. "
    "A small brown bird landed on the fence while her neighbor carried fresh bread across the square. "
    "By noon, the clouds had cleared, and three children were drawing a map beneath the old oak tree. "
    "Before leaving, she watered the roses, closed the wooden shutters, and left a note for the evening caretaker.",
    "The museum keeper found a brass key inside an empty ceramic bowl. "
    "Outside, a bicycle rested against the stone wall beside a basket of oranges. "
    "Later that afternoon, a visitor returned a borrowed book with a pressed fern between its pages.",
    "On Tuesday, the harbor bell rang just before the first ferry arrived. "
    "An engineer checked the red signal lamp while a baker delivered six warm rolls to the ticket office. "
    "As the rain stopped, a traveler unfolded a green umbrella and walked toward the eastern pier.",
)


def session_prompt(prompt, turn, value):
    return prompt + (f"\nUse this exact bakery name for this session: {value}. Reply with that name only."
                     if turn == 0 else "\nReply with the original session bakery name only.")


def fixed_session_turns(settings, index, context_limit):
    value = f"Session_{index:04d}_fixed"
    history_chars = 0
    for turn, prompt in enumerate(settings.turns):
        chars = len(session_prompt(prompt, turn, value))
        if history_chars + chars + settings.max_tokens + 32 > context_limit:
            return turn
        history_chars += chars + len(value)
    return len(settings.turns)


LABEL_INSTRUCTION = "\nThe box label is K7P4. Reply with the box label only."


# Preserve the context budget independently of Prefix's mutable instruction.
CONTEXT_TEMPLATE_RESERVE = len("\nThe box label is K7P4. Reply with the box label only.")


def label_context(chars, prefix="", *, instruction_chars=CONTEXT_TEMPLATE_RESERVE):
    return (" The box is gray." * (chars // 17 + 1))[: max(0, chars - len(prefix) - instruction_chars)]


def label_prompt(chars, prefix=""):
    return prefix + label_context(chars, prefix, instruction_chars=len(LABEL_INSTRUCTION)) + LABEL_INSTRUCTION



def prefix_admitted(input_chars, max_tokens, context_limit):
    # Filler can use ~3.6 chars/token; reserve extra for the hex nonce and template.
    return (input_chars + 2) // 3 + 20 + max_tokens + 32 <= context_limit


def prefix_requests(config, *, nonce=lambda: uuid.uuid4().hex):
    """Build the ordered controls and complete fixed history sent by Prefix."""
    settings = config.prefix
    shared_nonce = nonce() + "\n"
    prefix = shared_nonce + (" The rock is gray." * (settings.prefix_chars // len(" The rock is gray.") + 1))[: settings.prefix_chars]
    for kind in ("shared", "independent"):
        for index in range(settings.repeats):
            # Unique initial nonces keep warm-cache controls independent across runs and targets.
            rng = random.Random(index)
            matched = f"Control {index:04d}: " + "".join(
                f" The {rng.choice(('tree', 'bird', 'boat', 'rock'))} is "
                f"{rng.choice(('blue', 'gray', 'pink', 'gold'))}."
                for _ in range(len(prefix) // 18 + 1)
            )
            matched = (nonce() + "\n" + matched)[:len(prefix)]
            prompt = label_prompt(len(prefix) + 80, prefix if kind == "shared" else matched)
            prompt += f"\nTrial {index:04d}."
            request = spec(
                prompt,
                f"prefix_{kind}",
                "prefix",
                expected="K7P4", max_tokens=config.max_output_tokens,
                request_timeout_seconds=config.request_timeout_seconds,
                prefix_group=kind,
                shared_prefix_chars=len(prefix),
                order=index,
                cache_state="first unique use is not proof of empty server cache",
            )
            request.options = deterministic_options(config, request.options)
            yield request
    history = []
    for turn in range(settings.history_turns):
        prompt = label_prompt(96)
        messages = [*history, {"role": "user", "content": prompt}]
        request = spec(prompt, "prefix_history", "prefix", expected="K7P4",
                       max_tokens=config.max_output_tokens,
                       request_timeout_seconds=config.request_timeout_seconds, turn=turn, mode="fixed")
        request.messages = messages
        request.input_chars = sum(len(m["content"]) for m in messages)
        request.options = deterministic_options(config, request.options)
        yield request
        history = [*messages, {"role": "assistant", "content": "K7P4"}]


async def prefixes(run, target, client):
    from giraffe.runner import _check_config, _context_rejection, _serving_failure

    config = _check_config(run.config, "prefix")

    async def send(request):
        record = await run.request(target, client, request)
        if record is not None and _context_rejection(record):
            # Undo the serving-health charge for our own prompt-sizing failure.
            if _serving_failure(record, request.scenario):
                run.errors -= 1
            record.check_ids = list(request.check_ids)
            run.unfinished[target.name].add("prefix")
            run.observations[target.name]["prefix_stop"] = "Generated prompt exceeded the server context length."
            return None
        return record

    settings = config.prefix
    plans = {"prefix_shared": settings.repeats, "prefix_independent": settings.repeats,
             "prefix_history": settings.history_turns}
    for scenario, count in plans.items():
        run.plan_condition(target.name, scenario, planned=count)
    try:
        for request in prefix_requests(config):
            history = request.scenario == "prefix_history"
            if not prefix_admitted(request.input_chars, request.max_tokens, config.context_limit):
                run.unfinished[target.name].add("prefix")
                if history:
                    run.observations[target.name]["prefix_history_stop"] = (
                        "Estimated token admission ceiling reached; no history cropped."
                    )
                    break
                run.observations[target.name]["prefix_stop"] = "Estimated token admission ceiling reached."
                return
            if not await send(request):
                if history:
                    break
                return
    finally:
        for scenario in plans:
            run.finish_condition(target.name, scenario)


def session_turn_request(config, settings, mode, index, turn, prompt, history, *,
                         sampled=None, preparation=None, session_id=None,
                         task_type="exact_repeat", workload=None, scheduled_ms=0,
                         check="sessions"):
    """Build the final outgoing turn, including prepared input and prior history."""
    value = f"Session_{index:04d}_{mode}"
    sampled = sampled if sampled is not None else {
        "think_time_seconds": settings.delay_seconds if turn else 0,
        "input_tokens": None, "output_tokens": settings.max_tokens,
    }
    if not workload:
        prompt = session_prompt(prompt, turn, value)
    if preparation is not None:
        prompt = preparation["messages"][0]["content"]
    messages = [*history, {"role": "user", "content": prompt}]
    request = spec(
        prompt, f"session_{mode}_turn{turn}", check,
        max_tokens=sampled["output_tokens"],
        request_timeout_seconds=config.request_timeout_seconds,
        session_id=session_id, task_type=task_type, turn_id=turn, mode=mode,
        history_messages=len(history),
        configured_delay_seconds=sampled["think_time_seconds"],
        sampled_input_tokens=sampled["input_tokens"],
        sampled_output_tokens=sampled["output_tokens"],
        sampling_seed=settings.sampling.seed if settings.sampling else None,
        scheduled_ms=scheduled_ms,
    )
    if preparation is not None:
        request.workload["input_preparation"] = {
            key: value for key, value in preparation.items()
            if key not in {"messages", "request_ids"}
        }
    request.messages = messages
    request.input_chars = sum(len(message["content"]) for message in messages)
    if not workload:
        request.scorer, request.expected = "exact", value
        request.options = deterministic_options(config, request.options)
    return request


def session_history(request, mode, value, output):
    """Append the same assistant history used for the following outgoing turn."""
    answer = final_answer(output)[0] if mode == "live" else value
    return [*request.messages, {"role": "assistant", "content": answer}]


def fixed_session_requests(config, settings, mode, index):
    """Yield fixed session turns with the executor's synthetic assistant history."""
    history = []
    value = f"Session_{index:04d}_{mode}"
    for turn, prompt in enumerate(settings.turns):
        request = session_turn_request(config, settings, mode, index, turn, prompt, history)
        yield request
        history = session_history(request, mode, value, value)


async def execute_conversation(run, target, client, config, settings, mode, index, *,
                               items, prepared_inputs, plan=None, session_id=None,
                               check="sessions", send=None, pause=None):
    """Execute one isolated history; its caller owns user lifetime and admission."""
    history = []
    session_id = session_id or f"{target.name}:{mode}:{index}"
    workload = plan["workload"] if plan else None
    turns = workload.turns[:len(plan["turns"])] if workload else settings.turns
    item = {"id": session_id, "mode": mode, "turns": [], "stop_reason": None,
            "task_type": workload.name if workload else "exact_repeat",
            "planned_turns": len(turns)}
    if plan:
        item["sampled_turns"] = plan["turns"]
    items.append(item)
    value = f"Session_{index:04d}_{mode}"
    item["seeded_value"] = value
    previous_completed_ms = None

    def finalize_pause(record):
        item["turns"].append(record.id)
        item["completed_turns"] = len(item["turns"])
        record.workload["actual_pause_seconds"] = (
            max(0, (record.dispatch_ms - previous_completed_ms) / 1000)
            if previous_completed_ms is not None and record.dispatch_ms is not None else None)

    for turn, prompt in enumerate(turns):
        sampled = plan["turns"][turn] if plan else {
            "think_time_seconds": settings.delay_seconds if turn else 0,
            "input_tokens": None, "output_tokens": settings.max_tokens}
        budget = sampled["output_tokens"]
        delay = sampled["think_time_seconds"]
        due = clock.monotonic() + delay
        if not run.allowed(target.name):
            item["stop_reason"] = run.reason or "target request budget reached"
            run.session_stop_codes[session_id] = "run_limit"
            run.unfinished[target.name].add(check)
            break
        if pause is not None:
            if not await pause(delay):
                item["stop_reason"] = "measurement window closed during turn pause"
                run.session_stop_codes[session_id] = "measurement_window_closed"
                break
        else:
            await asyncio.sleep(
                max(0, min(due - clock.monotonic(), run.deadline - clock.monotonic()))
            )
        if not run.allowed(target.name):
            item["stop_reason"] = run.reason or "request budget reached during turn pause"
            run.session_stop_codes[session_id] = "run_limit"
            run.unfinished[target.name].add(check)
            break
        preparation = None
        if sampled["input_tokens"] is not None:
            prepared_prompt = prompt if workload else session_prompt(prompt, turn, value)
            preparation = prepared_inputs[(prepared_prompt, sampled["input_tokens"])]
            if preparation["status"] != "calibrated" or preparation.get("reason_code") == "minimum_prompt_length":
                item["stop_reason"] = preparation.get("reason") or "requested input length could not be prepared"
                run.session_stop_codes[session_id] = "input_not_prepared"
                run.unfinished[target.name].add(check)
                break
        request = session_turn_request(
            config, settings, mode, index, turn, prompt, history,
            sampled=sampled, preparation=preparation, session_id=session_id,
            task_type=item["task_type"], workload=workload,
            scheduled_ms=(due - run.start) * 1000, check=check,
        )
        if request.input_chars + budget + 32 > config.context_limit:
            item["stop_reason"] = (
                "history admission ceiling reached; required history not cropped"
            )
            run.session_stop_codes[session_id] = "history_over_context"
            run.unfinished[target.name].add(check)
            break
        record = (await send(request, finalize_pause) if send is not None else
                  await run.request(target, client, request, finalize_record=finalize_pause))
        if record is None:
            item["stop_reason"] = run.reason or "request budget reached"
            run.session_stop_codes[session_id] = "run_limit"
            run.unfinished[target.name].add(check)
            break
        previous_completed_ms = record.completed_ms
        if reasoning_budget(record):
            item["stop_reason"] = "reasoning exhausted the output budget before an answer; session recall unverified"
            run.session_stop_codes[session_id] = "reasoning_budget_exhausted"
            run.unfinished[target.name].add(check)
            break
        if (
            not record.valid
            or record.status != "completed"
            or (not workload and (record.finish_reason == "length" or record.score is not True))
            or (check == "multi_user" and record.finish_reason == "length")
            or record.score is False
        ):
            item["stop_reason"] = (
                "failed task/transport, cancelled or truncated turn; stopped without substitute answer"
            )
            run.session_stop_codes[session_id] = "turn_failed"
            run.unfinished[target.name].add(check)
            break
        if (
            record.input_tokens is not None
            and record.input_tokens + budget > config.context_limit
        ):
            item["stop_reason"] = "observed context budget reached"
            run.session_stop_codes[session_id] = "context_budget_reached"
            run.unfinished[target.name].add(check)
            break
        history = session_history(request, mode, value, record.output)
    item["completed_turns"] = len(item["turns"])
    return item


async def sessions(run, target, client):
    from giraffe.runner import _check_config

    config = _check_config(run.config, "sessions")
    settings = config.sessions
    mixed = settings.profile == "performance"
    from .session_sampling import prepare_session_input, session_plan

    plans = session_plan(settings) if mixed or settings.sampling else []
    recall_plans = {(plan["mode"], plan["index"]): plan for plan in plans} if not mixed else {}
    prepared_inputs = {}
    observation = {
        "failure_policy": settings.failure_policy,
        "sessions": [],
        "history_admission": "Conservative characters plus output/template reserve; actual tokens reported separately. Never crop required history.",
        "live_baseline": "Live generated inputs can differ; compare measured shape/hash evidence, not presumed identical histories.",
        "kind": settings.profile,
        "planned_sessions": settings.sessions * len(settings.modes),
        "planned_turns": sum(len(plan["turns"]) for plan in plans) if mixed else
            settings.sessions * len(settings.modes) * len(settings.turns),
        "configured_concurrency": settings.concurrency,
        "sampling": settings.sampling.model_dump(mode="json") if settings.sampling else None,
        "input_target_scope": "New user message content only; excludes prior history and chat formatting. Local tokenizer counts can differ from server usage.",
    }
    run.observations[target.name]["sessions"] = observation

    async def session(mode, index, plan=None):
        return await execute_conversation(run, target, client, config, settings, mode, index,
            items=observation["sessions"], prepared_inputs=prepared_inputs, plan=plan)

    for mode in settings.modes:
        planned = sum(len(plan["turns"]) for plan in plans) if mixed else settings.sessions * len(settings.turns)
        run.plan_condition(target.name, f"session_{mode}_turn0", planned=planned)
    try:
        if mixed:
            # All new user messages are known before traffic. Size them once so
            # tokenizer startup does not distort the requested inter-turn pauses.
            for plan in plans:
                for prompt, sampled in zip(plan["workload"].turns, plan["turns"]):
                    if not run.allowed(target.name):
                        return
                    tokens = sampled["input_tokens"]
                    key = (prompt, tokens)
                    if tokens is not None and key not in prepared_inputs:
                        prepared_inputs[key] = await prepare_session_input(run, target, prompt, tokens)
            pending = asyncio.Queue()
            for index, plan in enumerate(plans):
                pending.put_nowait((index, plan))

            async def worker():
                while not pending.empty():
                    index, plan = pending.get_nowait()
                    await session("live", index, plan)

            await asyncio.gather(*(worker() for _ in range(min(settings.concurrency, settings.sessions))))
            return

        for mode in settings.modes:
            next_index = 0

            async def worker():
                nonlocal next_index
                while next_index < settings.sessions:
                    index = next_index
                    next_index += 1
                    await session(mode, index, recall_plans.get((mode, index)))

            await asyncio.gather(*(worker() for _ in range(min(settings.concurrency, settings.sessions))))
    finally:
        for item in observation["sessions"]:
            item["completed_turns"] = len(item["turns"])
            if item["completed_turns"] < item["planned_turns"] and not item["stop_reason"]:
                item["stop_reason"] = run.reason or "session interrupted before all planned turns completed"
                run.session_stop_codes[item["id"]] = "interrupted"
                run.unfinished[target.name].add("sessions")
        for mode in settings.modes:
            skipped = any(item["mode"] == mode and item["stop_reason"] and
                          len(item["turns"]) < item["planned_turns"] for item in observation["sessions"])
            run.finish_condition(target.name, f"session_{mode}_turn0",
                reason="dependent turns skipped" if skipped else None)


def consistency_output_cap(config):
    options = config.test_options.get("consistency")
    if options is not None and options.max_output_tokens is not None:
        return config.max_output_tokens
    return min(192, config.max_output_tokens)


def consistency_requests(config):
    """Build each Answer consistency base request before per-level repetition."""
    settings = config.consistency
    for shape in settings.shapes:
        for prompt_index in range(settings.prompts_per_shape):
            answer = COPY_PASSAGES[prompt_index % len(COPY_PASSAGES)]
            if prompt_index >= len(COPY_PASSAGES):
                answer += f" The parcel tag reads R{prompt_index:04d}."
            context = ""
            if shape == "long":
                context = label_context(max(64, (config.context_limit - 256) * 2))
                context += "\nThe background above is context only.\n"
            prompt = context + f"Copy the following text exactly, with no extra text:\n{answer}"
            base = spec(prompt, "consistency", "consistency", expected=answer,
                        max_tokens=consistency_output_cap(config),
                        request_timeout_seconds=config.request_timeout_seconds,
                        options=consistency_options(config))
            yield shape, prompt_index, base


async def consistency(run, target, client, fixtures):
    from giraffe.runner import _check_config

    config = _check_config(run.config, "consistency")
    settings = config.consistency
    if settings.logprobs is not None:
        from giraffe.logprob_workload import run_logprob_consistency
        await run_logprob_consistency(run, target, client, fixtures)
        return
    levels = list(dict.fromkeys([1, *settings.levels]))
    for shape in settings.shapes:
        for level in levels:
            run.plan_condition(target.name, f"consistency_c{level}_{shape}",
                planned=settings.prompts_per_shape * sample_count(settings.repetitions, level))
    try:
        for shape, prompt_index, base in consistency_requests(config):
            for level in dict.fromkeys([1, *settings.levels]):
                base.scenario = f"consistency_c{level}_{shape}_p{prompt_index}"
                base.check_ids = ["consistency"]
                base.workload = {"level": level, "input_bucket": shape, "prompt_index": prompt_index,
                                 "equality": settings.equality, "temperature": (config.request_options | base.options).get("temperature"),
                                 "seed": settings.seed, "option_support": "requested; runtime enforcement unverified"}
                await refill(run, target, client, [base], sample_count(settings.repetitions, level), level, condition_plan=False)
    finally:
        for shape in settings.shapes:
            for level in levels:
                run.finish_condition(target.name, f"consistency_c{level}_{shape}")


TOOL = default_tool_fixture().tools[0]


def tool_request(config, fixture, mode, *, forced=False):
    """Build the tool request sent in one selected mode."""
    custom = bool(config.tool_checks and config.tool_checks.fixtures)
    selection = "forced diagnostic" if forced else "contract" if fixture.choice else "automatic"
    prefix = f"tools_{fixture.fixture_id}" if custom else "tools"
    choice_mode = "forced" if forced else fixture.choice.mode if fixture.choice else "auto"
    scenario = f"{prefix}_{choice_mode}_{mode}"
    messages = [message.model_dump() for message in fixture.messages]
    request = RequestSpec(
        fixture_id=f"{scenario}.v1", scenario=scenario, check_ids=["tools"],
        messages=messages, scorer="tool", stream=mode == "stream",
        input_chars=sum(len(message["content"]) for message in messages),
        max_tokens=config.max_output_tokens,
        request_timeout_seconds=config.request_timeout_seconds,
        options={**fixture.options, "tools": fixture.tools,
                 **({} if fixture.choice else {
                     "tool_choice": {"type": "function", "function": {
                         "name": fixture.expected_calls[0].name}} if forced else "auto"})},
        tool_expectation=ToolExpectation(
            tools=fixture.tools, expected_calls=fixture.expected_calls,
            expected_content=fixture.expected_content, choice=fixture.choice),
        workload={"selection": selection, "capability": "required when selected",
                  "tool_fixture_id": fixture.fixture_id, "mode": mode},
    )
    request.options = deterministic_options(config, request.options)
    return request


async def tools(run, target, client):
    from giraffe.runner import _check_config

    config = _check_config(run.config, "tools")
    fixtures = resolved_tool_fixtures(config)
    modes = resolved_tool_modes(config)
    from giraffe.tool_conversations import run_conversation
    for fixture in config.tool_checks.conversations if config.tool_checks else []:
        for mode in modes:
            await run_conversation(run, target, client, fixture, mode)
    for forced in [False, True] if config.forced_tool_diagnostic else [False]:
        for fixture in fixtures:
            if forced and fixture.choice:
                continue
            for mode in modes:
                if not run.allowed(target.name):
                    run.unfinished[target.name].add("tools")
                    return
                request = tool_request(config, fixture, mode, forced=forced)
                scenario = request.scenario
                run.start_condition(target.name, scenario, request.workload, planned=1)
                reason = None
                try:
                    await run.request(target, client, request)
                finally:
                    run.finish_condition(target.name, scenario, request.workload, reason=reason)


async def execute(run, target, client, fixtures, *, defer_attribution=False, defer_policy=False, defer_access=False):
    from giraffe.load_test import execute as load_test
    from giraffe.multi_user import execute as multi_user
    from giraffe.gateway_access import execute as gateway_access
    from giraffe.gateway_policy import execute as gateway_policy
    from giraffe.gateway_attribution import execute as gateway_attribution
    for field, callback in (
        ("prefix", prefixes),
        ("load_test", load_test),
        ("multi_user", multi_user),
        ("sessions", sessions),
        ("consistency", consistency),
        ("tool_calling", tools),
        ("gateway_access", gateway_access),
        ("gateway_policy", gateway_policy),
        ("gateway_attribution", gateway_attribution),
    ):
        if (defer_attribution and field == "gateway_attribution" or defer_policy and field == "gateway_policy"
                or defer_access and field == "gateway_access"):
            continue
        selected = WORKLOAD_CHECKS[field].intersection(run.config.checks)
        if selected and (getattr(run.config, field) or field in {"gateway_access", "gateway_attribution"}):
            run.emit("scenario_started", target.name, field)
            if field not in {"load_test", "multi_user", "gateway_access", "gateway_attribution",
                             "gateway_policy"} and not run.allowed(target.name):
                run.unfinished[target.name].update(selected)
                continue
            if field == "consistency":
                await callback(run, target, client, fixtures)
            else:
                await callback(run, target, client)
            run.finish_checks(target.name, selected)
            run.emit("scenario_finished", target.name, field)


def logprob_fail_causes(probability):
    """Which comparison_status / summarize_logprobs rules failed the probability conditions, in rule order."""
    rows = [row for row in probability["conditions"] + probability["cross_conditions"] if row["status"] == "fail"]
    found = {
        "token_divergence": probability["strict"] and any(row["token_divergences"] for row in rows),
        "delta_exceeds_tolerance": probability["strict"] and any(
            row["max_absolute_delta"] is not None and row["max_absolute_delta"] > (probability["tolerance"] or 0)
            for row in rows),
        # summarize_logprobs: required support and an evidence status of missing or rejected.
        "logprobs_missing": probability["support"] == "required" and any(
            outcome["status"] in {"missing", "rejected"} for row in rows for outcome in row.get("evidence_outcomes", [])),
    }
    return [cause for cause, hit in found.items() if hit]


def logprob_coverage_gaps(probability, records, min_samples):
    """The closed labels (A10) of summarize_logprobs' ``coverage_reasons`` branches, in branch order."""
    from giraffe.logprob_workload import MIN_COMPARED_POSITIONS
    streamed = {r.id for r in records if r.stream}
    gaps = []
    for row in probability["conditions"]:
        # The output-budget, sample-count and compared-positions branches of summarize_logprobs.
        if any(outcome["finish_reason"] == "length" for outcome in row["evidence_outcomes"]):
            gaps.append("output_budget_exhausted")
        if row["level"] > 1 and row["usable_samples"] < min_samples:
            gaps.append("overlap_not_evidenced" if streamed & set(row["request_ids"]) else "streaming_off")
        if row["compared_positions"] < MIN_COMPARED_POSITIONS:
            gaps.append("too_few_positions")
    return list(dict.fromkeys(gaps))


def tool_failed_components(records, conversations):
    """The failed ToolEvaluation components, request errors and conversations behind a tools fail."""
    found = {name for record in records if record.tool_evaluation for name in TOOL_COMPONENTS
             if getattr(record.tool_evaluation, name) is not None
             and getattr(record.tool_evaluation, name).status == "fail"}
    if any(request_outcome(record) in REQUEST_OUTCOME_ERRORS for record in records):
        found.add("request_error")
    if conversations:
        found.add("conversation")
    return [name for name in (*TOOL_COMPONENTS, "request_error", "conversation") if name in found]


def results(run, target, stats, violations, missing_timing, *, saturated=False):
    from .timing import configured_metrics, qualified_violations, run_quality

    config = run.config
    result = []
    selected = set(config.checks) - set(CORE_CHECKS)
    for check in CHECK_NAMES:
        if check == "gateway_access" and check in selected:
            from giraffe.gateway_access import result as access_result
            result.append(access_result(run, target))
            continue
        if check == "gateway_policy" and check in selected:
            from giraffe.gateway_policy import result as policy_result
            result.append(policy_result(run, target))
            continue
        if check == "gateway_attribution":
            if check in selected or config.gateway_attribution is not None or target.gateway is not None:
                from giraffe.gateway_attribution import result as gateway_result
                result.append(gateway_result(run, target))
            continue
        if check == "multi_user" and check in selected:
            from giraffe.multi_user import result as user_result
            result_value = user_result(run, target)
            result.append(result_value)
            continue
        if check not in selected:
            continue
        from giraffe.runner import _check_config
        config = _check_config(run.config, check)
        records = [r for r in run.records if r.target == target.name and check in r.check_ids]
        metrics = stats(records)
        quality = run_quality(run, records, target.name, configured_metrics(config.limits, check))
        saturated = quality["status"] == "client_delayed"
        metrics["timing_quality"] = quality
        status, why = "pass", []
        summary = "Bounded workload observed; untested combinations remain unverified."
        minimum = config.limits.min_samples
        groups = {}
        for scenario in dict.fromkeys(r.scenario for r in records):
            items = [r for r in records if r.scenario == scenario and r.workload.get("phase") != "priming"]
            if not items:
                continue
            entry = stats(items)
            entry["achieved_overlap"] = max((r.workload.get("observed_overlap", 0) for r in items), default=0)
            entry["workload"] = items[0].workload
            if check == "prefix":
                entry["cache_observations"] = [{
                    "request_id": r.id, "input_tokens": r.input_tokens,
                    "cached_tokens": r.cached_prompt_tokens, "source": r.cache_source,
                    "reuse": "reported" if r.cached_prompt_tokens is not None else "unverified",
                } for r in items]
            if check == "consistency":
                hashes = Counter(
                    r.answer_hash
                    for r in items
                    if r.valid and r.status == "completed" and r.finish_reason != "length"
                    and final_answer(r.output)[0].strip() and r.answer_hash
                )
                entry.update(
                    distinct_answer_hashes=dict(hashes),
                    agreement_rate=max(hashes.values()) / sum(hashes.values()) if hashes else None,
                    equality=config.consistency.equality,
                    correctness=entry["correct"] / entry["scored"] if entry["scored"] else None,
                    expected_samples=(config.consistency.repetitions * corpus_width(config.consistency)
                                      if config.consistency.logprobs else
                                      sample_count(config.consistency.repetitions, items[0].workload["level"])),
                    interpretation="Run-to-run repeatability within this level.",
                )
                if len(hashes) > 1 and config.consistency.strict:
                    status, summary, why = (
                        "fail",
                        "Configured strict consistency violated; correctness is reported independently.",
                        [rc.reason("strict_consistency_violated", scope="within_level", distinct_answers=len(hashes),
                                   level=items[0].workload.get("level"), agreement_rate=entry["agreement_rate"],
                                   scenario=scenario)],
                    )
                if len(hashes) > 1 and not config.consistency.strict and status == "pass":
                    status, summary, why = (
                        "inconclusive", "Answer variation observed; enable strict to enforce.",
                        [rc.reason("answer_variation_not_enforced", scope="within_level", distinct_answers=len(hashes),
                                   level=items[0].workload.get("level"), agreement_rate=entry["agreement_rate"])])
                if (
                    len(items) < entry["expected_samples"]
                    or sum(hashes.values()) < minimum
                    or sum(r.valid and r.status == "completed" and r.finish_reason != "length"
                           and r.workload.get("load_qualified", False) for r in items) < minimum
                ):
                    if status != "fail":
                        status, summary, why = (
                            "inconclusive",
                            "Repetition/load coverage lacks sufficient samples or server-evidenced overlap (overlapping streamed output).",
                            [rc.reason("repetition_coverage_insufficient", issued=len(items),
                                       expected=entry["expected_samples"], answers=sum(hashes.values()),
                                       qualified=sum(r.valid and r.status == "completed" and r.finish_reason != "length"
                                                     and r.workload.get("load_qualified", False) for r in items),
                                       required=minimum)],
                        )
            groups[scenario] = entry
        metrics["buckets"] = groups
        if check == "prefix":
            shared = [r for r in records if r.scenario == "prefix_shared"]
            independent = [r for r in records if r.scenario == "prefix_independent"]
            first, repeat = stats(shared[:1]), stats(shared[1:])
            observed = [r for r in shared[1:] if (r.valid and r.status == "completed" or reasoning_budget(r))
                        and r.cached_prompt_tokens is not None and r.input_tokens]
            def reused(r):
                prefix_fraction = r.workload.get("shared_prefix_chars", 0) / max(1, r.input_chars)
                threshold = max(1, int((r.input_tokens or 0) * prefix_fraction * .5) // 16 * 16)
                return bool(r.input_tokens and prefix_fraction and r.cached_prompt_tokens is not None
                            and r.cached_prompt_tokens >= threshold)

            verified = [r for r in observed if reused(r)]
            controls = [r for r in independent if (r.valid and r.status == "completed" or reasoning_budget(r))
                        and r.cached_prompt_tokens is not None and r.input_tokens]
            misses = len(observed) - len(verified)
            metrics["cache_reuse_samples"] = len(verified)
            metrics["cache_repeat_misses"] = {"misses": misses, "observed": len(observed),
                                              "planned": config.prefix.repeats - 1}
            metrics["cache_controls_discriminative"] = bool(controls) and not any(reused(r) for r in controls)
            counts = f"{misses} of {len(observed)} repeat misses."
            if any(reused(r) for r in controls):
                status, summary, why = (
                    "inconclusive", "cache reporting not discriminative: independent controls also report reuse; " + counts,
                    [rc.reason("cache_reporting_not_discriminative", misses=misses, observed=len(observed))])
            elif len(controls) < minimum or len(controls) != config.prefix.repeats:
                status, summary, why = (
                    "inconclusive", "cache reuse unverified: missing independent-control cache evidence; " + counts,
                    # ``required``: the controls the branch demands (every planned one, and at least ``minimum``).
                    [rc.reason("cache_evidence_missing", side="controls", controls=len(controls),
                               required=max(minimum, config.prefix.repeats), misses=misses, observed=len(observed))])
            elif misses > (config.prefix.repeats - 1) / 2:
                prefix_tokens = [r.input_tokens * r.workload.get("shared_prefix_chars", 0) / max(1, r.input_chars)
                                 for r in observed]
                if prefix_tokens and max(prefix_tokens) < 512:
                    status, summary, why = (
                        "inconclusive",
                        "Prefix is estimated below 512 tokens; cache misses do not establish failed reuse; " + counts,
                        [rc.reason("prefix_below_cache_block", max_prefix_tokens=float(max(prefix_tokens)),
                                   misses=misses, observed=len(observed))])
                else:
                    # Built without ``required``, the check turns this fail into inconclusive.
                    status, summary, why = (
                        "fail", "no prefix reuse observed on a majority of repeats; " + counts,
                        [rc.reason("prefix_reuse_not_observed", misses=misses, observed=len(observed),
                                   planned=config.prefix.repeats - 1)])
            elif len(observed) < config.prefix.repeats - 1:
                status, summary, why = (
                    "inconclusive", "cache reuse unverified: missing repeated cache/token evidence; " + counts,
                    [rc.reason("cache_evidence_missing", side="repeats", misses=misses, observed=len(observed))])
            elif len(verified) < minimum:
                status, summary, why = (
                    "inconclusive", "cache reuse unverified: insufficient repeats with substantial reuse; " + counts,
                    [rc.reason("insufficient_cache_reuse", verified=len(verified), required=minimum)])
            else:
                summary = "Prefix reuse observed with discriminative independent controls; " + counts
            metrics["first_repeat"] = {
                "shared_first": first,
                "shared_repeats": repeat,
                "independent_controls": stats(independent),
                "repeat_to_first_first_output_ratio": (
                    repeat["first_output_p50_ms"] / first["first_output_p50_ms"]
                    if repeat["first_output_p50_ms"] is not None
                    and first["first_output_p50_ms"] else None
                ),
                "interpretation": "First observed use is not proof of an empty cache; timing alone does not establish reuse.",
            }
        if check == "sessions":
            metrics["sessions"] = run.observations[target.name].get("sessions")
            from .session_metrics import performance

            metrics["conversation_performance"] = performance(metrics["sessions"], records, stats)
            if not metrics["sessions"] or any(
                s["stop_reason"] for s in metrics["sessions"]["sessions"]
            ):
                stopped = [s for s in (metrics["sessions"] or {}).get("sessions", []) if s["stop_reason"]]
                status, summary, why = (
                    "inconclusive",
                    "Sessions stopped at a failure or budget; complete conversation coverage not established.",
                    [rc.reason("sessions_stopped_early", session_stops=list(dict.fromkeys(
                        run.session_stop_codes.get(s["id"]) for s in stopped)) if metrics["sessions"] else ["not_started"],
                        sessions_stopped=len(stopped))],
                )
            completed_sessions = {mode: sum(s["mode"] == mode and not s["stop_reason"]
                and s["completed_turns"] == s["planned_turns"]
                for s in (metrics["sessions"] or {}).get("sessions", []))
                for mode in config.sessions.modes}
            metrics["completed_sessions_per_mode"] = completed_sessions
            if any(count < minimum for count in completed_sessions.values()) and status != "fail":
                short = next(mode for mode, count in completed_sessions.items() if count < minimum)
                status, summary, why = ("inconclusive", "Insufficient completed independent sessions per mode.", [
                    rc.reason("too_few_samples", mode=short, completed=completed_sessions[short], required=minimum)])
            metrics["configured_session_concurrency"] = config.sessions.concurrency
            delays = scheduling_delay_windows(run)
            metrics["evidenced_session_overlap"] = max((evidenced_overlap(r, [other for other in records
                if other is r or other.workload.get("session_id") != r.workload.get("session_id")], delays)
                for r in records), default=0)
            metrics["conversation_performance"]["evidenced_overlap"] = metrics["evidenced_session_overlap"]
            if status != "fail" and (config.sessions.concurrency < 2 or metrics["evidenced_session_overlap"] < 2):
                status, summary, why = "inconclusive", (
                    "Conversations were not observed concurrently: "
                    + ("session concurrency is below two." if config.sessions.concurrency < 2 else
                       "no session turn's output overlapped another conversation's output; "
                       + (NEEDS_STREAM if not any(r.stream for r in records) else "client overlap alone does not show server concurrency") + ".")), [
                    rc.reason("session_concurrency_below_two", concurrency=config.sessions.concurrency)
                    if config.sessions.concurrency < 2 else
                    rc.reason("missing_concurrent_answers", stream=any(r.stream for r in records),
                              configured_concurrency=config.sessions.concurrency,
                              evidenced_overlap=metrics["evidenced_session_overlap"])]
        if check == "tools":
            auto = [r for r in records if r.workload.get("selection") in {"automatic", "contract"}]
            expected_cases = {(fixture.fixture_id, mode)
                              for fixture in resolved_tool_fixtures(config)
                              for mode in resolved_tool_modes(config)}
            conversations = run.observations[target.name].get("tool_conversations", [])
            expected_cases.update((fixture.fixture_id, mode)
                                  for fixture in (config.tool_checks.conversations if config.tool_checks else [])
                                  for mode in resolved_tool_modes(config))
            observed_cases = [(r.workload.get("tool_fixture_id"), r.workload.get("mode"))
                              for r in auto]
            observed_cases += [(session["fixture_id"], session["mode"]) for session in conversations
                               if session["status"] in {"pass", "fail"}]
            metrics["conversations"] = conversations
            complete_coverage = (len(observed_cases) == len(expected_cases)
                                 and set(observed_cases) == expected_cases)
            metrics["forced_diagnostic"] = [
                {"request_id": r.id, "status": r.status, "score": r.score,
                 "reason": r.error or r.score_message}
                for r in records if r.workload.get("selection") == "forced diagnostic"
            ]
            metrics["outcomes"] = [
                {"request_id": r.id, "fixture_id": r.workload.get("tool_fixture_id"),
                 "mode": r.workload.get("mode"), "selection": r.workload.get("selection"),
                 "score": r.score,
                 **(r.tool_evaluation.model_dump() if r.tool_evaluation else {})}
                for r in records
            ]
            metrics["parity"] = {
                "status": "not_established", "basis": "independent_generations",
                "reason": "Each mode is checked against its fixture. Independent generations "
                          "can differ; these outcomes do not establish parser loss or exact parity.",
            }
            metrics["missing_cases"] = [
                {"fixture_id": fixture_id, "mode": mode}
                for fixture_id, mode in sorted(expected_cases - set(observed_cases))
            ]
            metrics["capability_support"] = (
                "observed for configured fixtures"
                if complete_coverage and all(r.score is True for r in auto)
                and all(session["status"] == "pass" for session in conversations)
                else "rejected or unverified; see request outcomes"
            )
            if any(not is_discovery_rejection(r) and
                   (r.score is False or request_outcome(r) in REQUEST_OUTCOME_ERRORS) for r in auto) or any(
                       session["status"] == "fail" for session in conversations):
                failing = [r for r in auto if not is_discovery_rejection(r)
                           and (r.score is False or request_outcome(r) in REQUEST_OUTCOME_ERRORS)]
                failed_conversations = [session for session in conversations if session["status"] == "fail"]
                failed_components = tool_failed_components(failing, failed_conversations)
                failed_cases = list(dict.fromkeys(
                    [f"{r.workload.get('tool_fixture_id')}/{r.workload.get('mode')}" for r in failing]
                    + [f"{session['fixture_id']}/{session['mode']}" for session in failed_conversations]))
                # ``conversation_reasons`` is optional (A11): given only when a conversation names one.
                conversation_reasons = list(dict.fromkeys(session["reason"] for session in failed_conversations))
                status, summary, why = (
                    "fail",
                    "Required tool fixture failed; declared choice, text and calls must pass. "
                    "No tools were executed.",
                    [rc.reason("tool_fixture_failed", failed_components=failed_components, count=len(failed_cases),
                               conversation_reasons=conversation_reasons)
                     if conversation_reasons else
                     rc.reason("tool_fixture_failed", failed_components=failed_components, count=len(failed_cases))],
                )
            elif any(r.score is None for r in auto) or any(session["status"] == "inconclusive" for session in conversations):
                # A refused turn is persisted as "budget_exhausted" for any refusal; the reason states run_refused.
                conversation_reasons = list(dict.fromkeys(
                    "run_refused" if session["reason"] == "budget_exhausted" else session["reason"]
                    for session in conversations if session["status"] == "inconclusive"))
                status, summary, why = (
                    "inconclusive", "Tool fixture evaluation could not establish correctness. See component outcomes.",
                    [rc.reason("tool_evaluation_unverified", conversation_reasons=conversation_reasons)
                     if conversation_reasons else rc.reason("tool_evaluation_unverified")])
            elif not complete_coverage:
                status, summary, why = (
                    "inconclusive",
                    "Tool fixture coverage unfinished. Legacy forced selection is separate diagnostic evidence.",
                    [rc.reason("tool_coverage_incomplete", count=len(metrics["missing_cases"]))],
                )
        assessed = (
            records
            if check != "tools"
            else [r for r in records if r.workload.get("selection") in {"automatic", "contract", "conversation"}
                  and not is_discovery_rejection(r)]
        )
        if check == "consistency" and not config.consistency.logprobs:
            comparisons = []
            for name, entry in groups.items():
                identity = entry["workload"]
                baseline = next((v for v in groups.values() if v["workload"].get("level") == 1
                    and v["workload"].get("input_bucket") == identity.get("input_bucket")
                    and v["workload"].get("prompt_index") == identity.get("prompt_index")), None)
                hashes = entry["distinct_answer_hashes"]
                control_hashes = baseline["distinct_answer_hashes"] if baseline else {}
                modal = max(control_hashes, key=control_hashes.get) if control_hashes else None
                agreement = hashes.get(modal, 0) / sum(hashes.values()) if hashes and modal else None
                entry["level1_agreement_rate"] = agreement
                comparisons.append({"scenario": name, "level": identity["level"],
                                    "level1_modal_hash": modal, "agreement_rate": agreement})
                if identity["level"] != 1 and agreement is not None and agreement < 1:
                    if config.consistency.strict:
                        status, summary, why = (
                            "fail", "Strict cross-level answer consistency violated against level-1 modal answer.",
                            [rc.reason("strict_consistency_violated", scope="cross_level", level=identity["level"],
                                       agreement_rate=agreement, scenario=name)])
                    elif status == "pass":
                        status, summary, why = (
                            "inconclusive", "Cross-level answer variation observed; enable strict to enforce.",
                            [rc.reason("answer_variation_not_enforced", scope="cross_level", level=identity["level"],
                                       agreement_rate=agreement)])
                if agreement is None and status != "fail":
                    status, summary, why = (
                        "inconclusive", "Missing comparable level-1 answer baseline.",
                        [rc.reason("cross_level_comparison_unavailable", level=identity["level"], scenario=name,
                                   baseline_found=baseline is not None)])
            metrics["cross_level"] = comparisons
        if check == "consistency" and config.consistency.logprobs:
            from giraffe.logprob_workload import summarize_logprobs
            metrics["logprobs"] = summarize_logprobs(records, config.consistency, min_samples=minimum)
            probability_status = metrics["logprobs"]["status"]
            reasons = list(dict.fromkeys(reason for row in metrics["logprobs"]["conditions"] for reason in row["coverage_reasons"]))
            gaps = logprob_coverage_gaps(metrics["logprobs"], records, minimum)
            if probability_status == "fail" or (probability_status == "inconclusive" and status == "pass"):
                status, summary, why = (
                    probability_status,
                    "Token probability consistency or capability expectation is not satisfied; see independent probability outcomes.",
                    [rc.reason("logprob_consistency_failed", fail_causes=logprob_fail_causes(metrics["logprobs"]))
                     if probability_status == "fail" else
                     rc.reason("logprob_comparison_incomplete", coverage_gaps=gaps) if gaps else
                     rc.reason("logprob_comparison_incomplete")])
            elif status == "pass":
                summary = "Token probability comparison completed (" + probability_status + "); answer correctness is separate."
            if probability_status == "inconclusive" and status != "fail" and reasons:
                summary += " " + " ".join(reason[:1].upper() + reason[1:].rstrip(".") + "." for reason in reasons)
        assessed_stats = stats(assessed)
        from giraffe.runner import _context_rejection
        prefix_rejected = [r for r in assessed if check == "prefix" and _context_rejection(r)]
        prefix_rejected_ids = {r.id for r in prefix_rejected}
        if check == "prefix":
            metrics["context_rejections"] = len(prefix_rejected)
        budget_records = [r for r in assessed if check in {"prefix", "sessions", "tools"}
                          and request_outcome(r) == "budget_exhausted"]
        if check in {"prefix", "sessions", "tools"}:
            metrics["reasoning_budget_unscored"] = len(budget_records)
        successful = assessed_stats["completed"] + (len(budget_records) if check == "prefix" else 0)
        if check != "tools" and successful < minimum and status != "fail":
            status, summary, why = ("inconclusive", "Too few successful samples for workload acceptance.",
                                    [rc.reason("too_few_samples", completed=successful, required=minimum)])
        errors = stats([r for r in assessed if not (
            (check == "consistency" and r.logprob_evidence and
             r.logprob_evidence.status == "rejected" and config.consistency.logprobs and
             config.consistency.logprobs.support == "discover")
            or (r.tool_conversation and r.tool_conversation["status"] == "inconclusive")
            or r.id in prefix_rejected_ids
        )])["error_rate"]
        if budget_records or prefix_rejected:
            metrics["failed"] -= stats(budget_records + prefix_rejected)["failed"]
            metrics["error_rate"] = errors
        cap_violations = [
            r.id
            for r in assessed
            if r.completion_tokens is not None and r.completion_tokens > r.requested_max_tokens
        ]
        metrics["output_cap_violations"] = cap_violations
        if check in {"consistency"}:
            metrics["correctness_observed"] = (assessed_stats["correct"] / assessed_stats["scored"]
                                                if assessed_stats["scored"] else None)
        if (
            cap_violations
            or (check not in {"consistency"} and any(r.score is False for r in assessed))
            or (errors is not None and errors > config.limits.max_error_rate)
        ):
            failed_tasks = sum(r.score is False for r in assessed) if check not in {"consistency"} else 0
            violated = [name for name, hit in (
                ("output_cap", bool(cap_violations)), ("task_check", failed_tasks > 0),
                ("error_rate", errors is not None and errors > config.limits.max_error_rate)) if hit]
            status, summary, why = (
                "fail",
                "Workload task checks or request errors violated configured limits; variation and telemetry are assessed separately.",
                [rc.reason("workload_limits_violated", violated=violated, cap_violations=len(cap_violations),
                           failed_tasks=failed_tasks, error_rate=errors, max_error_rate=config.limits.max_error_rate)
                 if errors is not None else
                 rc.reason("workload_limits_violated", violated=violated, cap_violations=len(cap_violations),
                           failed_tasks=failed_tasks, max_error_rate=config.limits.max_error_rate)],
            )
        timing = violations(assessed, config.limits)
        missing = missing_timing(assessed, config.limits) if assessed else []
        if missing:
            metrics["missing_timing_metrics"] = missing
            if check != "tools" and status != "fail":
                status, summary, why = (
                    "inconclusive",
                    "Configured workload timing limits cannot be checked with available measurements.",
                    [rc.reason("missing_timing", missing_metrics=missing)],
                )
        if timing:
            metrics["timing_violations"] = timing
            qualified = qualified_violations(assessed, config.limits, quality)
            if qualified:
                metrics["qualified_timing_violations"] = qualified
                status, summary, why = (
                    "fail", "Workload exceeded configured timing limits without overlapping client scheduling delay.",
                    [rc.reason("timing_limit_exceeded", violations=len(qualified), qualified=True)])
            elif saturated and status != "fail":
                status, summary, why = (
                    "inconclusive",
                    "Client scheduling delay prevents attributing timing violations to the endpoint.",
                    [rc.reason("client_delayed", violations=len(timing))],
                )
            elif not saturated:
                status, summary, why = ("fail", "Workload exceeded configured timing limits.",
                                        [rc.reason("timing_limit_exceeded", violations=len(timing), qualified=False)])
        if (
            saturated
            and check != "tools"
            and status != "fail"
            and any((config.limits.first_output_ms, config.limits.latency_ms,
                     config.limits.stream_gap_ms,
                     config.limits.min_output_tokens_per_second))
        ):
            status, summary, why = (
                "inconclusive",
                "Client scheduling delay prevents qualifying configured workload timing limits.",
                [rc.reason("client_delayed")],
            )
        if (not records or check in run.unfinished[target.name]) and status == "pass":
            status, summary, why = (
                "inconclusive",
                "Requested workload coverage unfinished within shared budgets.",
                [rc.reason("unfinished", no_records=not records)],
            )
        if prefix_rejected and status != "fail":
            status, summary, why = (
                "inconclusive",
                "Server rejected a Giraffe-built prefix prompt for context length; token admission estimate did not fit.",
                [rc.reason("context_length_rejected", rejected=len(prefix_rejected))])
        if check == "consistency" and config.consistency.logprobs:
            probability = metrics["logprobs"]
            if not probability["strict"] and any(
                row["token_divergences"] or row["top_k_membership_changes"] or
                (row["max_absolute_delta"] is not None and
                 row["max_absolute_delta"] > (probability["tolerance"] or 0))
                for row in probability["conditions"] + probability["cross_conditions"]
            ):
                summary += " Probability variation observed; enable strict to enforce."
            delta = probability["max_cross_level_delta"]
            summary += (f" Maximum cross-level delta: {delta if delta is not None else 'unavailable'}; "
                        f"token divergences: {probability['cross_level_token_divergences']}.")
        if check == "consistency" and (correctness := metrics.get("correctness_observed")) is not None and correctness < 1:
            summary += f" correctness_observed: {correctness}."
        if check == "sessions" and status == "pass" and config.sessions.profile == "performance":
            summary = ("Concurrent conversation performance met configured limits." if any(value is not None for value in (
                config.limits.first_output_ms, config.limits.latency_ms, config.limits.stream_gap_ms,
                config.limits.min_output_tokens_per_second)) else
                "Concurrent conversations completed; performance was measured but no timing limits are configured.") + (
                " Answer quality was not assessed; capped replies are reported separately.")
        result.append(
            CheckResult(
                id=check,
                target=target.name,
                title=CHECK_NAMES[check],
                status=status,
                summary=summary,
                metrics=metrics,
                evidence_ids=[r.id for r in records],
                reasons=why,
            )
        )
    return result
