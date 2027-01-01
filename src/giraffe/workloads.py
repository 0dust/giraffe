"""Opt-in workloads on the suite's shared budget. No tools or server commands execute."""

from __future__ import annotations

import asyncio
import random
import uuid
from collections import Counter
from functools import partial

from giraffe import clock, reason_codes as rc, states
from giraffe.check_catalog import CHECK_CATALOG
from giraffe.conditions import condition_for
from giraffe.fixtures import final_answer, reasoning_budget
from giraffe.logprob_workload import refill, sample_count
from giraffe.models import INTERNAL_CHECK_NAMES as CHECK_NAMES, CORE_CHECKS, CheckResult, RequestSpec, ToolExpectation
from giraffe.models import _check_config
from giraffe.question_data import data, pack
from giraffe.question_templates import fragment, template
from giraffe.request_engine import record_occurrence
from giraffe.response_evaluation import context_rejection as _context_rejection
from giraffe.response_evaluation import serving_failure as _serving_failure
from giraffe.session_sampling import session_prompt, session_value
from giraffe.tool_checks import default_tool_fixture, got_no_answer, tool_cases, tool_schedule

# One settings block can drive multiple selectable workloads.
WORKLOAD_CHECKS: dict[str, set[str]] = {}
for _definition in CHECK_CATALOG.values():
    for _field in _definition.settings_fields:
        WORKLOAD_CHECKS.setdefault(_field, set()).add(_definition.id)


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


def _consistency_passages() -> tuple[tuple[str, str], ...]:
    passages = []
    for case in pack("consistency.json").cases:
        if (case.model_fields_set != {"fixture_id", "messages", "scorer", "expected"}
                or case.scorer != "exact" or not isinstance(case.expected, str) or not case.expected
                or len(case.messages) != 1 or case.messages[0].role != "user"
                or not case.messages[0].content.endswith(case.expected)):
            raise ValueError(f"Invalid built-in consistency case {case.fixture_id}")
        passages.append((case.messages[0].content.removesuffix(case.expected), case.expected))
    return tuple(passages)


_COPY_CASES = _consistency_passages()
_COPY_OPENINGS, COPY_PASSAGES = zip(*_COPY_CASES)
_CONSISTENCY = data("consistency-fragments.json")
_LONG_SEPARATOR = fragment(_CONSISTENCY["long_separator"])
_PARCEL_TAG = template(_CONSISTENCY["parcel_tag"], index="04d")


def fixed_session_turns(settings, index, context_limit):
    value = session_value(index, "fixed")
    history_chars = 0
    for turn, prompt in enumerate(settings.turns):
        chars = len(session_prompt(prompt, turn, value))
        if history_chars + chars + settings.max_tokens + 32 > context_limit:
            return turn
        history_chars += chars + len(value)
    return len(settings.turns)


_PREFIX = data("prefix.json")
_PREFIX_ANSWER = fragment(_PREFIX["expected"])
LABEL_INSTRUCTION = template(_PREFIX["instruction"], label="").format(label=_PREFIX_ANSWER)
_LABEL_FILLER = fragment(data("context.json")["filler"])
_PREFIX_FILLER = fragment(_PREFIX["prefix_filler"])
_PREFIX_NONCE = template(_PREFIX["nonce_line"], nonce="")
_CONTROL_OPENING = template(_PREFIX["control_opening"], index="04d")
_CONTROL_SENTENCE = template(_PREFIX["control_sentence"], subject="", color="")
if not all(isinstance(_PREFIX[key], list) and _PREFIX[key] for key in ("subjects", "colors")):
    raise ValueError("Built-in Prefix controls must supply non-empty subject and color lists")
_CONTROL_SUBJECTS = tuple(map(fragment, _PREFIX["subjects"]))
_CONTROL_COLORS = tuple(map(fragment, _PREFIX["colors"]))
_TRIAL_SUFFIX = template(_PREFIX["trial_suffix"], index="04d")

# Preserve the context budget independently of Prefix's mutable instruction.
CONTEXT_TEMPLATE_RESERVE = 54


def label_context(chars, prefix="", *, instruction_chars=CONTEXT_TEMPLATE_RESERVE):
    return (_LABEL_FILLER * (chars // len(_LABEL_FILLER) + 1))[: max(0, chars - len(prefix) - instruction_chars)]


def label_prompt(chars, prefix=""):
    return prefix + label_context(chars, prefix, instruction_chars=len(LABEL_INSTRUCTION)) + LABEL_INSTRUCTION



def prefix_trial_prompt(prefix_chars, prefix="", *, index=0):
    return label_prompt(prefix_chars + 80, prefix) + _TRIAL_SUFFIX.format(index=index)


def prefix_trial_input_chars(prefix_chars):
    return len(prefix_trial_prompt(prefix_chars + len(_PREFIX_NONCE.format(nonce="0" * 32))))


def prefix_history_input_chars(turn):
    return len(label_prompt(96)) * (turn + 1) + len(_PREFIX_ANSWER) * turn


def prefix_admitted(input_chars, max_tokens, context_limit):
    # Filler can use ~3.6 chars/token; reserve extra for the hex nonce and template.
    return (input_chars + 2) // 3 + 20 + max_tokens + 32 <= context_limit


def prefix_requests(config, *, nonce=lambda: uuid.uuid4().hex):
    """Build the ordered controls and complete fixed history sent by Prefix."""
    settings = config.prefix
    shared_nonce = _PREFIX_NONCE.format(nonce=nonce())
    prefix = shared_nonce + (_PREFIX_FILLER * (settings.prefix_chars // len(_PREFIX_FILLER) + 1))[: settings.prefix_chars]
    for kind in ("shared", "independent"):
        for index in range(settings.repeats):
            # Unique initial nonces keep warm-cache controls independent across runs and targets.
            rng = random.Random(index)
            matched = _CONTROL_OPENING.format(index=index) + "".join(
                _CONTROL_SENTENCE.format(subject=rng.choice(_CONTROL_SUBJECTS), color=rng.choice(_CONTROL_COLORS))
                for _ in range(len(prefix) // 18 + 1)
            )
            independent_nonce = _PREFIX_NONCE.format(nonce=nonce())
            matched = (independent_nonce + matched)[:len(prefix)]
            prompt = prefix_trial_prompt(len(prefix), prefix if kind == "shared" else matched, index=index)
            request = spec(
                prompt,
                f"prefix_{kind}",
                "prefix",
                expected=_PREFIX_ANSWER, max_tokens=config.max_output_tokens,
                request_timeout_seconds=config.request_timeout_seconds,
                prefix_group=kind,
                shared_prefix_chars=len(prefix),
                order=index,
                cache_state="first unique use is not proof of empty server cache",
            )
            request.options = deterministic_options(config, request.options)
            request._generated_question = (len(shared_nonce if kind == "shared" else independent_nonce), {
                "generator": "prefix.v1", "variant": kind, "trial": index, "prefix_chars": settings.prefix_chars,
                "nonce_template": _PREFIX_NONCE,
            })
            yield request
    history = []
    for turn in range(settings.history_turns):
        prompt = label_prompt(96)
        messages = [*history, {"role": "user", "content": prompt}]
        request = spec(prompt, "prefix_history", "prefix", expected=_PREFIX_ANSWER,
                       max_tokens=config.max_output_tokens,
                       request_timeout_seconds=config.request_timeout_seconds, turn=turn, mode="fixed")
        request.messages = messages
        request.input_chars = sum(len(m["content"]) for m in messages)
        request.options = deterministic_options(config, request.options)
        yield request
        history = [*messages, {"role": "assistant", "content": _PREFIX_ANSWER}]


async def prefixes(run, target, client):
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
                         check="sessions", value=None):
    """Build the final outgoing turn, including prepared input and prior history."""
    value = session_value(index, mode) if value is None else value
    sampled = sampled if sampled is not None else {
        "think_time_seconds": settings.delay_seconds if turn else 0,
        "input_tokens": None, "output_tokens": settings.max_tokens,
    }
    if preparation is not None:
        prompt = preparation["messages"][0]["content"]
    elif not workload:
        prompt = session_prompt(prompt, turn, value)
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
    value = session_value(index, mode)
    for turn, prompt in enumerate(settings.turns):
        request = session_turn_request(config, settings, mode, index, turn, prompt, history, value=value)
        yield request
        history = session_history(request, mode, value, value)


async def execute_conversation(run, target, client, config, settings, mode, index, *,
                               items, prepared_inputs, plan=None, session_id=None,
                               check="sessions", send=None, pause=None, stop_codes=None):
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
    value = session_value(index, mode)
    item["seeded_value"] = value
    previous_completed_ms = None

    def stop(code, message, *, unfinished=True):
        item["stop_reason"] = message
        if stop_codes is not None:
            stop_codes[session_id] = code
        if unfinished:
            run.unfinished[target.name].add(check)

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
            stop("run_limit", run.reason or "target request budget reached")
            break
        if pause is not None:
            if not await pause(delay):
                stop("measurement_window_closed", "measurement window closed during turn pause", unfinished=False)
                break
        else:
            await asyncio.sleep(
                max(0, min(due - clock.monotonic(), run.deadline - clock.monotonic()))
            )
        if not run.allowed(target.name):
            stop("run_limit", run.reason or "request budget reached during turn pause")
            break
        preparation = None
        if sampled["input_tokens"] is not None:
            prepared_prompt = prompt if workload else session_prompt(prompt, turn, value)
            preparation = prepared_inputs[(prepared_prompt, sampled["input_tokens"])]
            if (preparation["status"] != states.TOKENIZER_CALIBRATION_CALIBRATED
                    or preparation.get("reason_code") == states.TOKENIZER_CALIBRATION_REASON_MINIMUM_PROMPT_LENGTH):
                stop("input_not_prepared", preparation.get("reason") or "requested input length could not be prepared")
                break
        request = session_turn_request(
            config, settings, mode, index, turn, prompt, history,
            sampled=sampled, preparation=preparation, session_id=session_id,
            task_type=item["task_type"], workload=workload,
            scheduled_ms=(due - run.start) * 1000, check=check, value=value,
        )
        if request.input_chars + budget + 32 > config.context_limit:
            stop("history_over_context", "history admission ceiling reached; required history not cropped")
            break
        record = (await send(request, finalize_pause) if send is not None else
                  await run.request(target, client, request, finalize_record=finalize_pause))
        if record is None:
            stop("run_limit", run.reason or "request budget reached")
            break
        previous_completed_ms = record.completed_ms
        if reasoning_budget(record):
            stop("reasoning_budget_exhausted",
                 "reasoning exhausted the output budget before an answer; session recall unverified")
            break
        if (
            not record.valid
            or record.status != "completed"
            or (not workload and (record.finish_reason == "length" or record.score is not True))
            or (check == "multi_user" and record.finish_reason == "length")
            or record.score is False
        ):
            stop("turn_failed", "failed task/transport, cancelled or truncated turn; stopped without substitute answer")
            break
        if (
            record.input_tokens is not None
            and record.input_tokens + budget > config.context_limit
        ):
            stop("context_budget_reached", "observed context budget reached")
            break
        history = session_history(request, mode, value, record.output)
    item["completed_turns"] = len(item["turns"])
    return item


async def sessions(run, target, client):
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
            items=observation["sessions"], prepared_inputs=prepared_inputs, plan=plan,
            stop_codes=run.session_stop_codes)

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


def consistency_text(shape, prompt_index, context_limit):
    passage_index = prompt_index % len(COPY_PASSAGES)
    answer = COPY_PASSAGES[passage_index]
    if prompt_index >= len(COPY_PASSAGES):
        answer += _PARCEL_TAG.format(index=prompt_index)
    context = ""
    if shape == "long":
        context = label_context(max(64, (context_limit - 256) * 2)) + _LONG_SEPARATOR
    return context + _COPY_OPENINGS[passage_index] + answer, answer


def consistency_requests(config):
    """Build each Answer consistency base request before per-level repetition."""
    settings = config.consistency
    for shape in settings.shapes:
        for prompt_index in range(settings.prompts_per_shape):
            prompt, answer = consistency_text(shape, prompt_index, config.context_limit)
            base = spec(prompt, "consistency", "consistency", expected=answer,
                        max_tokens=consistency_output_cap(config),
                        request_timeout_seconds=config.request_timeout_seconds,
                        options=consistency_options(config))
            yield shape, prompt_index, base


async def consistency(run, target, client, fixtures):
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


def tool_request(config, case):
    """Build the single-response request of one tool case."""
    fixture, mode, scenario, forced = case.fixture, case.mode, case.scenario, case.kind == "forced"
    selection = "forced diagnostic" if forced else "contract" if fixture.choice else "automatic"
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
    from giraffe.tool_conversations import run_conversation

    config = _check_config(run.config, "tools")
    cases = tool_cases(config)
    planned = Counter()  # A conversation and a fixture can be named so that they share one condition.
    for case in cases:
        condition_id = condition_for(case.scenario)["id"]
        planned[condition_id] += case.planned
        run.plan_condition(target.name, case.scenario, planned=planned[condition_id],
                           planned_kind="upper_bound" if case.kind == "conversation" else "exact")
    answered, given_up, attempts = set(), set(), Counter()
    try:
        for case in tool_schedule(config, given_up):
            if not run.allowed(target.name):
                run.unfinished[target.name].add("tools")
                return
            if case.kind == "conversation":
                record = await run_conversation(run, target, client, case.fixture, case.mode)
            else:
                record = await run.request(target, client, tool_request(config, case), finalize_record=partial(
                    record_occurrence, attempts[case.scenario]))
                attempts[case.scenario] += 1
            if record is None:
                continue
            if not got_no_answer(record):
                answered.add(case.scenario)
            elif case.attempts > 1 and case.scenario not in answered:
                # Repeating a case the server never answered could end the run or mark the server
                # unresponsive, which would cost the other checks and targets their results.
                given_up.add(case.scenario)
                run.finish_condition(target.name, case.scenario, reason="not repeated after a request error")
    finally:
        sessions = run.observations[target.name].get("tool_conversations", [])
        for case in cases:
            if case.scenario in given_up:
                continue
            short = case.kind == "conversation" and any(
                (session["fixture_id"], session["mode"]) == (case.fixture.fixture_id, case.mode)
                and len(session["request_ids"]) < case.requests for session in sessions)
            run.finish_condition(target.name, case.scenario, reason="dependent turns skipped" if short else None)


async def execute(run, target, client, fixtures, *, defer_attribution=False, defer_policy=False, defer_access=False):
    from giraffe.load_test import execute as load_test
    from giraffe.knee import execute as knee
    from giraffe.multi_user import execute as multi_user
    from giraffe.gateway_access import execute as gateway_access
    from giraffe.gateway_policy import execute as gateway_policy
    from giraffe.gateway_attribution import execute as gateway_attribution
    from giraffe.prefill import execute as prefill

    deferred = {field for field, skip in (
        ("gateway_access", defer_access),
        ("gateway_policy", defer_policy),
        ("gateway_attribution", defer_attribution),
    ) if skip}
    callbacks = (
        ("prefix", prefixes),
        ("prefill", prefill),
        ("load_test", load_test),
        ("knee", knee),
        ("multi_user", multi_user),
        ("sessions", sessions),
        ("consistency", partial(consistency, fixtures=fixtures)),
        ("tool_calling", tools),
        ("gateway_access", gateway_access),
        ("gateway_policy", gateway_policy),
        ("gateway_attribution", gateway_attribution),
    )
    for field, callback in callbacks:
        selected = WORKLOAD_CHECKS.get(field, {field}).intersection(run.config.checks)
        if field not in deferred and selected and (
                field in {"gateway_access", "gateway_attribution", "knee"} or getattr(run.config, field)):
            run.emit("scenario_started", target.name, field)
            if field not in {"load_test", "knee", "multi_user", "gateway_access", "gateway_attribution",
                             "gateway_policy"} and not run.allowed(target.name):
                run.unfinished[target.name].update(selected)
                continue
            await callback(run, target, client)
            run.finish_checks(target.name, selected)
            run.emit("scenario_finished", target.name, field)


def _prefix_reuse(records, settings, minimum, stats):
    status, reason = "pass", None
    metrics = {}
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
                                      "planned": settings.repeats - 1}
    controls_reused = any(reused(r) for r in controls)
    metrics["cache_controls_discriminative"] = bool(controls) and not controls_reused
    counts = f"{misses} of {len(observed)} repeat misses."
    if controls_reused:
        status, summary, reason = (
            "inconclusive", "cache reporting not discriminative: independent controls also report reuse; " + counts,
            rc.reason("cache_reporting_not_discriminative", misses=misses, observed=len(observed)),
        )
    elif len(controls) < minimum or len(controls) != settings.repeats:
        status, summary, reason = (
            "inconclusive", "cache reuse unverified: missing independent-control cache evidence; " + counts,
            rc.reason("cache_evidence_missing", side="controls", controls=len(controls),
                      required=max(minimum, settings.repeats), misses=misses, observed=len(observed)),
        )
    elif misses > (settings.repeats - 1) / 2:
        prefix_tokens = [r.input_tokens * r.workload.get("shared_prefix_chars", 0) / max(1, r.input_chars)
                         for r in observed]
        max_prefix_tokens = max(prefix_tokens, default=None)
        if max_prefix_tokens is not None and max_prefix_tokens < 512:
            status, summary, reason = (
                "inconclusive", "Prefix is estimated below 512 tokens; cache misses do not establish failed reuse; " + counts,
                rc.reason("prefix_below_cache_block", max_prefix_tokens=max_prefix_tokens,
                          misses=misses, observed=len(observed)),
            )
        else:
            # CheckResult publishes Prefix as an optional observation.
            status, summary, reason = (
                "fail", "no prefix reuse observed on a majority of repeats; " + counts,
                rc.reason("prefix_reuse_not_observed", misses=misses, observed=len(observed),
                          planned=settings.repeats - 1),
            )
    elif len(observed) < settings.repeats - 1:
        status, summary, reason = (
            "inconclusive", "cache reuse unverified: missing repeated cache/token evidence; " + counts,
            rc.reason("cache_evidence_missing", side="repeats", misses=misses, observed=len(observed)),
        )
    elif len(verified) < minimum:
        status, summary, reason = (
            "inconclusive", "cache reuse unverified: insufficient repeats with substantial reuse; " + counts,
            rc.reason("insufficient_cache_reuse", verified=len(verified), required=minimum),
        )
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
    return status, summary, reason, metrics


def results(run, target, stats, violations, missing_timing, *, saturated=False):
    from .gateway_access import result as access_result
    from .gateway_attribution import result as attribution_result
    from .gateway_policy import result as policy_result
    from .interaction_evaluation import evaluate_workload
    from .multi_user import result as user_result
    from .knee import result as knee_result
    from .overlap import scheduling_delay_windows
    from .prefill import result as prefill_result
    from .timing import configured_metrics, run_quality

    specialized = {
        "gateway_access": access_result,
        "gateway_policy": policy_result,
        "gateway_attribution": attribution_result,
        "multi_user": user_result,
        "knee": knee_result,
        "prefill": prefill_result,
    }
    result = []
    selected = set(run.config.checks) - set(CORE_CHECKS)
    if run.config.gateway_attribution is not None or target.gateway is not None:
        selected.add("gateway_attribution")
    for check in CHECK_NAMES:
        if check not in selected:
            continue
        if check in specialized:
            result.append(specialized[check](run, target))
            continue
        config = _check_config(run.config, check)
        records = [r for r in run.records if r.target == target.name and check in r.check_ids]
        quality = run_quality(run, records, target.name, configured_metrics(config.limits, check))
        prefix = _prefix_reuse(records, config.prefix, config.limits.min_samples, stats) if check == "prefix" else None
        rejected = [r for r in records if _context_rejection(r)] if check == "prefix" else []
        status, summary, reason, metrics = evaluate_workload(
            check, records, config, quality, stats, violations, missing_timing,
            unfinished=check in run.unfinished[target.name],
            observation=run.observations[target.name],
            delays=scheduling_delay_windows(run) if check == "sessions" else None,
            prefix=prefix,
            prefix_rejected=rejected,
            session_stop_codes=run.session_stop_codes if check == "sessions" else None,
        )
        result.append(
            CheckResult(
                id=check,
                target=target.name,
                title=CHECK_NAMES[check],
                status=status,
                summary=summary,
                metrics=metrics,
                evidence_ids=[r.id for r in records],
                reasons=[reason] if reason is not None else [],
            )
        )
    return result
