"""Size context recall cases locally, then send the sized batch."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from . import states
from .client import LLMClient
from .models import RequestSpec, RunConfig, Target

if TYPE_CHECKING:
    from .runner import _Run


async def prepare_context_fixtures(run: _Run, target: Target, config: RunConfig,
                                   fixtures: list[RequestSpec]) -> list[RequestSpec]:
    """Size recall cases locally with the target tokenizer, without inference."""
    from .fixtures import CONTEXT_SIZING_VERSION, _context_request
    from .local_tokenizer import prepare_messages

    prepared, evidence = [], []
    for original in fixtures:
        _, size, position, *_ = original.fixture_id.split(".")
        output_budget = original.max_tokens or config.max_output_tokens
        available = config.context_limit - output_budget
        near_limit = math.ceil(config.context_limit * .8)
        # Reach the full-window coverage threshold without spending output room.
        desired = max(1, min(int(config.context_limit * .85), available))
        minimum = near_limit if size == "long" and available >= near_limit else 1
        if size != "long":
            desired = max(1, desired // 3)

        def build(chars, variant=False):
            # The fixture builder takes a character allowance; the tokenizer
            # determines that allowance using the complete rendered chat prompt.
            allowance = chars if size == "long" else chars * 3
            local = config.model_copy(update={"context_limit": max(128, allowance + output_budget + 32)})
            request = _context_request(local, size, position)
            if variant:
                # A one-token window can fall in a gap of the filler's token counts;
                # a longer closing instruction shifts every count by a fixed amount.
                request.messages = [{**message, "content": message["content"].replace(
                    "\nReply with the box label only.", "\nReply with the box label only, no other text.")}
                    for message in request.messages]
                request.input_chars = sum(len(message["content"]) for message in request.messages)
            return request

        for variant in (False, True):
            result = await prepare_messages(run, target, "context_preparation",
                                            lambda chars: build(chars, variant).messages,
                                            desired, tolerance=.01, accepted_token_range=(minimum, max(0, available)))
            # Only a gap in the token counts can be shifted past; other failures repeat unchanged.
            if (result.get("reason_code") != states.TOKENIZER_CALIBRATION_REASON_INPUT_SIZING_UNAVAILABLE
                    or not result.get("sizing_gap")):
                break
        if result.get("input_tokens") is not None and result["input_tokens"] > available and result["filler_chars"] == 0:
            result.update(status=states.TOKENIZER_CALIBRATION_UNAVAILABLE,
                          reason_code=states.TOKENIZER_CALIBRATION_REASON_CONTEXT_WINDOW_EXCEEDED, reason=(
                f"The minimum locally counted prompt ({result['input_tokens']} tokens) plus the configured output "
                f"allowance ({output_budget} tokens) exceeds context_limit ({config.context_limit}). "
                "Reduce test_options.context.max_output_tokens, or increase test_options.context.context_limit "
                "only if the server supports that window."))
        states.check_tokenizer_calibration(result["status"], result.get("reason_code"))
        evidence.append({key: value for key, value in result.items() if key != "messages"}
                        | ({"prompt_variant": "closing_instruction_no_other_text"} if variant else {}))
        if result["status"] != states.TOKENIZER_CALIBRATION_CALIBRATED:
            run.observations[target.name]["context_calibration"] = {
                "status": "unavailable", "reason": result["reason"], "method": "local_tokenizer",
                "sizing_version": CONTEXT_SIZING_VERSION, "preparations": evidence}
            run.mark_unfinished(target.name, {"context"})
            return []
        spec = build(result["filler_chars"], variant)
        spec.messages = result["messages"]
        spec.requested_input_tokens = desired
        spec.workload.update(calibrated_input_tokens=result["input_tokens"], input_token_source=result["method"],
                             token_count_scope=result["token_count_scope"],
                             tokenizer=result["tokenizer"], context_group=f"{desired} target tokens")
        if variant:
            spec.workload["prompt_variant"] = "closing_instruction_no_other_text"
        prepared.append(spec)
    run.observations[target.name]["context_calibration"] = {
        "status": "sized_locally", "method": "local_tokenizer", "sizing_version": CONTEXT_SIZING_VERSION,
        "preparations": evidence}
    return prepared


async def execute_context(run: _Run, target: Target, client: LLMClient, config: RunConfig,
                          *, builtin_fixtures) -> None:
    fixtures = builtin_fixtures(config)["context"]
    prepared = await prepare_context_fixtures(run, target, config, fixtures)
    if prepared:
        await run.group(target, client, prepared, "context", count=max(config.samples, len(fixtures)), checks=["context"])
    else:
        run.plan_condition(target.name, "context")
        run.finish_condition(target.name, "context", reason=run.observations[target.name]["context_calibration"]["reason"],
                             load_point_result={"status": "skipped"})
