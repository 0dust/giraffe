"""Compare variant: send questions of one family in shuffled rounds and compare each with a reference.

A Compare variant run is an ordinary saved run (one target, Answer correctness only) whose config
carries ``compare_variant``. Each round sends every selected question once, one request at a time,
in a newly shuffled order. Results are computed here once and stored in
``report.observations["compare_variant"]`` so the live UI, report.html, ``giraffe report`` text and
JSON all read the same numbers.

Definitions (also in each section's ``definitions``):

- Time to first output: client-observed time to the first streamed output of either kind
  (reasoning or answer). Not measured for non-streamed replies, errors and tool-call replies; kept when
  reasoning used up the output limit before any answer (that reply still counts as not successful).
- Time per output token: (last answer output - first output) / (completion tokens - 1), with
  completion tokens as reported by the server (reasoning included). Needs a measured first and
  last output and at least 2 reported completion tokens.
- Total time: client dispatch through the end of the response; shown without a verdict.
- Uncached input tokens: input tokens minus cached tokens, when the server reports cached tokens.
- A round's cache reuse is "cached tokens > 0". Reuse differs in a round when exactly one of the
  reference and the other question reused cache. When the server reported cached tokens in any round,
  a reply without the value counts as 0 cached (some servers omit the field instead of reporting 0).
- Only complete rounds count: a round interrupted by Stop or a run limit is listed in the
  per-round detail but left out of medians and verdicts.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from statistics import median
from typing import Any

from .client import JSON_INSTEAD_OF_SSE, REASONING_BUDGET_ERROR
from .question_variants import _root, strip_family, variant_changes
from .request_outcome import request_outcome
from .variant_stats import minimum_rounds, timing_verdict, alpha_for

KIND = "compare_variant"
LABEL = "Compare variant"
MAX_QUESTIONS = 10
DEFAULT_ROUNDS, MIN_ROUNDS, MAX_ROUNDS = 10, 3, 30
NOT_A_BASELINE = "A Compare variant run cannot be a baseline."
NOT_A_RUN = ("This configuration is from a Compare variant run; run it with giraffe compare-variant "
             "or Compare variant in Try one.")
REPLY_NOT_SAVED = "Reply not saved"
REASONING_BUDGET = "Reasoning budget exhausted"  # reasoning used up max_output_tokens before any answer
NOT_MEASURED = "not measured"
NOT_RECEIVED = "Not received"
NOT_RECEIVED_OUTCOMES = {"cancelled", "not_dispatched", "intentional_stop"}  # cut by Stop or a run limit
NO_SUCCESSFUL_REPLIES = "No successful replies"
CACHE_NOT_REPORTED = "Cache use not reported"
DEFINITIONS = {
    "first_output_ms": "Time to the first streamed output of either kind (reasoning or answer); "
                       "not measured for non-streamed replies, errors and tool-call replies.",
    "time_per_output_token_ms": "(last answer output - first output) / (completion tokens - 1), "
                                "using the server's completion token count (reasoning included).",
    "total_ms": "Client dispatch through the end of the response; no verdict because it depends on answer length.",
    "uncached_input_tokens": "Input tokens minus cached tokens, shown when the server reports cached tokens.",
    "cache": "A question reused the cache when more than half of its input tokens were cached; it differs in a round when only one of the two questions reused cache.",
    "verdicts": "Round-by-round two-sided sign test at 5%, divided by the number of questions compared "
                "with the reference (Bonferroni). A round counts only when both values are measured; "
                "equal values are neither a win nor a loss.",
    "rounds": "Only complete rounds count; a round cut short by Stop or a run limit is left out.",
    "answers": "Correct replies out of scored replies. A reply is not scored when the answer check cannot judge it, "
               "for example when the output limit cut it off before a complete answer; errors and tool-call "
               "replies are counted separately. Unknown: one of the two questions has no scored reply.",
}


def is_compare_variant(config: Any) -> bool:
    """True for a Compare variant run's config (a RunConfig or its saved JSON)."""
    if isinstance(config, dict):
        return bool(config.get("compare_variant"))
    return getattr(config, "compare_variant", None) is not None


def run_kind(config: Any) -> str:
    """Run listing kind: "compare_variant" or "run"."""
    return KIND if is_compare_variant(config) else "run"


def refuse_ordinary_run(config: Any) -> None:
    """A Compare variant configuration only runs through ``giraffe compare-variant`` or Try one."""
    if is_compare_variant(config):
        raise ValueError(NOT_A_RUN)


def refuse_baseline(report: Any) -> None:
    """Compare variant runs are never baselines."""
    if is_compare_variant(report.manifest.get("config", {})):
        raise ValueError(NOT_A_BASELINE)


# Choosing questions

def family(cases: list[dict], fixture_id: str) -> list[str]:
    """Question IDs of the family ``fixture_id`` belongs to (original first, then pack order)."""
    root = _root(cases, fixture_id)
    return [case["fixture_id"] for case in cases if _root(cases, case["fixture_id"]) == root]


def compare_config(draft: Any, *, target_name: str, questions: list[str], reference: str | None = None,
                   rounds: int = DEFAULT_ROUNDS, save_answers: bool = True) -> Any:
    """Project a draft onto one Compare variant run; the user's run limits are kept."""
    from .models import RunConfig

    if draft.request_source != "request_pack" or draft.request_pack is None:
        raise ValueError("Add saved questions before comparing a variant")
    cases = [case.model_dump(mode="json", by_alias=True) for case in draft.request_pack.cases]
    by_id = {case["fixture_id"]: case for case in cases}
    target = next((target for target in draft.targets if target.name == target_name), None)
    if target is None:
        raise ValueError("Choose an existing target")
    questions = list(questions)
    if not questions:
        raise ValueError("Choose at least one question to compare with the reference")
    for name in [*questions, *([reference] if reference else [])]:
        if name not in by_id:
            raise ValueError(f"No saved question named '{name}'")
    reference = reference or _root(cases, questions[0])
    members = family(cases, reference)
    if len(members) < 2:
        raise ValueError(f"Question '{reference}' has no question variants to compare")
    # Checked here, before the pack is built, so the message is the only error shown.
    if reference in questions:
        raise ValueError(f"Question '{reference}' is the reference; choose other questions to compare")
    if len(set(questions)) != len(questions):
        raise ValueError("Choose each question once")
    outside = [name for name in questions if name not in members]
    if outside:
        raise ValueError(f"Question '{outside[0]}' is not in the family of '{reference}'")
    if len(questions) > MAX_QUESTIONS:
        raise ValueError(f"Choose up to {MAX_QUESTIONS} questions to compare with the reference")
    if not MIN_ROUNDS <= rounds <= MAX_ROUNDS:
        raise ValueError(f"Choose {MIN_ROUNDS} to {MAX_ROUNDS} rounds")
    consumer = "load" if "load" in draft.checks else "correctness"
    effective = draft.effective_check(consumer)
    values = draft.model_dump(mode="json")
    selected = target.model_dump(mode="json")
    selected.update(parent=None, restart_command=None, metrics_url=None, host_metrics_url=None)
    selected["deployment"].update(discovery="none", collector_url=None, metadata_file=None)
    values.update(targets=[selected], checks=["correctness"], restart_target=None, custom_fixtures=None,
                  overlap_models=False, stream=True, retention="all" if save_answers else "none",
                  request_source="request_pack",
                  request_pack={"version": 1, "cases": [strip_family(by_id[name]) for name in [reference, *questions]]},
                  max_output_tokens=effective.get("max_output_tokens", draft.max_output_tokens),
                  request_timeout_seconds=effective.get("request_timeout_seconds", draft.request_timeout_seconds),
                  limits=draft.effective_check("correctness")["limits"], test_options={},
                  compare_variant={"reference": reference, "questions": questions, "rounds": rounds,
                                   "save_answers": save_answers})
    return RunConfig.model_validate(values)


def preview(config: Any, *, observations: dict | None = None) -> dict:
    """Request counts, judge requests, the minimum rounds for a timing verdict and any refusal; sends nothing."""
    from .planning import request_plan

    settings = config.compare_variant
    size = 1 + len(settings.questions)
    requests = settings.rounds * size
    judged = sum(case.scorer == "judge" for case in config.request_pack.cases)
    judges = len(config.judging.judges) if judged else 0
    variants = len(settings.questions)
    minimum = minimum_rounds(variants)
    warnings, refusal = [], None
    if settings.rounds < minimum:
        warnings.append(f"{settings.rounds} rounds are fewer than the {minimum} needed for a timing verdict "
                        f"with {variants} question{'s' if variants != 1 else ''} compared; timing verdicts "
                        "will be Inconclusive.")
    if config.max_requests is not None and requests > config.max_requests:
        refusal = (f"Cannot compare variant: {requests:,} requests exceed the run's maximum of "
                   f"{config.max_requests:,} requests (Max requests).")
    plan = request_plan(config, observations=observations)
    low = plan.get("estimated_low_seconds")
    if refusal is None and plan["errors"]:
        refusal = "Cannot compare variant: " + plan["errors"][0]["msg"]
    elif (refusal is None and config.max_duration_seconds is not None and low is not None
          and low > config.max_duration_seconds):
        refusal = (f"Cannot compare variant: {requests:,} requests are estimated to need at least {low:,g} s, "
                   f"more than the run's maximum of {config.max_duration_seconds:,g} s (Max duration).")
    elif (config.max_duration_seconds is not None and plan.get("has_complete_time_estimate")
          and (plan.get("estimated_high_seconds") or 0) > config.max_duration_seconds):
        # Only latency-based estimates warn; the timeout worst case (requests × request timeout) alone does not.
        warnings.append(f"The run's maximum duration ({config.max_duration_seconds:,g} s, Max duration) may "
                        "stop the comparison early; completed rounds are kept.")
    elif refusal is None and config.max_duration_seconds is not None and not plan.get("has_complete_time_estimate"):
        warnings.append(f"No latency estimate from earlier runs: the run's maximum duration "
                        f"({config.max_duration_seconds:,g} s, Max duration) may stop the comparison early; "
                        "completed rounds are kept.")
    return {"reference": settings.reference, "questions": [settings.reference, *settings.questions],
            "rounds": settings.rounds, "variants": variants, "requests": requests,
            "judge_requests": settings.rounds * judged * judges, "judges": judges,
            "minimum_rounds": minimum, "alpha": alpha_for(variants), "save_answers": settings.save_answers,
            "estimated_seconds": plan.get("estimated_seconds"), "warnings": warnings, "refusal": refusal}


def preview_lines(config: Any, result: dict) -> list[str]:
    """Text for ``giraffe compare-variant --dry-run``."""
    variants = result["variants"]
    lines = [f"{LABEL}: {result['reference']} vs {variants} {'variant' if variants == 1 else 'variants'} · "
             f"{config.targets[0].name} · {result['rounds']} rounds",
             f"Send {result['requests']:,} requests ({result['rounds']} rounds × {len(result['questions'])} questions, "
             "one at a time)",
             f"AI evaluator requests: {result['judge_requests']:,}" + (" (separate from the request count)"
                                                                       if result["judge_requests"] else ""),
             f"Minimum rounds for a timing verdict with {variants} question{'s' if variants != 1 else ''} compared: "
             f"{result['minimum_rounds']}",
             "Save answers: " + ("on" if result["save_answers"] else "off")]
    lines += [f"Warning: {item}" for item in result["warnings"]]
    if result["refusal"]:
        lines.append(result["refusal"])
    return lines


# Running

async def execute_rounds(run: Any, target: Any, client: Any) -> None:
    """Send every round as one serial pass; announce each finished round with the results so far."""
    settings = run.config.compare_variant
    specs = run.pack_specs
    shuffle = random.Random()
    ordered = []
    for number in range(1, settings.rounds + 1):
        for position, spec in enumerate(shuffle.sample(specs, len(specs))):
            ordered.append(spec.model_copy(update={"workload": {
                **spec.workload, "compare_round": number, "compare_position": position}}))

    async def round_finished(index: int, record: Any) -> None:
        if record is not None and record.error == JSON_INSTEAD_OF_SSE and record.stream:
            # The server cannot stream: resend this question once without streaming (an extra request outside
            # the run's request limit, so a run sized to rounds × questions still fits) and send the rest of
            # the run without streaming.
            ordered[index + 1:] = [spec.model_copy(update={"stream": False}) for spec in ordered[index + 1:]]
            again = ordered[index].model_copy(update={"stream": False, "workload": {
                **ordered[index].workload, "compare_resent": True}})
            from . import states
            from .runner import _spec
            await run.request(target, client, _spec(again, "pack_control", ["correctness"]),
                              request_parameters={"concurrency": 1, "same_prompt": False},
                              budget_exemption=states.REQUEST_BUDGET_EXEMPTION_STREAM_RESEND)
        if (index + 1) % len(specs):
            return
        section = build_comparison(run.config, run.records, include_rounds=False)
        run.emit("compare_variant_round", target.name, "pack_control", round=(index + 1) // len(specs),
                 rounds_planned=settings.rounds, rounds_completed=section["rounds_completed"], comparison=section)

    run.emit("compare_variant_started", target.name, "pack_control", rounds_planned=settings.rounds,
             questions=[settings.reference, *settings.questions])
    await run.group(target, client, ordered, "pack_control", count=len(ordered), checks=["correctness"],
                    after_request=round_finished)


def without_verdict(checks: list, section: dict) -> tuple[list, str]:
    """No pass/fail: only a blocked check (the target could not be used) is kept; overall is "skipped".

    A run in which requests were sent but none got a successful reply is "blocked" too.
    """
    result = [check for check in checks if check.status == "blocked" and check.required]
    failed = section["requests"]["recorded"] and not section["successful_replies"]
    return result, "blocked" if result or failed else "skipped"


# Results

def _median(values: list) -> float | None:
    values = [value for value in values if value is not None]
    return median(values) if values else None


def _tool_call_reply(record: Any) -> bool:
    """fixtures.tool_call_reply's rule: a call cut off by the output limit is not a tool-call reply."""
    return bool(record.tool_calls) and record.finish_reason != "length"


def _measures(record: Any, cache_reported: bool) -> dict:
    outcome = request_outcome(record)
    ok = outcome == "ok"
    tool_call = ok and _tool_call_reply(record)
    first = None
    # Reasoning that used up the output limit still had a measured first output (O6: either kind).
    if (ok or outcome == "budget_exhausted") and record.stream and not tool_call:
        first = min((value for value in (record.first_output_ms, record.first_reasoning_ms) if value is not None),
                    default=None)
    per_token = None
    if (first is not None and record.last_output_ms is not None and record.completion_tokens is not None
            and record.completion_tokens >= 2 and record.last_output_ms > first):
        per_token = (record.last_output_ms - first) / (record.completion_tokens - 1)
    cached = record.cached_prompt_tokens if ok else None
    if ok and cached is None and cache_reported:
        cached = 0  # the server reported cached tokens elsewhere in the run but omitted the field here
    tokens = record.input_tokens if ok else None
    return {"ok": ok, "tool_call": tool_call, "first_output_ms": first, "time_per_output_token_ms": per_token,
            "total_ms": record.elapsed_ms if ok else None, "input_tokens": tokens, "cached_tokens": cached,
            "uncached_input_tokens": tokens - cached if tokens is not None and cached is not None and cached <= tokens else None,
            "reasoning_tokens": record.reasoning_tokens if ok else None,
            "output_tokens": record.output_tokens if ok else None}


def _check(case: Any) -> str:
    return json.dumps([case.scorer, case.expected, case.rubric, case.schema_], sort_keys=True, default=str)


def _answers(records: list) -> dict:
    ok = [record for record in records if request_outcome(record) == "ok"]
    scored = [record for record in ok if record.score is not None]
    correct = sum(record.score is True for record in scored)
    return {"replies": len(records), "errors": len(records) - len(ok),
            "tool_call_replies": sum(_tool_call_reply(record) for record in ok),
            "scored": len(scored), "correct": correct, "not_scored": len(ok) - len(scored)}


def _answer_verdict(reference: Any, case: Any, ref: dict, other: dict) -> dict:
    if _check(reference) != _check(case):
        return {"verdict": "Different answer checks", "text": "Different answer checks"}
    if case.scorer == "none":
        return {"verdict": "Not checked", "text": "Not checked"}
    if not ref["scored"] or not other["scored"]:
        return {"verdict": "Unknown", "text": "Unknown"}
    mine, theirs = other["correct"] * ref["scored"], ref["correct"] * other["scored"]
    verdict = "More correct answers" if mine > theirs else "Fewer correct answers" if mine < theirs else "Same"
    counts = f"{other['correct']}/{other['scored']} vs {ref['correct']}/{ref['scored']}"
    return {"verdict": verdict, "text": f"{verdict} ({counts})"}


def _cache(pairs: list[tuple[dict, dict]], reported: bool) -> dict:
    if not reported:
        return {"reported": False, "differed": None, "rounds": None, "text": CACHE_NOT_REPORTED}
    def reused(values: dict) -> bool | None:  # more than half of the input tokens came from the cache
        cached, tokens = values["cached_tokens"], values["input_tokens"]
        return None if cached is None or not tokens else cached * 2 > tokens

    usable = [(reused(ref), reused(other)) for ref, other in pairs]
    usable = [(ref, other) for ref, other in usable if ref is not None and other is not None]
    differed = sum(ref != other for ref, other in usable)
    return {"reported": True, "differed": differed, "rounds": len(usable),
            "text": f"Cache reuse differed in {differed} of {len(usable)} rounds"}


def build_comparison(config: Any, records: list, *, judging: dict | None = None, include_rounds: bool = True) -> dict:
    """The comparison section stored in report.json (pure: config + request records)."""
    from .question_stack import stack_details
    from .reporting import _without_answer_excerpts

    settings = config.compare_variant
    target = config.targets[0]
    cases = {case.fixture_id: case for case in config.request_pack.cases}
    order = [settings.reference, *settings.questions]
    by_round: dict[int, dict[str, Any]] = defaultdict(dict)
    for record in records:
        number, name = record.workload.get("compare_round"), record.workload.get("case_id")
        if record.target == target.name and isinstance(number, int) and name in cases:
            by_round[number][name] = record  # a request resent without streaming replaces the failed one
    complete = [number for number in sorted(by_round) if len(by_round[number]) == len(order)
                and all(record.status != "cancelled" for record in by_round[number].values())]
    reported = any(record.cached_prompt_tokens is not None for rows in by_round.values() for record in rows.values())
    measured = {number: {name: _measures(record, reported) for name, record in rows.items()}
                for number, rows in by_round.items()}
    variants = len(settings.questions)
    reference = cases[settings.reference]
    dumped = {name: case.model_dump(mode="json", by_alias=True) for name, case in cases.items()}
    answers = {name: _answers([by_round[number][name] for number in complete]) for name in order}
    rows = []
    for name in order:
        values = [measured[number][name] for number in complete]
        counts = answers[name]
        check = cases[name].scorer
        row = {"question": name, "reference": name == settings.reference,
               "changes": None if name == settings.reference else variant_changes(dumped[settings.reference], dumped[name]),
               "stack": stack_details(cases[name]), "answer_check": check,
               "answers": {**counts, "text": "Not checked" if check == "none" else f"{counts['correct']}/{counts['scored']} correct"
                           + (f" · {counts['not_scored']} not scored" if counts["not_scored"] else "")},
               **{key: _median([value[key] for value in values]) for key in
                  ("first_output_ms", "time_per_output_token_ms", "total_ms", "input_tokens")},
               "uncached_input_tokens": _median([value["uncached_input_tokens"] for value in values]) if reported else None,
               "reasoning_tokens": _median([value["reasoning_tokens"] for value in values]),
               "verdicts": None}
        if name != settings.reference:
            pairs = [(measured[number][settings.reference], measured[number][name]) for number in complete]
            row["verdicts"] = {
                "first_output": timing_verdict([(ref["first_output_ms"], other["first_output_ms"]) for ref, other in pairs], variants),
                "time_per_output_token": timing_verdict([(ref["time_per_output_token_ms"], other["time_per_output_token_ms"])
                                                         for ref, other in pairs], variants),
                "answers": _answer_verdict(reference, cases[name], answers[settings.reference], counts),
                "cache": _cache(pairs, reported)}
        rows.append(row)
    rounds = []
    for number in sorted(by_round) if include_rounds else ():
        entries = sorted(by_round[number].items(), key=lambda item: item[1].workload.get("compare_position", 0))
        results = []
        for name, record in entries:
            values = measured[number][name]
            message = record.score_message
            outcome = request_outcome(record)
            error = (None if values["ok"] else REASONING_BUDGET_ERROR if outcome == "budget_exhausted"
                     else record.error or record.status)
            results.append({
                "question": name, "position": record.workload.get("compare_position"), "request_id": record.id,
                "outcome": outcome, "error": error,
                "resent_without_streaming": bool(record.workload.get("compare_resent")),
                "reply_saved": settings.save_answers, "reply_received": bool(record.output or record.tool_calls),
                "reply": record.output if settings.save_answers else None,
                "tool_calls": record.tool_calls if settings.save_answers else [],
                "answered_with_tool_call": values["tool_call"], "score": record.score,
                "score_message": message if settings.save_answers or not message else _without_answer_excerpts(message),
                "finish_reason": record.finish_reason,
                **{key: values[key] for key in ("first_output_ms", "time_per_output_token_ms", "total_ms", "input_tokens",
                                                "cached_tokens", "uncached_input_tokens", "output_tokens",
                                                "reasoning_tokens")}})
        rounds.append({"round": number, "complete": number in complete, "order": [name for name, _ in entries],
                       "results": results})
    plural = "variant" if variants == 1 else "variants"
    recorded = [record for rows in by_round.values() for record in rows.values()]
    successful = sum(request_outcome(record) == "ok" for record in recorded)
    rounds_text = f"{len(complete)} of {settings.rounds} rounds completed"
    if recorded and not successful:
        rounds_text = f"{NO_SUCCESSFUL_REPLIES} · {rounds_text}"
    resent = sum(bool(record.workload.get("compare_resent")) for record in records
                 if record.target == target.name)
    section = {
        "version": 1, "kind": KIND, "label": LABEL,
        "title": f"{LABEL}: {settings.reference} vs {variants} {plural} · {target.name} · {settings.rounds} rounds",
        "target": target.name, "model": target.model, "reference": settings.reference, "questions": order,
        "variants": variants, "rounds_planned": settings.rounds, "rounds_completed": len(complete),
        "rounds_text": rounds_text, "successful_replies": successful,
        "not_streamed": None if not resent else (
            f"The server cannot stream: {resent} request{'s' if resent != 1 else ''} resent without streaming; "
            "first output and time per output token are not measured"),
        "save_answers": settings.save_answers, "alpha": alpha_for(variants), "minimum_rounds": minimum_rounds(variants),
        "cache_reported": reported, "requests": {"planned": settings.rounds * len(order),
                                                 "recorded": sum(len(rows) for rows in by_round.values())},
        "judge_requests": None if judging is None else {
            key: judging.get(source) for key, source in (("planned", "judge_calls_total"),
                                                         ("completed", "judge_calls_completed"),
                                                         ("errors", "judge_calls_errors"))},
        "definitions": DEFINITIONS, "rows": rows}
    if include_rounds:
        section["rounds"] = rounds
    return section


# Text

def _fixed(value: float, digits: int) -> str:
    """Round the shortest decimal form half away from zero, with thousands separators, as the UI's
    toLocaleString does (so 1.005 is 1.01 in both)."""
    return f"{Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP):,f}"


def ms_digits(value: float) -> int:
    """Decimals for a duration (the same rule as compareDigits in run-view.mjs): none from 100 ms, one from
    10 ms, two from 1 ms, and two significant digits below 1 ms so a sub-millisecond value never prints as 0."""
    size = abs(value)
    if size >= 100:
        return 0
    if size >= 10:
        return 1
    if size >= 1 or size == 0:
        return 2
    return 1 - math.floor(math.log10(size))


def _ms(value: float | None) -> str:
    return NOT_MEASURED if value is None else f"{_fixed(value, ms_digits(value))} ms"


def _signed_ms(value: float | None) -> str:
    if value is None:
        return NOT_MEASURED
    if value and abs(value) < 0.01:
        return "<0.01 ms"  # a sign and digits this small are noise; the same as compareSigned in run-view.mjs
    return ("+" if value > 0 else "\u2212" if value < 0 else "") + _ms(abs(value))


def _tokens(value: float) -> str:
    return _fixed(value, 0)


def _token_count(value: float) -> str:
    text = _tokens(value)
    return f"{text} {'token' if text == '1' else 'tokens'}"


def _verdict_line(title: str, verdict: dict) -> str:
    text = verdict["verdict"] + (f" ({verdict['reason']})" if verdict["reason"] else "")
    return " · ".join([f"{title}: {text}", verdict["won"],
                       f"median difference {_signed_ms(verdict['median_difference_ms'])}"])


def _reply_text(result: dict) -> str:
    if result["outcome"] in NOT_RECEIVED_OUTCOMES:
        return f"Cancelled ({result['error']}) · {NOT_RECEIVED}" if result["error"] else f"Cancelled · {NOT_RECEIVED}"
    if result["outcome"] == "budget_exhausted":
        return f"Error: {result['error']} · {REASONING_BUDGET}"
    if result["error"]:
        if not result["reply_received"]:
            return f"Error: {result['error']} · {NOT_RECEIVED}"
        return f"Error: {result['error']}" + ("" if result["reply_saved"] else f" · {REPLY_NOT_SAVED}")
    if not result["reply_saved"]:
        return REPLY_NOT_SAVED
    if result["tool_calls"]:
        calls = ", ".join(f"{call.get('function', {}).get('name', '')}({call.get('function', {}).get('arguments', '')})"
                          for call in result["tool_calls"])
        # A call cut off by the output limit is shown, calls first as in the UI, but is not a tool-call reply.
        text = (f"Answered with a tool call: {calls}" if result["answered_with_tool_call"]
                else f"Tool call cut off at the output limit: {calls}")
        return text + (" · Reply: " + json.dumps(result["reply"], ensure_ascii=False) if result["reply"] else "")
    return "Reply: " + json.dumps(result["reply"] or "", ensure_ascii=False)


def comparison_lines(section: dict, *, replies: bool = False) -> list[str]:
    """Plain-text results for ``giraffe report`` and ``giraffe compare-variant``."""
    lines = [section["title"], section["rounds_text"] + " · " + (
        "cached tokens reported" if section["cache_reported"] else CACHE_NOT_REPORTED)]
    if section.get("not_streamed"):
        lines.append(section["not_streamed"] + ".")
    lines.append(f"Timing verdicts need at least {section['minimum_rounds']} counted rounds "
                 f"(sign test at {section['alpha']:.3g} per question).")
    for row in section["rows"]:
        lines.append("")
        changes = row["changes"]["summary"] if row["changes"] else []
        lines.append(row["question"] + (" (reference)" if row["reference"] else
                                        " · " + (", ".join(changes) if changes else "no changes")))
        answers = row["answers"]
        detail = [f"Answers: {answers['text']}"]
        if answers["errors"]:
            detail.append(f"{answers['errors']} error{'s' if answers['errors'] != 1 else ''}")
        if answers["tool_call_replies"]:
            detail.append(f"{answers['tool_call_replies']} answered with a tool call")
        if row["verdicts"]:
            detail.append(row["verdicts"]["answers"]["text"])
        lines.append("  " + " · ".join(detail))
        medians = [f"first output {_ms(row['first_output_ms'])}",
                   f"per output token {_ms(row['time_per_output_token_ms'])}", f"total {_ms(row['total_ms'])}"]
        if row["input_tokens"] is not None:
            medians.append(f"input {_token_count(row['input_tokens'])}")
        if row["uncached_input_tokens"] is not None:
            medians.append(f"uncached {_token_count(row['uncached_input_tokens'])}")
        if row["reasoning_tokens"] is not None:
            medians.append(f"reasoning {_token_count(row['reasoning_tokens'])}")
        lines.append("  Median: " + " · ".join(medians))
        if row["verdicts"]:
            lines.append("  " + _verdict_line("Time to first output", row["verdicts"]["first_output"]))
            lines.append("  " + _verdict_line("Time per output token", row["verdicts"]["time_per_output_token"]))
            lines.append("  " + row["verdicts"]["cache"]["text"])
    if replies:
        for item in section.get("rounds", []):
            lines.append("")
            lines.append(f"Round {item['round']}" + ("" if item["complete"] else " (not completed)") + ": "
                         + ", ".join(item["order"]))
            for result in item["results"]:
                score = ("cancelled" if result["outcome"] in NOT_RECEIVED_OUTCOMES else
                         {True: "correct", False: "not correct"}.get(result["score"], "not scored"))
                lines.append(f"  [{result['position']}] {result['question']} · {score} · first output "
                             f"{_ms(result['first_output_ms'])} · total {_ms(result['total_ms'])}")
                lines.append("      " + _reply_text(result))
    return lines
