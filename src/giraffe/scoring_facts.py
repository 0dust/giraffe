"""Bounded, private scoring evidence for saved-report availability explanations."""
import hashlib
import json
from collections import Counter
from typing import Any


SCORERS = frozenset({"none", "exact", "contains", "choice", "json", "tool", "judge", "label"})

# These options may change the reply to the same task. Any other option, including one
# Giraffe does not know, can constrain the question or the allowed answers.
_EXECUTION_OPTIONS = frozenset({
    "model", "messages", "stream", "max_tokens", "max_completion_tokens", "n",
    "min_tokens", "min_new_tokens", "max_new_tokens", "ignore_eos",
    "stop", "stop_token_ids", "include_stop_str_in_output", "stop_regex",
    "temperature", "top_p", "top_k", "min_p", "typical_p", "seed",
    "frequency_penalty", "presence_penalty", "repetition_penalty",
    "logprobs", "top_logprobs", "prompt_logprobs", "return_token_ids", "return_prompt_text",
    "cache_salt", "prompt_cache_key", "prompt_cache_retention",
})
_STREAM_TELEMETRY_OPTIONS = frozenset({"include_usage", "continuous_usage_stats", "include_obfuscation"})


def _schema_order(value: Any) -> Any:
    """Keep the order of schema properties, which can determine the generated text."""
    if isinstance(value, dict):
        return {key: [[name, _schema_order(item)] for name, item in child.items()]
                if key == "properties" and isinstance(child, dict) else _schema_order(child)
                for key, child in value.items()}
    return [_schema_order(item) for item in value] if isinstance(value, list) else value


def response_constraint_digest(options: dict[str, Any]) -> str:
    """Fingerprint the options that define the task, as sent. "-" means there were none."""
    selected = {key: value for key, value in options.items() if key not in _EXECUTION_OPTIONS and value is not None}
    if "truncate_prompt_tokens" not in selected:
        selected.pop("truncation_side", None)
    if isinstance(stream_options := selected.get("stream_options"), dict):
        selected["stream_options"] = {key: value for key, value in stream_options.items()
                                      if key not in _STREAM_TELEMETRY_OPTIONS}
        if not selected["stream_options"]:
            del selected["stream_options"]
    if not selected:
        return "-"
    return hashlib.sha256(json.dumps(_schema_order(selected), sort_keys=True).encode()).hexdigest()


def _score_message_code(message):
    from .fixtures import REFUSAL_SCORE_MESSAGE
    messages = {"AI judgment pending.": "pending", "Answer not scored: request did not complete validly.": "invalid_request",
                      "AI judge panel tied": "tied", "AI judge evaluation incomplete": "incomplete",
                      REFUSAL_SCORE_MESSAGE: "refused"}
    return messages.get(message)


def _judge_error_category(error):
    from .states import JUDGE_VOTE_ERROR_REASONS

    return error if error in JUDGE_VOTE_ERROR_REASONS else "other"


def _bounded(facts):
    """Apply the same whitelist to transient aggregation facts and raw records."""
    from .reason_codes import SCORE_CODES
    errors = facts.get("judge_errors")
    errors = errors if isinstance(errors, list) else []
    votes = facts.get("judge_votes")
    return {"scorer": facts.get("scorer") if facts.get("scorer") in SCORERS else None,
            "expected": bool(facts.get("expected")),
            "forbidden": facts.get("forbidden") is True,
            "judgement": facts.get("judgement") if facts.get("judgement") in {"pass", "fail", "inconclusive"} else None,
            "judge_errors": sorted({_judge_error_category(error) for error in errors if isinstance(error, str)}),
            "judge_votes": max(0, min(votes, 8)) if isinstance(votes, int) else 0,
            "score_message_code": facts.get("score_message_code") if facts.get("score_message_code") in
                                  SCORE_CODES | {"pending", "invalid_request", "tied", "incomplete", "refused", "tool_call"} else None,
            "evaluation_error": facts.get("evaluation_error") if facts.get("evaluation_error") in
                                {"schema_recursion", "tool_evaluation_budget"} else None}


def scoring_facts(record) -> dict:
    """Keep categories only, never inputs, answer text, judge reasons or endpoints."""
    from .reason_codes import SCORE_CODES
    evaluation, judgement = record.evaluation, record.judgement
    cached = record.workload.get("_scoring")
    if evaluation is None and judgement is None and isinstance(cached, dict):
        return _bounded(cached)
    scorer = evaluation.scorer if evaluation else None
    return {"scorer": scorer if scorer in SCORERS else None,
            "expected": bool(evaluation and evaluation.expected_provided),
            "forbidden": bool(evaluation and evaluation.must_not_contain is not None),
            "judgement": judgement.status if judgement else None,
            "judge_errors": sorted({_judge_error_category(vote.error_category)
                                    for vote in judgement.votes if vote.status == "error"}) if judgement else [],
            "judge_votes": len(judgement.votes) if judgement else 0,
            "score_message_code": "tool_call" if record.tool_call_reply else record.score_code if record.score_code in SCORE_CODES
                                  else _score_message_code(record.score_message),
            "evaluation_error": record.evaluation_error if record.evaluation_error in
                                {"schema_recursion", "tool_evaluation_budget"} else None}


def _cause(record, facts, config):
    from . import states
    from .reason_codes import SCORE_CODES
    if record.status != states.REQUEST_COMPLETED or not record.valid:
        return "invalid_reply", None
    if facts["evaluation_error"]:
        return "evaluation_error", facts["evaluation_error"]
    scorer, message = facts["scorer"], facts["score_message_code"]
    # A must_not_contain list is an answer check of its own, even without a positive scorer.
    if (scorer is None or (scorer == "none" and not facts["forbidden"])
            or (not facts["expected"] and scorer in {"exact", "contains", "choice", "judge", "label"})):
        return "no_expected", None
    if message in SCORE_CODES or message == "tool_call":
        return message, None
    if scorer == "judge":
        # An absent config in older/synthetic reports cannot negate recorded votes.
        if "judging" in config and not config["judging"].get("judges"):
            return "judge_not_configured", None
        if facts["judgement"] is None and message == "pending":
            return "judging_not_run", None
        if facts["judgement"] == "inconclusive":
            if facts["judge_votes"] == 0:
                return "judge_skipped", None
            if message == "tied":
                return "judge_tied", None
            if facts["judge_errors"]:
                return "judge_error", facts["judge_errors"][0]
            return "judge_inconclusive", None
    return "unscored_other", None


def scoring_gap(f, check):
    """Explain the dominant recorded reason valid replies have no score."""
    from . import states
    from .availability import Explanation

    facts = getattr(f, "scoring", None)
    if facts is None:
        facts = [scoring_facts(r) for r in f.good]
    relevant = [(r, fact) for r, fact in zip(f.good, facts)
                if check not in {"json", "tools"} or check in r.check_ids]
    pairs = [(r, fact) for r, fact in relevant if r.score is None]
    if not pairs:
        if check in {"json", "tools"}:
            name = {"json": "JSON correctness", "tools": "Tool-call correctness"}[check]
            return Explanation("data_missing", f"{name} has no scored replies in this window.",
                               f"Open the {name} results and fix the failing requests, then rerun.")
        return None
    classified = [(fact, _cause(r, fact, f.config)) for r, fact in pairs]
    cause, count = Counter(item[0] for _, item in classified).most_common(1)[0]
    categories = Counter(category for fact, (kind, category) in classified if kind == cause
                         for category in (fact["judge_errors"] if cause == "judge_error" else [category])
                         if category is not None)
    category = categories.most_common(1)[0][0] if categories else None
    n = f"{count}/{len(relevant)}"
    from .run_evidence import stop_ends_phase, run_stop_action
    stop = getattr(f, "run_stop", None)
    # A recorded judging interruption (e.g. memory after a deadline latched) explains unjudged replies.
    stop = getattr(f, "judging_stop", stop if stop_ends_phase(stop, "judging") else None)
    pending_reason = (f"{n} replies were never judged: {stop[1]}" if stop else
                      f"{n} replies were never judged: judging was pending or cancelled when the run ended.")
    pending_action = "Rerun judging; check judging.max_duration_seconds allows the judge phase to finish."
    if stop:
        pending_action = run_stop_action(stop[0])
    elif getattr(f, "report", None) and f.report.observations.get("judging", {}).get("stop_reason") == states.JUDGING_STOP_PHASE_DEADLINE:
        pending_reason = f"{n} replies were never judged: the judge phase reached its duration limit."
        pending_action = "Raise judging.max_duration_seconds, then rerun."
    table = {
        "no_expected": ("not_configured", f"{n} valid replies have no expected answer or scorer, so they could not be scored.",
                        "Add expected answers with a request pack (--request-pack PATH) or custom fixtures (--fixtures), then rerun Answer correctness."),
        "judge_not_configured": ("not_configured", f"{n} replies need an AI judge, but no judge endpoint is configured.",
                                 "Add a judge (judging.judges: name, url, model) and rerun."),
        "judge_inconclusive": ("data_missing", f"{n} replies were judged but the AI judge panel was inconclusive; the expected answer was recorded, so none of them has a verdict.",
                               "Open the judge votes in the request evidence; raise judging.max_output_tokens or add a judge (judging.judges)."),
        "judge_skipped": ("data_missing", f"{n} replies have no verdict because the AI judge panel recorded no votes.",
                           "Open the judge votes in the request evidence and rerun judging."),
        "judge_tied": ("data_missing", f"{n} replies got a tied AI judge panel, so no verdict was recorded.",
                       "Add an odd number of judges (judging.judges) and rerun."),
        "judging_not_run": ("data_missing", pending_reason, pending_action),
        "truncated": ("data_missing", f"{n} replies were cut off by the output limit before a complete answer, so they could not be scored.",
                      "Raise Output cap (--max-output-tokens) and rerun."),
        "reasoning_only": ("data_missing", f"{n} replies contain only reasoning and no final answer, so they could not be scored.",
                           "Raise Output cap (--max-output-tokens) so the model can finish reasoning and answer."),
        "tool_call": ("not_applicable", f"{n} replies were tool calls, and Must not contain alone cannot check them, so they were not scored.",
                      "Add an answer check to the question, or change it so that the model answers in text."),
        "repeated_text": ("data_missing", f"{n} replies repeated text until the output limit, so they could not be scored.",
                          "Check the chat template, stop sequences and sampling settings (for example repetition_penalty in request_options), then rerun."),
        "evaluation_error": ("data_missing", f"{n} replies were not scored because the scorer hit its evaluation limit ({category}); this is not a wrong answer.",
                             "Simplify the JSON schema or tool expectation and rerun."),
        "invalid_reply": ("data_missing", f"{n} replies were invalid, so they could not be scored.", "Fix the failing requests first (see Outcomes)."),
        "unscored_other": ("unknown", f"Giraffe recorded no score for {n} valid replies and no scorer reason.", "Open the request evidence for this workload.")}
    if cause == "judge_error":
        labels = {
            states.JUDGE_VOTE_ERROR_TIMEOUT: "timed out",
            states.JUDGE_VOTE_ERROR_CANCELLED: "cancelled",
            states.JUDGE_VOTE_ERROR_TRUNCATED_RESPONSE: "truncated",
            states.JUDGE_VOTE_ERROR_INVALID_COMPLETION: "invalid verdict",
            states.JUDGE_VOTE_ERROR_INVALID_VERDICT: "invalid verdict",
            states.JUDGE_VOTE_ERROR_PHASE_DEADLINE: "not run",
            states.JUDGE_VOTE_ERROR_NOT_EVALUATED: "not run",
        }
        label = labels.get(category, "endpoint error")
        actions = {
            states.JUDGE_VOTE_ERROR_TIMEOUT: "Raise judging.request_timeout_seconds or judging.max_duration_seconds, then rerun.",
            states.JUDGE_VOTE_ERROR_TRUNCATED_RESPONSE: "Raise judging.max_output_tokens, then rerun.",
            states.JUDGE_VOTE_ERROR_INVALID_COMPLETION: "Use a judge model that answers with the required verdict JSON (judging.judges).",
            states.JUDGE_VOTE_ERROR_INVALID_VERDICT: "Use a judge model that answers with the required verdict JSON (judging.judges).",
            states.JUDGE_VOTE_ERROR_PHASE_DEADLINE: "Raise judging.max_duration_seconds, then rerun.",
            states.JUDGE_VOTE_ERROR_NOT_EVALUATED: "Raise judging.max_duration_seconds, then rerun.",
            states.JUDGE_VOTE_ERROR_CANCELLED: pending_action,
        }
        result = ("data_missing", f"{n} replies have no verdict because the judge call failed ({label}).",
                  actions.get(category, "Check the judge endpoint and credentials (judging.judges), then rerun."))
    else:
        result = table[cause]
    return Explanation(*result, phase="judging")
