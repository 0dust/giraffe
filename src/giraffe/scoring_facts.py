"""Bounded, private scoring evidence for saved-report availability explanations."""
import hashlib
import json
from collections import Counter
from typing import Any


SCORERS = frozenset({"none", "exact", "contains", "choice", "json", "tool", "judge", "label"})
TOOL_REQUEST_OPTIONS = frozenset({"tools", "tool_choice", "parallel_tool_calls"})
# Match explicit input truncation, allowed output and stop conditions.
# Sampling settings and response telemetry can vary for the same task.
_RESPONSE_CONSTRAINTS = TOOL_REQUEST_OPTIONS | {
    "allowed_token_ids", "bad_words", "grammar", "guided_choice", "guided_decoding_backend", "guided_grammar",
    "guided_json", "guided_regex", "guided_whitespace_pattern", "json_schema", "regex", "response_format",
    "stop", "stop_token_ids", "structural_tag", "structured_outputs", "truncate_prompt_tokens", "truncation_side",
}


def stop_in_output(options: dict[str, Any]) -> Any:
    value = options.get("include_stop_str_in_output")
    return False if value is None else value


def response_constraint_digest(options: dict[str, Any]) -> str:
    """Fingerprint options that can change the accepted or returned answer."""
    selected = {key: value for key, value in options.items() if key in _RESPONSE_CONSTRAINTS and value is not None}
    if selected.get("stop") or selected.get("stop_token_ids"):
        selected["include_stop_str_in_output"] = stop_in_output(options)
    if "truncate_prompt_tokens" not in selected:
        selected.pop("truncation_side", None)
    return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def _score_message_code(message):
    from .fixtures import REASONING_WITHOUT_ANSWER, REFUSAL_SCORE_MESSAGE, TRUNCATED_ANSWER
    messages = {TRUNCATED_ANSWER: "truncated", REASONING_WITHOUT_ANSWER: "reasoning_only",
                      "AI judgment pending.": "pending", "Answer not scored: request did not complete validly.": "invalid_request",
                      "AI judge panel tied": "tied", "AI judge evaluation incomplete": "incomplete",
                      REFUSAL_SCORE_MESSAGE: "refused"}
    return messages.get(message)


def _judge_error_category(error):
    from .states import JUDGE_VOTE_ERROR_REASONS

    return error if error in JUDGE_VOTE_ERROR_REASONS else "other"


def _bounded(facts):
    """Apply the same whitelist to transient aggregation facts and raw records."""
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
                                  {"truncated", "reasoning_only", "pending", "invalid_request", "tied", "incomplete", "refused"} else None,
            "evaluation_error": facts.get("evaluation_error") if facts.get("evaluation_error") in
                                {"schema_recursion", "tool_evaluation_budget"} else None}


def scoring_facts(record) -> dict:
    """Keep categories only, never inputs, answer text, judge reasons or endpoints."""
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
            "score_message_code": _score_message_code(record.score_message),
            "evaluation_error": record.evaluation_error if record.evaluation_error in
                                {"schema_recursion", "tool_evaluation_budget"} else None}


def _cause(record, facts, config):
    from . import states
    if record.status != states.REQUEST_COMPLETED or not record.valid:
        return "invalid_reply", None
    if facts["evaluation_error"]:
        return "evaluation_error", facts["evaluation_error"]
    scorer, message = facts["scorer"], facts["score_message_code"]
    # A must_not_contain list is an answer check of its own, even without a positive scorer.
    if (scorer is None or (scorer == "none" and not facts["forbidden"])
            or (not facts["expected"] and scorer in {"exact", "contains", "choice", "judge", "label"})):
        return "no_expected", None
    if message in {"truncated", "reasoning_only"}:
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
