"""Identify the question behind a graded answer, so saved runs can be compared."""
from __future__ import annotations

import hashlib
import json

from .models import RequestRecord

# Bump the relevant entries when grading semantics change, including shared
# preprocessing. Choice revision 2 accepts an option letter followed by text
# (#366). "none" applies only to forbidden-text checks without a positive scorer.
# states.ANSWER_SCORING_VERSION covers repeated text at the output cap, which
# affects only runs that contain such replies.
GRADING_VERSIONS = {
    "none": 1, "exact": 1, "contains": 1, "choice": 2,
    "json": 1, "tool": 1, "judge": 1, "label": 1,
}


def question_version(record: RequestRecord) -> str | None:
    """Digest what was asked and what counts as correct."""
    evaluation = record.evaluation
    if not record.answer_checked or evaluation is None:
        return None
    asked = evaluation.messages
    if record._generated_question:
        # Generated prompts start with a nonce and filler that differ in every run.
        start, facts = record._generated_question
        asked = {**facts, "text": evaluation.messages[0]["content"][start:]}
    answer = evaluation.model_dump(mode="json", exclude={"messages"})
    if evaluation.scorer in ("exact", "contains"):
        answer["expected"] = " ".join(str(evaluation.expected).split())
    if evaluation.must_not_contain:
        answer["must_not_contain"] = sorted(evaluation.must_not_contain)
    return hashlib.sha256(json.dumps([asked, answer], sort_keys=True).encode()).hexdigest()
