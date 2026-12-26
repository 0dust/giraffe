"""Private task identity for comparing saved answer observations."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from .scoring_facts import normalize_answer_text, strict_exact

if TYPE_CHECKING:
    from .models import EvaluationEvidence, RequestRecord, RequestSpec

# Bump the relevant entries when grading semantics change, including shared
# preprocessing. Choice revision 2 accepts an option letter followed by text
# (#366). "none" applies only to forbidden-text checks without a positive scorer.
GRADING_VERSIONS = {
    "none": 1, "exact": 1, "contains": 1, "choice": 2,
    "json": 1, "tool": 1, "judge": 1, "label": 1,
}


def _digest(version: str, payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(f"{version}:{encoded}".encode("ascii")).hexdigest()


def bind_generated_question(spec: RequestSpec, *, start: int, **facts: str | int) -> None:
    """The meaningful text is a suffix of the one generated user message."""
    spec._question_input = (start, facts, dict(spec.messages[0]))


def finalize_question_version(record: RequestRecord) -> RequestRecord:
    """Finalize fresh scored evidence after measured work has finished."""
    pending = record._pending_question_version
    record._pending_question_version = None
    evaluation = record.evaluation
    if pending is None or evaluation is None or {"question_version", "question_input"} & record.model_fields_set:
        return record
    logical = None
    if pending is not True:
        start, facts, message = pending
        if evaluation.messages == [message]:
            logical = {"facts": facts, "user": message["content"][start:]}
    version = _question_version(evaluation, record.workload, logical)
    if version is not None:
        if logical is not None:
            binding = _generated_binding(version, evaluation, record.workload)
            if binding is None:
                return record
            record.question_input = binding
        record.question_version = version
    return record


def _generated_binding(version: str, evaluation: EvaluationEvidence, workload: dict[str, Any]) -> str | None:
    """Bind the logical question version to the exact saved input and answer."""
    wire_version = _question_version(evaluation, workload, None)
    if wire_version is None:
        return None
    return _digest("question-wire-binding-v1", [version, wire_version])


def _question_version(
    evaluation: EvaluationEvidence,
    workload: dict[str, Any],
    logical_input: dict[str, Any] | None,
) -> str | None:
    if (not evaluation.messages or evaluation.scorer not in GRADING_VERSIONS
            or "expected_provided" not in evaluation.model_fields_set):
        return None
    if not evaluation.expected_provided and evaluation.expected is not None:
        return None
    if evaluation.expected_provided and "expected" not in evaluation.model_fields_set:
        return None
    if evaluation.scorer == "none" and evaluation.must_not_contain is None:
        return None
    try:
        input_content = {"messages": evaluation.messages} if logical_input is None else {"generated": logical_input}
        answer = {
            "scorer": evaluation.scorer,
            "schema": evaluation.schema_,
            "rubric": evaluation.rubric,
            "must_not_contain": (sorted(evaluation.must_not_contain)
                                 if evaluation.must_not_contain is not None else None),
            "tool_expectation": (evaluation.tool_expectation.model_dump(mode="json")
                                 if evaluation.tool_expectation else None),
        }
        if evaluation.scorer == "exact":
            answer["strict_exact"] = strict_exact(workload)
        if evaluation.expected_provided:
            expected = evaluation.expected
            answer["expected"] = (normalize_answer_text(str(expected))
                                  if evaluation.scorer in {"exact", "contains"} else expected)
        return _digest("question-version-v1", {"input": input_content, "answer": answer})
    except (ValueError, TypeError, RecursionError):
        return None


def validated_question_version(record: RequestRecord) -> str | None:
    """Verify the saved version against the available question and scoring input."""
    version, evaluation = record.question_version, record.evaluation
    if version is None or evaluation is None:
        return None
    if "question_input" in record.model_fields_set:
        binding = _generated_binding(version, evaluation, record.workload)
        return version if binding is not None and binding == record.question_input else None
    return version if _question_version(evaluation, record.workload, None) == version else None
