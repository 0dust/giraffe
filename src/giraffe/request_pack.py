"""Portable operator cases compiled into the existing request/scoring contract."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .models import (JUDGE_PROMPT_VERSION, JUDGE_VOTING_RULE,
                     RequestPack, RequestPackCase, RequestSpec, RunConfig)
from .pack_results import CACHE_NOTE
from .message_content import content_text, without_images
from .question_data import parse_request_pack, read_question_bytes
from .question_stack import message_chars, question_images, tools_chars

CASE_SELECTOR_VERSION = "largest-remainder-v1"
CONTROL_POLICY = "one-serial-request-per-case-v1"
INPUT_RETENTION_NOTICE = (
    "Requests and expected answers are saved with the run. For images, only the type, size and SHA-256 are saved. "
    "Response retention applies only to model outputs."
)


def load_request_pack(path: str | Path) -> RequestPack:
    """Read once and embed the validated contents; execution never needs this path."""
    try:
        with Path(path).open("rb") as handle:
            raw = read_question_bytes(handle, "request pack")
        return parse_request_pack(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Cannot read request pack: expected a local UTF-8 JSON file") from error

JUDGING_NOTICE = ("AI judging runs after target traffic. Messages (without images), golden answers and generated answers "
                  "are sent to every configured judge.")


def pack_warnings(pack: RequestPack) -> list[str]:
    """Flag weak answer evidence without rejecting intentional copy/extraction cases."""
    return [f"Case {case.fixture_id!r}: expected text appears verbatim in its messages"
            + ("." if case.must_not_contain else "; an echo would pass.")
            for case in pack.cases if case.scorer in {"exact", "contains"}
            and any(case.expected in content_text(message.content) for message in case.messages)]


def active_pack(config: RunConfig) -> bool:
    return (config.request_source == "request_pack" and config.request_pack is not None
            and bool({"load", "correctness"}.intersection(config.checks)))


def pack_settings(config: RunConfig) -> dict[str, Any]:
    """Read-only request settings for the dataset correctness panel."""
    cases = config.request_pack.cases if config.request_pack else []
    active = "correctness" in config.checks and bool(cases)
    consumer = "load" if "load" in config.checks else "correctness"
    effective = config.effective_check(consumer)
    parallelism = config.inherited_concurrency(config.default_concurrency)
    shared = consumer if active and consumer == "load" else None

    def source(field):
        if consumer == "load" and field == "request_timeout_seconds":
            return "load_test.request_timeout_seconds"
        options = config.test_options.get(consumer)
        return (f"test_options.{consumer}.{field}" if field in effective and options
                and getattr(options, field, None) is not None else field)

    output_source = source("max_output_tokens")
    output_limit = effective.get("max_output_tokens", config.max_output_tokens)
    execution = {
        "active": active,
        "quiet_requests": len(cases) if active else 0,
        "quiet_concurrency": 1,
        "repeated_requests": (None if shared else max(len(cases), parallelism)) if active else 0,
        "shared_with": shared,
        "concurrency": {"value": None if shared else parallelism,
                        "source": "load_test" if shared else "default_concurrency",
                        "limited_by": "concurrency" if not shared and parallelism < config.default_concurrency else None},
        "request_timeout_seconds": {"value": effective.get("request_timeout_seconds", config.request_timeout_seconds),
                                    "source": source("request_timeout_seconds")},
        "max_output_tokens": {"value": output_limit, "source": output_source},
        "case_output_limits": [{"fixture_id": case.fixture_id,
                                "value": case.max_tokens if case.max_tokens is not None else output_limit,
                                "source": f"request_pack.cases.{index}.max_tokens" if case.max_tokens is not None else output_source}
                               for index, case in enumerate(cases)],
    }
    return {
        "read_only": True,
        "concurrency": parallelism,
        "fields": ["default_concurrency", "max_output_tokens", "request_timeout_seconds"],
        "explanation": "Execution metadata separates serial individual requests from repeated traffic. default_concurrency applies only to a separate repeated pass; shared Load test traffic uses its own settings. Per-case output limits override request defaults.",
        "execution": execution,
    }


def pack_specs(config: RunConfig) -> list[RequestSpec]:
    if not active_pack(config):
        return []
    return _case_specs(config, sorted(config.request_pack.cases, key=lambda case: case.fixture_id))


def restart_first_spec(config: RunConfig) -> RequestSpec | None:
    """The saved question chosen as the first request after a restart, or None for the built-in readiness request.

    It is sent exactly as the question is sent in a test, but it measures the restart: it has no answer check.
    Scoring, judging and baseline checks find a question's requests by their ``pack:<ID>`` fixture ID, and a
    question ID may itself start with ``pack:``, so this request has a prefix of its own.
    """
    if config.restart_first_case is None:
        return None
    case = next(case for case in config.request_pack.cases if case.fixture_id == config.restart_first_case)
    return _case_specs(config, [case])[0].model_copy(update={
        "fixture_id": f"restart:{case.fixture_id}", "scorer": "none", "expected": None, "expected_provided": False,
        "rubric": None, "schema_": None, "must_not_contain": None})


def sends_restart_first_case(config: RunConfig) -> bool:
    return config.restart_target is not None and config.restart_first_case is not None


def restart_first_settings(config: RunConfig) -> dict[str, Any] | None:
    """The chosen question's effective limits for the plan and saved report; None for the built-in request."""
    if not sends_restart_first_case(config):
        return None
    spec = restart_first_spec(config)
    return {"case_id": config.restart_first_case, "max_output_tokens": spec.max_tokens,
            "request_timeout_seconds": spec.request_timeout_seconds}


def _case_specs(config: RunConfig, cases: list[RequestPackCase]) -> list[RequestSpec]:
    # Settings saved for a check that is not selected do not apply; without either check, the run's defaults do.
    consumer = next((check for check in ("load", "correctness") if check in config.checks), None)
    effective = config.effective_check(consumer) if consumer else {}
    cap = effective.get("max_output_tokens", config.max_output_tokens)
    check_options = config.test_options.get(consumer)
    timeout_check = (consumer if consumer != "load" and check_options
                     and check_options.request_timeout_seconds is not None else None)
    specs = []
    for case in cases:
        options = config.request_options | case.options
        if case.tools is not None:
            options["tools"] = case.tools
        if config.stream:
            options.setdefault("stream_options", {"include_usage": True})
        messages = [message.model_dump() for message in case.messages]
        specs.append(RequestSpec(
            fixture_id=f"pack:{case.fixture_id}", scenario="request_pack",
            check_ids=[check for check in ("load", "correctness") if check in config.checks],
            messages=messages, scorer=case.scorer, expected=case.expected, schema=case.schema_,
            expected_provided="expected" in case.model_fields_set, rubric=case.rubric,
            max_tokens=case.max_tokens or cap, stream=config.stream, options=options,
            request_timeout_seconds=effective.get("request_timeout_seconds", config.request_timeout_seconds),
            deadline_source="load" if consumer == "load" else "check" if timeout_check else "run",
            timeout_check=timeout_check,
            input_chars=sum(map(message_chars, case.messages)) + tools_chars(case.tools),
            workload={"case_id": case.fixture_id, "request_source": "request_pack"},
            must_not_contain=case.must_not_contain,
        ))
    return specs


def _weights(config: RunConfig) -> dict[str, float]:
    cases = sorted(config.request_pack.cases, key=lambda case: case.fixture_id)
    scale = max(case.weight for case in cases)
    weights = [case.weight / scale for case in cases]
    total = math.fsum(weights)
    return {case.fixture_id: weight / total for case, weight in zip(cases, weights, strict=True)}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _effective(spec: RequestSpec) -> dict[str, Any]:
    return {"max_tokens": spec.max_tokens, "stream": spec.stream,
            "request_timeout_seconds": spec.request_timeout_seconds,
            "options": spec.options}


def judging_identity(config: RunConfig) -> dict[str, Any] | None:
    """Effective evaluator semantics, absent when no selected case uses a judge."""
    if not active_pack(config):
        return None
    judged = [case for case in config.request_pack.cases if case.scorer == "judge"]
    if not judged:
        return None
    settings = config.judging.model_dump(mode="json")
    settings["judges"] = sorted(settings["judges"], key=lambda judge: judge["name"])
    identity = {"prompt_version": JUDGE_PROMPT_VERSION, "voting_rule": JUDGE_VOTING_RULE,
                "settings": settings,
                "cases": [{"fixture_id": case.fixture_id, "messages": without_images([message.model_dump() for message in case.messages]),
                           "expected": case.expected, "rubric": case.rubric}
                          for case in sorted(judged, key=lambda case: case.fixture_id)]}
    return {"sha256": _digest(identity), "prompt_version": JUDGE_PROMPT_VERSION,
            "voting_rule": JUDGE_VOTING_RULE, "settings": settings}


def pack_identity(config: RunConfig) -> dict[str, Any] | None:
    if not active_pack(config):
        return None
    weights = _weights(config)
    cases = [{"fixture_id": spec.workload["case_id"], "weight": weights[spec.workload["case_id"]],
              "messages": spec.messages, "scorer": spec.scorer, "expected": spec.expected,
              "expected_provided": spec.expected_provided,
              "schema": spec.schema_, "effective": _effective(spec),
              # Present only when set, so existing pack identities stay unchanged.
              **({"must_not_contain": spec.must_not_contain} if spec.must_not_contain is not None else {})}
             for spec in pack_specs(config)]
    identity = {"version": 1, "case_selector_version": CASE_SELECTOR_VERSION,
                "control_policy": CONTROL_POLICY, "cases": cases}
    evaluation = judging_identity(config)
    if evaluation is not None:
        identity["judging"] = evaluation
    return {"sha256": _digest(identity), "case_selector_version": CASE_SELECTOR_VERSION,
            "control_policy": CONTROL_POLICY, "case_ids": list(weights),
            **({"judging": evaluation} if evaluation is not None else {})}


def _pack_summary(config: RunConfig) -> dict[str, Any]:
    cases = config.request_pack.cases if active_pack(config) else []
    quiet = len(cases) if "load" not in config.checks or "correctness" in config.checks else 0
    planned = quiet
    if config.max_requests is None:
        quotas = {target.name: None for target in config.targets}
    else:
        base, extra = divmod(config.max_requests, len(config.targets))
        quotas = {target.name: base + (index < extra) for index, target in enumerate(config.targets)}
    judge_ids = {case.fixture_id for case in cases if case.scorer == "judge"}
    planned_judged = len(judge_ids) if quiet else 0
    load_plan = None
    if "load" in config.checks and active_pack(config):
        from giraffe.load_test import load_time_plan
        load_plan = load_time_plan(config.load_test)
        planned += load_plan["expected_scheduled_requests"]
        # Random weighted selection can choose a judged case on every offer.
        # A proportional expectation is not a safe evaluator-call upper bound.
        if judge_ids:
            planned_judged += load_plan["expected_scheduled_requests"]
    judge_count = len(config.judging.judges) if judge_ids else 0
    readiness_errors = []
    if judge_ids:
        if not config.judging.judges:
            readiness_errors.append("Add at least one judge.")
        for index, judge in enumerate(config.judging.judges):
            missing = [field for field in ("name", "url", "model") if not getattr(judge, field).strip()]
            if missing:
                readiness_errors.append(f"Judge {index + 1} needs: {', '.join(missing)}.")
    judging = {"active": bool(judge_ids), "judge_count": judge_count,
               "ready": not readiness_errors, "readiness_errors": readiness_errors,
               "planned_requests_per_target": planned_judged,
               "planned_call_upper_bound": planned_judged * len(config.targets) * judge_count,
               "quota_call_upper_bound": sum(planned_judged if quota is None else min(planned_judged, quota) for quota in quotas.values()) * judge_count}
    if load_plan:
        judging["planned_requests_approximate"] = load_plan["approximate"]
        judging["unknown_completion_driven_requests"] = load_plan["unknown_requests"]
        # The shared hard budget bounds evaluator work even for adaptive traffic;
        # without it the count must stay unknown rather than claiming zero calls.
        if load_plan["unknown_requests"] or load_plan["approximate"]:
            judging["planned_call_upper_bound"] = config.max_requests * judge_count if config.max_requests is not None else None
            judging["quota_call_upper_bound"] = judging["planned_call_upper_bound"]
    return {"quiet_requests": quiet, "load_test": load_plan, "planned_requests_per_target": planned,
            "per_target_request_quota": quotas, "request_cap": config.max_requests, "judging": judging}


def pack_summary(config: RunConfig) -> dict[str, Any]:
    """Count seeded dataset work and judge calls without payloads or identity hashes."""
    return _pack_summary(config)


def pack_preview(config: RunConfig) -> dict[str, Any]:
    specs = pack_specs(config)
    active = active_pack(config)
    cases = {case.fixture_id: case for case in config.request_pack.cases} if config.request_pack else {}
    summary = _pack_summary(config)
    planned = summary["planned_requests_per_target"]
    quotas = summary["per_target_request_quota"]
    judging = summary["judging"] | {"identity": judging_identity(config)}
    warnings = pack_warnings(config.request_pack) if config.request_pack else []
    if config.request_source == "request_pack" and not active and not sends_restart_first_case(config):
        warnings.append("Request pack is inactive: select Answer correctness or Load test to exercise it.")
    if active:
        warnings.append(CACHE_NOTE)
        if not all(case.answer_checked for case in cases.values()):
            warnings.append("Unscored cases prevent a full-pack correct-capacity claim, including cases with zero offers.")
        if any(quota is not None and planned > quota for quota in quotas.values()):
            warnings.append("Planned pack requests exceed a target request quota; the bounded run may have incomplete coverage.")
        if not config.stream and config.effective_check("correctness")["limits"].get("stream_gap_ms") is not None:
            warnings.append("Streaming is disabled; the configured stream-gap limit will lack evidence.")
        if set(config.checks) - {"load", "correctness"} and (config.max_requests is not None or config.max_duration_seconds is not None):
            warnings.append("Other selected checks consume additional shared request and time budget; their requests are not included in the pack subtotal.")
    if judging["active"]:
        warnings.append(JUDGING_NOTICE)
        if judging["readiness_errors"]:
            warnings.append("Configure at least one judge with a name, URL and model before running judge-scored cases.")
    effective_requests = {_digest({"messages": spec.messages, **_effective(spec)}) for spec in specs}
    return {"source": config.request_source, "active": active,
            "consumers": [check for check in ("load", "correctness") if active and check in config.checks],
            "case_count": len(cases), "scorer_counts": dict(Counter(case.scorer for case in cases.values())),
            "cases": [{"fixture_id": spec.workload["case_id"], "scorer": spec.scorer,
                       "weight": cases[spec.workload["case_id"]].weight,
                       "input_chars": spec.input_chars,
                       **({"images": images} if (images := question_images(spec.messages)) else {}),
                       "requested": {"max_tokens": cases[spec.workload["case_id"]].max_tokens,
                                     "options": cases[spec.workload["case_id"]].options},
                       "effective": _effective(spec),
                       **({"must_not_contain": spec.must_not_contain} if spec.must_not_contain is not None else {})}
                      for spec in specs],
            "quiet_requests": summary["quiet_requests"],
            "planned_requests_per_target": planned, "known_selected_check_subtotal": planned,
            "load_test": summary.get("load_test"),
            "per_target_request_quota": quotas, "request_cap": config.max_requests,
            "unique_effective_requests": len(effective_requests),
            "repeated_requests_per_target": max(0, planned - len(effective_requests)),
            "inapplicable_settings": ["correctness.samples", "correctness.concurrency",
                                      "correctness.max_output_tokens", "correctness.request_timeout_seconds"] if active else [],
            "correctness_settings": pack_settings(config) if active else None,
            "identity": pack_identity(config), "judging": judging, "warnings": warnings,
            "input_retention_notice": INPUT_RETENTION_NOTICE}
