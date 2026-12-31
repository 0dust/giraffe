"""Evidence selection and pure verdict rules for shared response checks and recall."""

import math

from . import reason_codes as rc, states
from .check_verdicts import (
    capped_unscored,
    correctness_sentence,
    miss_kind,
    misses,
    misses_text,
    serving_pass,
    timing_pass,
)
from .conditions import scheduled_multi_user_window
from .fixtures import is_context_recall
from .models import Limits, Reason, RequestRecord
from .request_outcome import request_outcome
from .stats import cannot_meet_correctness, request_stats
from .timing import missing_timing, qualified_violations, timing_violations


CONTEXT_PREPARATION_FAILURE_CODES = frozenset({
    states.TOKENIZER_CALIBRATION_REASON_INPUT_SIZING_UNAVAILABLE,
    states.TOKENIZER_CALIBRATION_REASON_CONTEXT_WINDOW_EXCEEDED,
})


def stress_scenario(scenario: str) -> bool:
    # Scheduled warmup traffic shares stress accounting with its measurement window.
    return (scenario.startswith(("context", "load_"))
            or scheduled_multi_user_window(scenario.removesuffix("_warmup"))
            or scenario in {"knee", "sustained", "recovery", "recovery_baseline", "recovery_prime", "limits",
                            "stop_control", "client_cancel", "client_deadline", "backend_cancel",
                            "cancellation_probe", "cancellation_baseline"})


def timeout_exempt_scenario(scenario: str) -> bool:
    # Long prefill prompts may reach their response deadline on a healthy endpoint.
    return stress_scenario(scenario) or scenario.startswith(("prefill_cold_", "prefill_cache_hit_"))


def context_rejection(record: RequestRecord) -> bool:
    return record.http_status in {400, 413, 422} and record.error_code == rc.CONTEXT_LENGTH_REJECTED


def serving_failure(record: RequestRecord, scenario: str) -> bool:
    outcome = request_outcome(record)
    if (record.identity is not None or scenario in {"sustained", states.SETUP_PROBE_PERFORMANCE_EVIDENCE}
            or outcome not in states.REQUEST_OUTCOME_ERRORS):
        return False
    if (scenario.startswith("load_calibration_") and record.input_tokens is not None
            and outcome == "failed" and (record.http_status is None or record.http_status < 400)
            and record.error_code == rc.NO_ANSWER_OUTPUT):
        return False
    if timeout_exempt_scenario(scenario) and (outcome == "timeout" or context_rejection(record)):
        return False
    return True


def ordinary_response_records(records: list[RequestRecord]) -> list[RequestRecord]:
    return [r for r in records if r.identity is None and (r.scenario not in {"client_cancel", "client_deadline", "backend_cancel"}
            or serving_failure(r, r.scenario))]


def ordinary_check_records(ordinary: list[RequestRecord], check_id: str) -> list[RequestRecord]:
    return [r for r in ordinary if check_id in r.check_ids
            and (check_id != "generation" or r.scenario == "generation")]


def initial_records(ordinary: list[RequestRecord]) -> list[RequestRecord]:
    return [r for r in ordinary if r.scenario in {"initial", states.SETUP_PROBE_READINESS}]


def evaluate_access(records: list[RequestRecord], *, url: str, stats: dict) -> tuple[str, str, dict, list[Reason]]:
    metrics = stats.copy()
    status = "pass"
    why: list[Reason] = []
    denied = [r for r in records if r.http_status in {401, 403}]
    disconnected = [r for r in records if r.http_status is None and request_outcome(r) == "failed"
                    and any(name in (r.exception_class or "") for name in
                            ("ConnectError", "ConnectTimeout", "SSLError", "ConnectionError",
                             "ProxyError", "UnsupportedProtocol"))]
    if denied or disconnected:
        status = "blocked" if not any(request_outcome(r) == "ok" for r in records) else "fail"
        summary = "Authentication or transport continuity failed on the configured route."
        why = [rc.reason("auth_or_transport_failed", denied=len(denied), disconnected=len(disconnected),
                         failed=[name for name, seen in (("auth_denied", denied), ("transport_failed", disconnected))
                                 if seen])]
    elif not any(request_outcome(r) == "ok" for r in records):
        status, summary, why = ("inconclusive", "No valid access response; timeout or inference failure observed.",
                                [rc.reason("no_valid_access_response")])
    else:
        summary = "Configured route accepted requests; TLS trust is enforced for HTTPS."
    metrics["tls"] = "verified by transport" if url.startswith("https:") else "not applicable (HTTP)"
    metrics["tls_expiry"] = "certificate dates not separately inspected"
    return status, summary, metrics, why


def evaluate_serving(records: list[RequestRecord], limits: Limits, *, stream: bool,
                     unfinished: bool, stats: dict) -> tuple[str, str, dict, list[Reason]]:
    metrics = stats.copy()
    status = "pass"
    why: list[Reason] = []
    if metrics["error_rate"] is not None and metrics["error_rate"] > limits.max_error_rate:
        status, summary = "fail", "Invalid completions, errors or timeouts exceeded the configured allowance."
        why = [rc.reason("error_rate_exceeded", error_rate=metrics["error_rate"],
                         max_error_rate=limits.max_error_rate, rate_limited=metrics["rate_limited"])]
        if metrics["rate_limited"]:
            summary += f" {metrics['rate_limited']} requests were also rate limited (HTTP 429)."
    elif metrics["rate_limited"]:
        status, summary = "inconclusive", f"{metrics['rate_limited']} requests were rate limited (HTTP 429)."
        metrics["reason_code"] = "rate_limited"
        why = [rc.reason("rate_limited", rate_limited=metrics["rate_limited"])]
    elif metrics["reasoning_budget_exhausted"]:
        status, summary, why = ("inconclusive", "Reasoning exhausted the output budget before an answer.",
                                [rc.reason("reasoning_budget_exhausted", count=metrics["reasoning_budget_exhausted"])])
    elif (not metrics["evaluated"] and not metrics["not_dispatched"]
          and not unfinished):
        # Preparation failures and unfinished runs keep their own later reasons.
        status, summary, why = ("inconclusive",
                                "No request reached an evaluated outcome; every request was stopped or not sent.",
                                [rc.reason("no_evaluated_requests")])
    else:
        summary = serving_pass(metrics, limits, stream, list(dict.fromkeys(r.scenario for r in records)))
    return status, summary, metrics, why


def evaluate_generation(records: list[RequestRecord], limits: Limits, quality: dict, *,
                        initial: list[RequestRecord], stats: dict) -> tuple[str, str, dict, list[Reason]]:
    metrics = stats.copy()
    status = "pass"
    why: list[Reason] = []
    saturated = quality["status"] == "client_delayed"
    metrics["initial"] = request_stats(initial)
    thresholds = any(v is not None for v in (limits.latency_ms, limits.stream_gap_ms,
                                             limits.min_output_tokens_per_second))
    assessed_limits = limits.model_copy(update={"first_output_ms": None})
    violations = timing_violations(records, assessed_limits, unfinished=True)
    qualified = qualified_violations(records, assessed_limits, quality, unfinished=True)
    gap_samples = sum(request_outcome(r) == "ok" and r.measured_stream_gap for r in records)
    metrics["measured_gap_samples"] = gap_samples
    if qualified:
        status, summary = "fail", "Observed request timing exceeded a configured limit without overlapping client scheduling delay."
        metrics["violations"] = qualified
        why = [rc.reason("timing_limit_exceeded", violations=len(qualified), qualified=True)]
    elif violations and saturated:
        status, summary = "inconclusive", "Client scheduling delay prevents attributing observed timing violations to the endpoint."
        metrics["reason_code"] = "client_delayed"
        metrics["unattributed_timing_violations"] = violations
        why = [rc.reason("client_delayed", violations=len(violations))]
    elif violations:
        status, summary = "fail", "Observed request timing exceeded a configured limit."
        metrics["violations"] = violations
        why = [rc.reason("timing_limit_exceeded", violations=len(violations), qualified=False)]
    elif not thresholds:
        status, summary = "inconclusive", timing_pass("generation", metrics, limits)
        metrics["reason_code"] = "missing_acceptance_limit"
        why = [rc.reason("missing_acceptance_limit")]
    elif saturated or metrics["completed"] < limits.min_samples:
        status, summary = "inconclusive", "Timing has too few successful samples or overlapping client scheduling delay."
        metrics["reason_code"] = "client_delayed" if saturated else "insufficient_timing_samples"
        why = [rc.reason("client_delayed") if saturated else
               rc.reason("too_few_samples", completed=metrics["completed"], required=limits.min_samples)]
    elif metrics["reasoning_budget_exhausted"]:
        status, summary, why = ("inconclusive", "Reasoning exhausted the output budget before an answer.",
                                [rc.reason("reasoning_budget_exhausted", count=metrics["reasoning_budget_exhausted"])])
    elif missing := missing_timing(records, assessed_limits):
        metrics["missing_timing_metrics"] = missing
        status, summary = "inconclusive", "Configured generation limits cannot be checked with available stream or token measurements."
        why = [rc.reason("missing_timing", missing_metrics=missing)]
        # Name the reasoning accounting limit only when usage arrived without
        # a breakdown for every unpaced answer; missing usage or other gaps
        # keep the stream/usage evidence remedy.
        unpaced = [r for r in records if request_outcome(r) == "ok" and r.stream
                   and r.generation_tokens_per_second is None]
        if ("generation_tokens_per_second" in metrics["missing_timing_metrics"] and unpaced
                and all(r.output_tokens is None and r.completion_tokens is not None
                        and not r.reasoning_tokens
                        and (r.reasoning.strip() or r.reasoning_stripped) for r in unpaced)):
            metrics["reason_code"] = "unseparated_reasoning_tokens"
            summary = ("Reasoning output has no usable reasoning-token usage breakdown; "
                       "answer generation pace cannot be measured.")
            why = [rc.reason("unseparated_reasoning_tokens", missing_metrics=missing)]
    elif (limits.min_output_tokens_per_second is not None
          and metrics["generation_rate_samples"] < limits.min_samples):
        status, summary, why = "inconclusive", "Too few measurable streamed answers to assess generation pace.", [
            rc.reason("too_few_streamed_samples", measure="generation_rate",
                      samples=metrics["generation_rate_samples"], min_samples=limits.min_samples)]
    elif limits.stream_gap_ms is not None and gap_samples < limits.min_samples:
        status, summary, why = "inconclusive", "Too few answers streamed over separate network reads to assess pauses.", [
            rc.reason("too_few_streamed_samples", measure="stream_gaps", samples=gap_samples,
                      min_samples=limits.min_samples)]
    if status == "pass":
        summary = timing_pass("generation", metrics, limits)
    return status, summary, metrics, why


def _recall_positions(rows: list[tuple[str, str]]) -> list[str]:
    observed = {position for _, position in rows}
    return [position for position in rc.CONTEXT_POSITIONS if position in observed]


def has_answer_mismatch_detail(record: RequestRecord) -> bool:
    return (record.score is False and record.evaluation is not None
            and (bool(record.forbidden_matches) or record.evaluation.expected_provided))


def evaluate_context(records: list[RequestRecord], limits: Limits, *, calibration: dict | None,
                     context_limit: int, max_output_tokens: int, unfinished: bool,
                     stats: dict) -> tuple[str, str, dict, str | None, list[Reason]]:
    metrics = stats.copy()
    if not records and calibration and calibration.get("status") == "unavailable":
        # The tokenizer seed also covers interrupted preparation, so only a measured sizing outcome is specific.
        code = (calibration.get("preparations") or [{}])[-1].get("reason_code")
        status, summary, why = (
            "inconclusive", "Context preparation unavailable: " + calibration["reason"],
            [rc.reason("context_preparation_unavailable", calibration_code=code)
             if code and code != states.TOKENIZER_CALIBRATION_REASON_TOKENIZER_UNAVAILABLE
             else rc.reason("context_preparation_unavailable")])
        metrics.update(calibration=calibration, declared_context_limit=context_limit,
                       near_limit_coverage=False, observed_max_input_tokens=None)
        return status, summary, metrics, None, why
    if not records:
        if unfinished:
            metrics["reason_code"] = "unfinished"
        return ("inconclusive", "No applicable requests completed within the run budget.", metrics, None,
                [rc.reason("unfinished") if unfinished else rc.reason("no_applicable_requests_completed")])

    status, detail = "pass", None
    why: list[Reason] = []
    near_limit_input_tokens = context_limit * .8
    accuracy = metrics["correct"] / metrics["scored"] if metrics["scored"] else None
    metrics["accuracy"] = accuracy
    metrics["fixtures"] = sorted({r.fixture_id for r in records})
    observed_max = max((r.input_tokens for r in records if r.input_tokens is not None), default=None)
    metrics.update({"declared_context_limit": context_limit, "observed_max_input_tokens": observed_max,
                    "near_limit_coverage": observed_max is not None and observed_max >= near_limit_input_tokens,
                    "calibration": calibration})
    coverage = {}
    for record in records:
        if record.scenario == "context" and "position_coverage" in record.workload:
            size = record.fixture_id.split(".")[1]
            coverage[size] = record.workload["position_coverage"]
    metrics["position_coverage"] = coverage
    metrics["reduced_position_coverage"] = any(row["reduced"] for row in coverage.values())
    rejected = [r for r in records if context_rejection(r)]
    disproving = sorted(tokens for r in rejected if (tokens := (
        r.input_tokens if r.input_tokens is not None else
        r.workload.get("calibrated_input_tokens") if r.workload.get("token_count_scope") not in {"message_content", "builtin_reference"} else None)) is not None
        and tokens <= context_limit * (.85 if r.input_tokens is not None else .70))
    metrics["context_rejections"] = {"rejected": len(rejected), "calibrated_rejected_input_tokens": disproving}
    # Require every position at each observed near-limit size; probes cannot supply recall evidence.
    recall = [r for r in records if is_context_recall(r) and len(r.fixture_id.split(".")) >= 3]

    def near_limit_input(record: RequestRecord) -> bool:
        return record.input_tokens is not None and record.input_tokens >= near_limit_input_tokens

    near_sizes = {(r.fixture_id.split(".")[1], r.workload.get("context_group", r.input_chars)) for r in recall
                  if near_limit_input(r)}
    near_positions, near_missed, other_group_misses, near_unverified = {}, [], [], []
    miss_example = None
    for size, chars in sorted(near_sizes):
        items = [r for r in recall if (r.fixture_id.split(".")[1], r.workload.get("context_group", r.input_chars)) == (size, chars)]
        required = {position for r in items for position in
                    r.workload.get("position_coverage", {}).get("positions", ["beginning", "middle", "end"])}
        positions = {}
        for position in sorted(required):
            samples = [r for r in items if r.fixture_id.split(".")[2] == position]
            row = {"attempted": len(samples), "scored": sum(r.score is not None for r in samples),
                   "correct": sum(r.score is True for r in samples)}
            positions[position] = row
            input_label = f"{chars} chars" if isinstance(chars, int) else chars
            label = f"{size}/{input_label}/{position}"
            if row["scored"] > row["correct"]:
                # The verdict counts the whole group. Repeats can differ in observed prompt length.
                failures = [r for r in samples if r.score is False]
                near_failures = [r for r in failures if near_limit_input(r)]
                if near_failures:
                    kinds = dict.fromkeys(miss_kind(r) for r in near_failures)
                    near_missed.append((f"{label} ({', '.join(kinds)})", position))
                    if miss_example is None:
                        example = next((r for r in near_failures if has_answer_mismatch_detail(r)), None)
                        if example is not None:
                            miss_example = {"request_id": example.id, "label": label}
                if len(near_failures) < len(failures):
                    other_group_misses.append((label, position))
            if (not samples or row["scored"] < len(samples) or any(not near_limit_input(r) for r in samples)):
                near_unverified.append((label, position))
        near_positions[f"{size}:{chars}"] = positions
    metrics["near_limit_positions"] = near_positions
    metrics["near_limit_coverage"] = bool(near_sizes)
    if any(serving_failure(r, r.scenario) for r in records):
        status, summary, why = ("fail", "Context prompts encountered HTTP or protocol failures.",
                                [rc.reason("requests_failed", phase="context")])
    elif disproving:
        status, summary = "fail", (f"Server rejected a prompt sized at {disproving[0]} tokens, below the safety margin "
                                   f"for declared context_limit {context_limit} (70% estimated, 85% server-reported).")
        why = [rc.reason("context_rejected_below_limit", rejected_tokens=disproving[0], context_limit=context_limit)]
    elif cannot_meet_correctness(metrics, limits.min_correctness):
        metrics["answer_misses"] = misses(records)
        shown = misses([r for r in records if not capped_unscored(r)])
        status, summary = "fail", (correctness_sentence(metrics["correct"], metrics["scored"], limits.min_correctness)
                                   + "; " + misses_text(shown) + ".")
        detail = ""
        why = [rc.reason("correctness_below_limit", correct=metrics["correct"], scored=metrics["scored"],
                         min_correctness=limits.min_correctness)]
    elif near_missed or other_group_misses:
        if miss_example is not None:
            if len(near_missed) == 1:
                miss_example.pop("label")
            metrics["near_limit_miss_example"] = miss_example
        summaries = []
        if near_missed:
            labels = ", ".join(label for label, _ in near_missed)
            summaries.append(f"Near-limit exact answer failed at position(s): {labels}.")
        if other_group_misses:
            labels = ", ".join(label for label, _ in other_group_misses)
            summaries.append(f"The model missed the exact answer in a near-limit size group at {labels} on prompts "
                             "below the 80% input threshold or without a reported token count.")
        status, summary, why = ("fail", " ".join(summaries),
                                [rc.reason("near_limit_recall_missed",
                                           positions=_recall_positions(near_missed + other_group_misses))])
    elif rejected:
        status, summary = "inconclusive", ("server rejected a context prompt without calibrated size evidence below the safety margin "
                                           "(70% estimated, 85% server-reported); the declared context_limit remains unverified.")
        why = [rc.reason("context_rejection_unverified", rejected=len(rejected))]
    elif metrics["completed"] != metrics["attempted"] or metrics["scored"] < metrics["completed"] or not metrics["scored"]:
        status, summary, why = "inconclusive", "Some fixtures have no complete, locally scored answer.", [
            rc.reason("missing_judgments", scored=metrics["scored"], attempted=metrics["attempted"],
                      completed=metrics["completed"])]
        if metrics["cancelled"]:
            metrics["reason_code"] = "cancelled"
            why = [rc.reason("cancelled", cancelled=metrics["cancelled"])]
    elif (not metrics["near_limit_coverage"]
          and context_limit - max_output_tokens < math.ceil(near_limit_input_tokens)):
        metrics["reason_code"] = "context_output_reservation"
        status, summary = "inconclusive", (
            f"The configured output allowance ({max_output_tokens} tokens) leaves "
            f"{max(0, context_limit - max_output_tokens)} input tokens, "
            f"below the {math.ceil(near_limit_input_tokens)} tokens required for 80% context coverage.")
        why = [rc.reason("context_output_reservation", max_output_tokens=max_output_tokens,
                         available_input_tokens=max(0, context_limit - max_output_tokens),
                         required_input_tokens=math.ceil(near_limit_input_tokens))]
    elif metrics["reduced_position_coverage"]:
        status, summary, why = ("inconclusive", "reduced fact-position coverage (context_limit too small)",
                                [rc.reason("reduced_position_coverage")])
    elif not metrics["near_limit_coverage"]:
        status, summary = "inconclusive", "Recall fixtures passed at observed lengths; near-limit token context was not verified."
        why = [rc.reason("near_limit_unverified", context_limit=context_limit, observed_max_input_tokens=observed_max)
               if observed_max is not None else rc.reason("near_limit_unverified", context_limit=context_limit)]
    elif near_unverified:
        labels = ", ".join(label for label, _ in near_unverified)
        status, summary, why = "inconclusive", f"Near-limit recall was not verified at position(s): {labels}.", [
            rc.reason("near_limit_unverified", positions=_recall_positions(near_unverified),
                      context_limit=context_limit, observed_max_input_tokens=observed_max)]
    else:
        summary = correctness_sentence(metrics["correct"], metrics["scored"], limits.min_correctness,
                                       "recall answers") + "."
    return status, summary, metrics, detail, why
