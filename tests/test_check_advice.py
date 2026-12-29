"""A check's next step comes from recorded facts, never from the wording of its finding."""

import ast
import inspect
import json
from pathlib import Path
import textwrap

import pytest

from giraffe import check_finalization, check_verdicts, reason_codes as rc, runner
from giraffe.models import CheckResult
from tests.test_runner import config

NO_APPLICABLE = "No applicable requests completed within the run budget."
UNFINISHED = "This check was unfinished when a run budget or stop condition was reached."
NEUTRAL = "This verdict was reworded."
# Every word the removed text rules looked for, in one finding.
TRIGGERS = ("Internal error in Giraffe (X); scheduling delay, run budget, run deadline, no applicable, overlap, concurrent, "
            "stream, timing, measurable, measured, token measurements, first-output baseline, sample, score, scor.")
DELAYED = {"timing_quality": {"status": "client_delayed"}}


def logprobs(*codes):
    return {"logprobs": {"conditions": [{"coverage_reasons": [], "coverage_codes": list(codes)}]}}


# (check, status, finding, reasons as (code, params), metrics, config updates). ``check_advice.json`` holds what
# f54c14e1, which chose the step from the finding's words, returned for the same rows, in the same order.
CASES = [
    # The run allowance.
    *(("serving", "inconclusive", NO_APPLICABLE, [("no_applicable_requests_completed", {})], {}, limits) for limits in (
        {}, {"max_requests": None}, {"max_duration_seconds": None}, {"max_requests": None, "max_duration_seconds": None})),
    ("correctness", "inconclusive", NO_APPLICABLE, [("unfinished", {})], {"reason_code": "unfinished"}, {}),
    ("cancellation", "inconclusive", NO_APPLICABLE, [("unfinished", {})], {"reason_code": "unfinished"}, {}),
    *((check, "inconclusive", UNFINISHED, [("unfinished", {})], {"reason_code": "unfinished"}, {})
      for check in ("access", "serving", "first_output", "generation", "correctness", "json", "recovery")),
    ("cancellation", "inconclusive", UNFINISHED, [("unfinished", {})],
     {"reason_code": "unfinished", "mechanism_cause": None}, {}),
    ("cancellation", "inconclusive", UNFINISHED, [("unfinished", {}), ("backend_unverified", {"backend_cause": "probes_incomplete"})],
     {"reason_code": "unfinished", "mechanism_cause": "server_not_run"}, {}),
    ("cancellation", "inconclusive", "The run ended before all planned follow-ups after client cancellation completed.",
     [("unfinished", {}), ("followup_not_run", {})], {"reason_code": "unfinished", "mechanism_cause": "followup_not_run"}, {}),
    ("cancellation", "inconclusive", "Client disconnect or follow-up inference could not be exercised.",
     [("unfinished", {}), ("client_disconnect_not_exercised", {"unexercised": ["followup"]})],
     {"reason_code": "unfinished", "mechanism_cause": "not_exercised"}, {}),
    *((check, "blocked", "No remaining run budget for restart and readiness",
       [("time_limited", {}), ("restart_refused", {})], {}, {}) for check in ("access", "serving", "first_output")),
    ("serving", "blocked", "Restart hook did not complete (TimeoutError)", [("time_limited", {})], {}, {}),
    ("serving", "blocked", "No successful inference within readiness budget", [("time_limited", {})], {}, {}),
    ("serving", "blocked", "Internal error in Giraffe (RuntimeError); see the Giraffe log.", [("internal_error", {})], {}, {}),
    ("gateway_attribution", "inconclusive", "No identified requests were admitted within the run budget.",
     [("gateway_not_exercised", {"stopped_by": "duration", "planned": 4})], {}, {}),
    ("gateway_attribution", "inconclusive", "Gateway attribution was not exercised.",
     [("gateway_not_exercised", {"stopped_by": "duration"})], {}, {}),
    ("gateway_attribution", "inconclusive", "Read-only gateway spend logs were unavailable within the remaining run budget.",
     [("spend_logs_unavailable", {"run_budget": True})], {}, {}),
    ("gateway_attribution", "inconclusive", "Read-only gateway spend logs were unavailable during preflight.",
     [("spend_logs_unavailable", {"http_status": 503, "run_budget": False})], {}, {}),
    ("gateway_attribution", "inconclusive", "The final spend-log read could not qualify within the run budget.",
     [("spend_log_collection_incomplete", {"attempts": 1, "run_budget": True})], {}, {}),
    ("gateway_attribution", "inconclusive", "Gateway evidence collection did not complete within its bounded window.",
     [("spend_log_collection_incomplete", {"attempts": 1})], {}, {}),
    # A busy load generator.
    ("sessions", "inconclusive", "Client scheduling delay prevents attributing timing violations to the endpoint.",
     [("client_delayed", {"violations": 1})], DELAYED, {}),
    ("tools", "inconclusive", "Client scheduling delay prevents attributing timing violations to the endpoint.",
     [("client_delayed", {"violations": 1})], {**DELAYED, "reason_code": "unfinished"}, {}),
    *(("prefix", "inconclusive", "Workload exceeded configured timing limits without overlapping client scheduling delay.",
       [("timing_limit_exceeded", {"violations": 1, "qualified": True})], quality, {}) for quality in (DELAYED, {})),
    # Recovery.
    ("recovery", "inconclusive", "Sustained duration or light-load recovery was not fully observed.",
     [("sustained_not_fully_observed", {"sustained_completed": 0, "min_samples": 2, "recovery_completed": 0, "baseline_completed": 2})],
     {"reason_code": "unfinished", "mechanism_cause": "unfinished"}, {}),
    ("recovery", "inconclusive", "Sustained or recovery requests were cancelled by the run deadline or a stop; recovery was not fully observed.",
     [("cancelled", {"cancelled": 1})], {"reason_code": "cancelled", "mechanism_cause": "unfinished"}, {}),
    # Overlap.
    ("sessions", "inconclusive", "Conversations were not observed concurrently: no session turn's output overlapped another conversation's output; "
     "server-side concurrency needs streamed output timing.", [("missing_concurrent_answers", {"stream": False})], {}, {}),
    ("sessions", "inconclusive", "Conversations were not observed concurrently: session concurrency is below two.",
     [("session_concurrency_below_two", {"concurrency": 1})], {}, {}),
    ("consistency", "inconclusive", "Repetition/load coverage lacks sufficient samples or server-evidenced overlap (overlapping streamed output).",
     [("repetition_coverage_insufficient", {"issued": 1, "expected": 2, "answers": 1, "qualified": 0, "required": 2})], {}, {}),
    *(("gateway_policy", "inconclusive", finding, [(code, params)], {}, {}) for finding, code, params in (
        ("Comparable actual token work and overlapping requests are required for priority observations.",
         "priority_evidence_incomplete", {"missing": "overlap"}),
        ("Comparable actual token work and overlapping requests are required for priority observations.",
         "priority_evidence_incomplete", {"missing": "comparable_work"}),
        ("Successful responses do not confirm each declared priority tier.",
         "priority_evidence_incomplete", {"missing": "tier_confirmation"}),
        ("Overlapping admissions leave saturation uncertain when a request exceeded its reserved RPM.",
         "saturation_not_established", {"cause": "overlap"}),
        ("Strict-mode evidence does not establish the declared saturation threshold.",
         "saturation_not_established", {"cause": "strict_bounds"}))),
    *(("consistency", "inconclusive", "Too few successful samples for workload acceptance." + note,
       [("too_few_samples", {"completed": 0, "required": 2})], logprobs(*codes), {}) for note, codes in (
        (" Requested concurrency was not evidenced by overlapping server output.", ["overlap_not_evidenced"]),
        (" Server-side concurrency needs streamed output timing.", ["streaming_off"]),
        (" Server-side concurrency needs streamed output timing.", ["no_samples_sent"]),
        (" Fewer than 32 token positions were compared.", ["too_few_positions"]))),
    # Streaming and timing.
    ("first_output", "inconclusive", "Useful first-output timing unavailable for some responses.", [("missing_timing", {})], {}, {}),
    ("generation", "inconclusive", "Configured generation limits cannot be checked with available stream or token measurements.",
     [("missing_timing", {"missing_metrics": ["generation_tokens_per_second"]})],
     {"missing_timing_metrics": ["generation_tokens_per_second"]}, {}),
    ("generation", "inconclusive", "Too few measurable streamed answers to assess generation pace.",
     [("too_few_streamed_samples", {"measure": "generation_rate", "samples": 0, "min_samples": 2})], {}, {}),
    ("recovery", "inconclusive", "Recovery ratio requires matching latency and first-output baseline evidence.",
     [("recovery_ratio_evidence_missing", {})], {"mechanism_cause": "ratio_evidence"}, {}),
    ("gateway_policy", "inconclusive", "Some responses exhausted Giraffe's output budget before an answer; policy evidence is incomplete. "
     "Policy request timing could not be established within the observation window.",
     [("reasoning_budget_exhausted", {}), ("policy_timing_unavailable", {"records_outside_window": 1})], {}, {}),
    ("prefix", "inconclusive", "Workload exceeded configured timing limits.",
     [("timing_limit_exceeded", {"violations": 1, "qualified": False})], {}, {}),
    ("multi_user", "inconclusive", "Per-user delivery measured; no acceptance criteria selected.", [("missing_acceptance_limit", {})], {}, {}),
    ("generation", "inconclusive", "Timing has too few successful samples or overlapping client scheduling delay.",
     [("too_few_samples", {"completed": 1, "required": 2})], {"reason_code": "insufficient_timing_samples"}, {}),
    # Scored answers.
    ("prefix", "inconclusive", "Too few successful samples for workload acceptance.",
     [("too_few_samples", {"completed": 1, "required": 2})], {}, {}),
    ("sessions", "inconclusive", "Insufficient completed independent sessions per mode.",
     [("too_few_samples", {"mode": "fixed", "completed": 1, "required": 2})], {}, {}),
    ("correctness", "inconclusive", "Some fixtures have no complete, locally scored answer.",
     [("missing_judgments", {"scored": 1, "attempted": 2, "completed": 2})], {}, {}),
    *((check, "inconclusive", "Some fixtures have no complete, locally scored answer.", [("cancelled", {"cancelled": 1})],
       {"reason_code": "cancelled"}, {}) for check in ("correctness", "json")),
    ("correctness", "inconclusive", "Concurrent requests: some cases lack complete scored evidence.",
     [("pack_coverage_incomplete", {"phase": "repeat"})],
     {"request_pack": {"coverage_complete": True, "all_cases_scored": True, "cases": []}}, {}),
    ("correctness", "inconclusive", "Concurrent requests: some scored cases lack evidence of overlapping responses.",
     [("missing_concurrent_answers", {"stream": True})],
     {"request_pack": {"coverage_complete": True, "all_cases_scored": True, "cases": [{"loaded": {
         "status": "inconclusive", "concurrency_reason": "x", "scored": 1, "attempted": 1}}]}}, {}),
    # The check's own default step.
    *((check, "inconclusive", "Requested workload coverage unfinished within shared budgets.", [("unfinished", {"no_records": True})], {}, {})
      for check in ("prefix", "sessions", "consistency", "tools")),
    ("serving", "inconclusive", "No request reached an evaluated outcome; every request was stopped or not sent.",
     [("no_evaluated_requests", {})], {}, {}),
    ("access", "inconclusive", "No valid access response; timeout or inference failure observed.", [("no_valid_access_response", {})], {}, {}),
    ("serving", "fail", "Invalid completions, errors or timeouts exceeded the configured allowance.", [("error_rate_exceeded", {})], {}, {}),
    ("gateway_policy", "fail", "Admitted requests exceeded the declared RPM allowance in the isolated window.",
     [("policy_limit_exceeded", {"limit": "rpm_allowance"})], {}, {}),
    ("gateway_access", "inconclusive", "Gateway evidence endpoint is not configured.", [("gateway_not_configured", {})], {}, {}),
]
GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "check_advice.json").read_text())


def verdict(case, finding=None):
    check_id, status, summary, reasons, metrics, updates = case
    check = CheckResult(id=check_id, target="service", title="Check", status=status, required=True,
                        summary=finding or summary, metrics=json.loads(json.dumps(metrics)),
                        reasons=[rc.reason(code, **params) for code, params in reasons])
    summary, advice = runner._verdict_summary(check, config(**updates), [], "Raise max_requests (or --max-requests)."
                                              if updates.get("max_requests", 1) else "")
    return check, summary, advice


def test_every_advice_rule_returns_what_the_text_rules_returned():
    assert len(GOLDEN) == len(CASES)
    for case, expected in zip(CASES, GOLDEN, strict=True):
        check, summary, advice = verdict(case)
        assert {"summary": summary, "advice": advice, "status": check.status, "finding_summary": check.finding_summary,
                "remediation": check.remediation} == expected, case[:3]


@pytest.mark.parametrize("finding", [NEUTRAL, TRIGGERS])
def test_rewording_the_finding_never_changes_the_advice(finding):
    for case, expected in zip(CASES, GOLDEN, strict=True):
        assert verdict(case, finding)[2] == expected["advice"], case[:3]


def test_no_registered_reason_lets_the_finding_choose_the_advice():
    sample = {"int": 1, "float": 1.0, "bool": True, "str": "x"}

    def params(spec):
        for names in (spec.required, {**spec.required, **spec.optional}):
            yield {name: (next(iter(rc._allowed(spec.values[name]))) if kind == "str" else
                          list(rc._allowed(spec.values[name]))[:1]) if name in spec.values else sample[kind]
                   for name, kind in names.items()}

    advised = set()
    for code, spec in rc.VERDICT_REASONS.items():
        for status in spec.statuses - {"skipped"}:
            for check_id in ("access", "serving", "first_output", "generation", "context", "correctness", "json", "cancellation",
                             "recovery", "gpu", "scale_down", "prefix", "sessions", "consistency", "tools", "multi_user",
                             "gateway_access", "gateway_policy", "gateway_attribution", "prefill"):
                for values in params(spec):
                    case = (check_id, status, NEUTRAL, [(code, values)], {}, {})
                    advice = verdict(case)[2]
                    assert verdict(case, TRIGGERS)[2] == advice, (code, check_id, status)
                    if advice:
                        advised.add(code)
    assert len(advised) > 100


@pytest.mark.parametrize("finding", ["Too few responses completed.", "Too few samples completed.",
                                     "Too few concurrent responses completed.", "Too few streamed responses completed."])
def test_reported_rewordings_keep_one_step(finding):
    reasons = [("no_evaluated_requests", {})]
    serving = verdict(("serving", "inconclusive", finding, reasons, {}, {}))[2]
    assert serving == "Inspect the failed request's HTTP/protocol error, fix the server response or timeout cause, then rerun."
    control = verdict(("generation", "inconclusive", finding, [("too_few_samples", {"completed": 1, "required": 2})],
                       {"reason_code": "insufficient_timing_samples"}, {}))[2]
    assert control.startswith("Set samples (or --samples) and any test_options.generation.samples override to at least 2")


def prose_decisions(source):
    """Lines that compare or search a check's finding, or a name assigned from it."""
    tree = ast.parse(textwrap.dedent(source))
    fields = {"summary", "finding_summary"}

    def reads(node, names):
        return any(isinstance(part, ast.Attribute) and part.attr in fields and isinstance(part.value, ast.Name)
                   and part.value.id in {"check", "item", "result"}
                   or isinstance(part, ast.Name) and part.id in names for part in ast.walk(node))

    def assignments(node):
        for target in node.targets if isinstance(node, ast.Assign) else []:
            if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                yield from zip(target.elts, node.value.elts, strict=True)
            else:
                yield target, node.value

    found = set()
    for scope in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        names = {"summary"} if "check" in {arg.arg for arg in scope.args.args} else set()
        for node in ast.walk(scope):
            for target, value in assignments(node):
                if isinstance(target, ast.Name) and reads(value, names):
                    names.add(target.id)
        for node in ast.walk(scope):
            if isinstance(node, ast.Compare):
                # Presence tests (``is None``) do not read the wording.
                hit = not all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops) and reads(node, names)
            else:
                hit = (isinstance(node, ast.Call) and (
                    isinstance(node.func, ast.Attribute) and node.func.attr in {"startswith", "endswith", "find", "index", "count"}
                    and reads(node.func.value, names)
                    or isinstance(node.func, ast.Attribute) and node.func.attr in {"search", "match", "fullmatch", "findall"}
                    and any(reads(arg, names) for arg in node.args)))
            if hit:
                found.add(ast.unparse(node))
    return found


def test_no_verdict_code_decides_from_a_finding():
    sources = [inspect.getsource(module) for module in (check_finalization, check_verdicts)] + [
        inspect.getsource(function) for function in (runner._finalize_target_checks, runner._missing_evidence,
                                                     runner._verdict_summary, runner._output_budget_guidance)]
    assert set().union(*map(prose_decisions, sources)) == set()


@pytest.mark.parametrize("rule", [
    'check.status == "blocked" and summary.startswith("Internal error in Giraffe (")',
    'reason is None and "scheduling delay" in text',
    'check.id == "recovery" and summary in {"Sustained duration or light-load recovery was not fully observed."}',
    'any(word in text for word in ("run budget", "run deadline", "no applicable"))',
    'any(word in text for word in ("overlap", "concurrent"))',
    'any(word in text for word in ("stream", "timing"))',
    '"sample" in text or "score" in text or "scor" in text',
])
def test_the_guard_flags_each_removed_rule(rule):
    assert prose_decisions(f'''
def _verdict_summary(check, config):
    summary, metrics = check.summary, check.metrics
    text = summary.lower() if check.status != "fail" else ""
    if {rule}:
        return "step"
''')
