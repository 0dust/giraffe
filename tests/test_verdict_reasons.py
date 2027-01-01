"""Verdict reasons (``CheckResult.reasons``): model, helpers, gates G1-G4 and the PR 2 sites."""
from __future__ import annotations

import ast
import importlib
import json
import logging
import re
from pathlib import Path

import pytest

import giraffe
from giraffe import reason_codes as rc, states
from giraffe.models import CheckResult, Reason, RequestRecord
from tests.reasons import assert_reasons

SRC = Path(giraffe.__file__).parent
TESTS = Path(__file__).parent


# --- Model and helpers --------------------------------------------------------------------------

def test_reasons_are_dropped_from_the_dump_when_empty_and_kept_otherwise():
    check = CheckResult(id="serving", target="t", title="Serving", status="pass", summary="ok")
    assert "reasons" not in check.model_dump(mode="json")
    assert "reasons" not in json.loads(check.model_dump_json())
    keys = list(check.model_dump(mode="json"))
    blocked = check.model_copy(update={"status": "blocked", "reasons": [rc.reason("internal_error")]})
    dumped = blocked.model_dump(mode="json")
    assert list(dumped)[:len(keys)] == keys and dumped["reasons"] == [{"code": "internal_error", "params": {}}]
    assert CheckResult.model_validate(dumped).reasons == [Reason(code="internal_error")]


def test_lead_puts_the_overlay_first_and_keeps_the_first_duplicate_in_a_new_list():
    earlier = [rc.reason("not_dispatched"), rc.reason("internal_error")]
    led = rc.lead(rc.reason("internal_error"), earlier)
    assert [item.code for item in led] == ["internal_error", "not_dispatched"]
    assert led is not earlier and [item.code for item in earlier] == ["not_dispatched", "internal_error"]
    budget = rc.lead(rc.reason("budget_limited", minimum=3), [rc.reason("budget_limited", minimum=4)])
    assert [item.params for item in budget] == [{"minimum": 3}, {"minimum": 4}]


def test_mapped_reason_reads_its_table_and_falls_back_to_the_registered_code(monkeypatch, caplog):
    table = {"budget": "budget_limited", "pinned": ("budget_limited", {"minimum": 2})}
    assert rc.mapped_reason(table, "budget") == Reason(code="budget_limited")
    assert rc.mapped_reason(table, "pinned", observed=1) == Reason(code="budget_limited",
                                                                   params={"minimum": 2, "observed": 1})
    with pytest.raises(AssertionError, match="Unmapped verdict cause 'other'"):
        rc.mapped_reason(table, "other")
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    with caplog.at_level(logging.WARNING, logger="giraffe.reason_codes"):
        fallback = rc.mapped_reason(table, "other")
    assert "Unmapped verdict cause 'other'" in caplog.text
    # The check keeps its branch's own status and sentence.
    check = CheckResult(id="load", target="t", title="Load", status="inconclusive",
                        summary="run stopped before sufficient evidence was collected", reasons=[fallback])
    assert_reasons(check, "unmapped_cause", sentence="run stopped before sufficient evidence")


def test_connection_classes_match_the_connection_summary_sentence():
    from giraffe.reporting import connection_error_classes, connection_summary
    records = [RequestRecord(id=str(index), target="t", fixture_id="f", scenario="warm", check_ids=["serving"],
                             started_at="now", status="failed", valid=False, error=f"request failed ({name})",
                             error_code="request_failed", exception_class=name)
               for index, name in enumerate(["httpx.ConnectTimeout", "ConnectError", "httpx.ConnectTimeout"])]
    assert connection_summary(records, "http://t") == "Could not connect to http://t (ConnectTimeout, ConnectError); no checks could run"
    assert connection_error_classes(records) == ["ConnectTimeout", "ConnectError"]
    assert rc.VERDICT_REASONS["endpoint_unavailable"].values["error_classes"] == frozenset(rc.CONNECTION_ERROR_CLASSES)


# --- G1: runtime check --------------------------------------------------------------------------

def _check(status, reasons=(), check_id="baseline"):
    return CheckResult(id=check_id, target="t", title="T", status=status, summary="s", reasons=list(reasons))


@pytest.mark.parametrize(("check", "problem"), [
    (_check("inconclusive"), "a non-pass check has no reason"),
    (_check("pass", [rc.reason("internal_error")]), "a pass check carries reasons"),
    (_check("blocked", [Reason(code="made_up")]), "unregistered code 'made_up'"),
    (_check("fail", [rc.reason("internal_error")]), "'internal_error' does not allow status 'fail'"),
    (_check("inconclusive", [rc.reason("error_threshold_reached")]), "lacks required param 'max_errors'"),
    (_check("inconclusive", [Reason(code="not_dispatched", params={"url": "http://x"})]), "undeclared param 'url'"),
    (_check("inconclusive", [Reason(code="not_dispatched", params={"count": True})]), "param 'count' is not a finite int"),
    (_check("inconclusive", [Reason(code="endpoint_unresponsive", params={
        "silence_seconds": float("nan"), "consecutive_failures": 1})]), "param 'silence_seconds' is not a finite float"),
    (_check("blocked", [Reason(code="client_setup_failed", params={"setup_cause": "exception text"})]),
     "param 'setup_cause' has a value outside its vocabulary"),
    (_check("fail", [Reason(code="endpoint_unavailable", params={"error_classes": ["ConnectError", "KeyError"]})]),
     "param 'error_classes' has a value outside its vocabulary"),
    (_check("inconclusive", [Reason(code="baseline_check_not_covered", params={"missing_checks": "serving"})]),
     "param 'missing_checks' is not a finite list[str]"),
    (_check("inconclusive", [Reason(code="baseline_partially_comparable",
                                     params={"reason_codes": ["invented"], "missing_checks": []})]),
     "param 'reason_codes' has a value outside its vocabulary"),
    (_check("fail", [Reason(code="endpoint_unavailable", params={"error_classes": ["ConnectError", "ConnectError"]})]),
     "param 'error_classes' repeats an item"),
    (_check("inconclusive", [Reason(code="baseline_check_not_covered", params={"missing_checks": ["no_such_check"]})]),
     "param 'missing_checks' has a value outside its vocabulary"),
    # Later entries are context: registered and well-formed, status not checked.
    (_check("blocked", [rc.reason("internal_error"), Reason(code="time_limited", params={"planned": 1.5})]),
     "'time_limited' param 'planned' is not a finite int"),
])
def test_runtime_gate_rejects_each_rule(check, problem, monkeypatch, caplog):
    with pytest.raises(AssertionError, match="Invalid verdict reasons: .*" + re.escape(problem)):
        rc.check_reasons(check)
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    with caplog.at_level(logging.WARNING, logger="giraffe.reason_codes"):
        rc.check_reasons(check)  # production warns: a labelling bug must not cost a finished run
    assert problem in caplog.text


def test_runtime_gate_requires_reasons_only_for_labelled_checks():
    unlabelled = _check("fail", check_id="scale_down")
    assert "scale_down" not in rc.LABELLED_CHECKS
    rc.check_reasons(unlabelled)
    with pytest.raises(AssertionError, match="no reason"):
        rc.check_reasons(unlabelled, labelled=True)
    # Reasons present on an unlabelled check are still checked.
    with pytest.raises(AssertionError, match="does not allow status"):
        rc.check_reasons(_check("fail", [rc.reason("not_dispatched")], check_id="scale_down"))
    rc.check_reasons(_check("fail", [rc.reason("endpoint_unavailable", error_classes=["ConnectError"]),
                                     rc.reason("not_dispatched")], check_id="scale_down"))


@pytest.mark.parametrize("reason", [
    rc.reason("cancelled"), rc.reason("client_delayed"), rc.reason("missing_acceptance_limit"),
    rc.reason("missing_judgments"), rc.reason("missing_timing"), rc.reason("too_few_samples"),
])
def test_inconclusive_load_reason_cannot_lead_a_blocked_result(reason):
    blocked = _check("blocked", [reason], check_id="load")
    with pytest.raises(rc.ReasonViolation, match="does not allow status 'blocked'"):
        rc.check_reasons(blocked)
    blocked.reasons = rc.lead(rc.reason("internal_error"), blocked.reasons)
    rc.check_reasons(blocked)


@pytest.mark.parametrize(("report_usage", "drop_reasons"), [
    pytest.param(True, False, id="pass"),
    pytest.param(False, False, id="missing-timing"),
    pytest.param(False, True, id="reason-removed"),
])
def test_live_load_reason_guard(monkeypatch, local_tokenizer, report_usage, drop_reasons):
    from giraffe import load_test, runner
    from tests.test_runner import FakeClient, check, load_config, load_group
    from tests.virtual_clock import run_virtual

    class LoadClient(FakeClient):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            if not report_usage:
                record.output_tokens = None
            return record

    monkeypatch.setattr(runner, "LLMClient", LoadClient)
    config = load_config(rate=4, duration=1, criteria={"min_generation_tokens_per_second": 1})
    if drop_reasons:
        evaluate = load_test.result

        def omit_reasons(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            assert result.status == "inconclusive"
            assert_reasons(result, "missing_timing", sentence="required timing measurements missing")
            return result.model_copy(update={"reasons": []})

        monkeypatch.setattr(load_test, "result", omit_reasons)
        with pytest.raises(rc.ReasonViolation, match=r"service/load \(inconclusive\): a non-pass check has no reason"):
            run_virtual(monkeypatch, runner.run_suite(config))
        return

    report = run_virtual(monkeypatch, runner.run_suite(config))
    result = check(report, "load")
    if report_usage:
        assert result.status == "pass"
        assert "reasons" not in result.model_dump(mode="json")
    else:
        assert result.status == "inconclusive"
        assert load_group(report)["missing_timing"]
        assert_reasons(result, "missing_timing", sentence="required timing measurements missing")


def test_run_rejects_a_missing_reason_from_the_multi_user_evaluator(monkeypatch, local_tokenizer):
    from giraffe import multi_user, multi_user_metrics, runner
    from tests.test_multi_user import settings
    from tests.test_runner import FakeClient
    from tests.virtual_clock import run_virtual

    summarize = multi_user_metrics.summarize
    verdict = multi_user._verdict

    def unfair(*args, **kwargs):
        summary = summarize(*args, **kwargs)
        summary["status"] = "fail"
        summary["failed_user_windows"] = 0
        summary["windows"][0]["fairness"] = {
            "status": "fail", "ratio": 3.0, "threshold": 2.0, "reasons": ["Throughput ratio exceeds the limit."],
        }
        return summary

    def omit_reasons(*args, **kwargs):
        status, message, reasons = verdict(*args, **kwargs)
        assert status == "fail"
        assert "Observed delivery fairness failed." in message
        assert [reason.code for reason in reasons] == ["delivery_fairness_failed"]
        return status, message, []

    monkeypatch.setattr(runner, "LLMClient", FakeClient)
    monkeypatch.setattr(multi_user_metrics, "summarize", unfair)
    monkeypatch.setattr(multi_user, "_verdict", omit_reasons)
    with pytest.raises(rc.ReasonViolation, match=r"service/multi_user \(fail\): a non-pass check has no reason"):
        run_virtual(monkeypatch, runner.run_suite(settings(levels=[2])))


# --- G2: static pairing gate --------------------------------------------------------------------

# Verdict functions whose status writes PR 2 labelled: (module, function, scope, reasons local).
# ``scope`` limits a function to the statements inside ``for`` loops over that iterable (the
# post-evaluation overlays in the runner; the check-specific rules are covered separately).
VERDICT_FUNCTIONS = [
    ("runner.py", "_finalize_target_checks", "checks", "reasons"),
    ("runner.py", "_checks", None, "why"),
    ("response_evaluation.py", "evaluate_access", None, "why"),
    ("response_evaluation.py", "evaluate_serving", None, "why"),
    ("response_evaluation.py", "evaluate_generation", None, "why"),
    ("response_evaluation.py", "evaluate_context", None, "why"),
    ("first_answer.py", "evaluate_first_answer", None, "why"),
    ("answer_evaluation.py", "evaluate_answer_counts", None, "why"),
    ("answer_evaluation.py", "pack_verdict", None, "why"),
    ("cancellation_results.py", "cancellation_verdict", None, "why"),
    ("stress_evaluation.py", "evaluate_cancellation", None, "why"),
    ("stress_evaluation.py", "evaluate_recovery", None, "why"),
    ("stress_evaluation.py", "_finish", None, "why"),
    ("telemetry.py", "assess_gpu", None, "reasons"),
    # The server-stop row carries the observation code consumed by server_stop_reason.
    ("backend_cancellation.py", "server_stop_result", None, "result:reason"),
    ("runner.py", "_run_suite", None, "reasons"),
    ("check_finalization.py", "apply_cancellation_unfinished", None, "reasons"),
    ("check_finalization.py", "apply_preparation_blockers", None, "reasons"),
    ("check_finalization.py", "apply_client_errors", None, "reasons"),
    ("check_finalization.py", "apply_interruptions", None, "reasons"),
    ("placement_check.py", "evaluate_placement", None, "reasons"),
    ("evidence.py", "_recovered_report", None, "recovered"),
    ("reporting.py", "compare_baseline", None, "baseline_reasons"),
    ("cli.py", "_blocked_before_start", None, "reason"),
    ("summary_model.py", "checks_with_baseline_notes", None, "reasons"),
    ("workloads.py", "_prefix_reuse", None, "reason"),
    ("workloads.py", "results", None, "reason"),
    ("multi_user.py", "result", None, "reasons"),
    ("load_test.py", "result", None, "reasons"),
    ("interaction_evaluation.py", "_evaluate_consistency", None, "reason"),
    ("interaction_evaluation.py", "_evaluate_sessions", None, "reason"),
    ("interaction_evaluation.py", "_evaluate_tools", None, "reason"),
    ("interaction_evaluation.py", "_workload_limits", None, "reason"),
    ("interaction_evaluation.py", "evaluate_workload", None, "reason"),
    ("gateway_access.py", "evaluate_access", None, "why"),
    ("gateway_policy.py", "result", None, "why"),
    ("gateway_attribution.py", "result", None, "why"),
]
# Positions in the tuple each evaluator returns, also checked at the runner handoff.
RETURN_POSITIONS = {
    "evaluate_access": (0, 3),
    "evaluate_serving": (0, 3),
    "evaluate_generation": (0, 3),
    "evaluate_context": (0, 4),
    "evaluate_first_answer": (0, 3),
    "evaluate_answer_counts": (0, 3),
    "pack_verdict": (0, 2),
    "cancellation_verdict": (0, 3),
    "evaluate_cancellation": (0, 4),
    "evaluate_recovery": (0, 4),
    "_finish": (0, 4),
    "assess_gpu": (1, 3),
    "apply_cancellation_unfinished": (0, 2),
    "_prefix_reuse": (0, 2),
    "evaluate_workload": (0, 2),
    "_evaluate_consistency": (0, 2),
    "_evaluate_sessions": (0, 2),
    "_evaluate_tools": (0, 2),
    "_workload_limits": (0, 2),
    "_verdict": (0, 2),
}
# Non-literal status writes, keyed by function (or module:function) and the status expression's source text.
# Exempt only from the literal rule: each must still pair reasons.
NON_LITERAL_STATUSES = {
    ("compare_baseline", "status"): "the baseline ladder's local; every branch sets baseline_reasons",
    ("checks_with_baseline_notes", "states.CHECK_BLOCKED"): "the blocked constant",
    ("_checks", "status"): "the ladder's local, passed to CheckResult with why",
    ("results", "status"): "workload verdict returned by evaluate_workload",
    ("multi_user.py:result", "status"): "multi-user verdict returned by _verdict",
    ("load_test.py:result", "aggregate([p['status'] for p in points])"):
        "the aggregate of the condition statuses; _result_text returns reasons for its deciding conditions",
    ("load_test.py:result", "status"): "the aggregate, passed to CheckResult with reasons",
    ("_evaluate_consistency", "probability_status"): "the logprob comparison returns this verdict with its reason",
    ("_workload_limits", "verdict"): "the workload's verdict and reason are unpacked together",
    ("evaluate_placement", "status"): "the ladder's local, passed to CheckResult with reasons",
    ("evaluate_workload", "prefix"): "the prefix verdict and reason are unpacked together",
    ("gateway_policy.py:result", "summary['status']"):
        "summarize's verdict; summarize fills why beside each outcome sentence (policy label gate)",
    ("gateway_attribution.py:result", "states.GATEWAY_ATTRIBUTION_CHECK_STATUS[data['state']]"):
        "the observation state's check status; why is chosen beside it (attribution label gate)",
    ("gateway_attribution.py:result", "status"): "the state's status above, passed to CheckResult with why",
}
# Status writes allowed without a fresh label, keyed by function and the statement's first source
# line, each with why the label it keeps (or lacks) is right there.
PAIRING_ALLOWED = {
    ("evaluate_answer_counts", "return ('blocked', restart_blocker, metrics, [])"):
        "only saved reassessment supplies this text; live evaluation supplies the restart label in _checks",
    ("evaluate_answer_counts", "return ('blocked', client_error, metrics, [])"):
        "only saved reassessment supplies this text; live evaluation supplies the client label in _checks",
    ("server_stop_result", "result = {'title': 'Cancellation — verify server stopped', 'status': 'inconclusive'"):
        "the initial result is completed by each return, where the observation code is checked",
    ("compare_baseline", "CheckResult(id='baseline', target=name"):
        "baseline_reasons is set on every branch of the ladder above; the lexically last one, [], is its pass branch",
    ("gateway_policy.py:result", "CheckResult(id='gateway_policy'"):
        "why is filled by summarize beside each outcome sentence (policy label gate)",
    ("gateway_attribution.py:result", "status = states.GATEWAY_ATTRIBUTION_CHECK_STATUS[data['state']]"):
        "why is chosen on the branches above from the same state: [] only for verified (pass)",
}
# Statuses in a verdict function that are not check verdicts.
NOT_VERDICTS = {
    ("compare_baseline", "current_check.status if compatible and current_check.status in {'pass', 'fail'} else 'inconclusive'"):
        "a metric comparison row's status",
}
_NON_PASS = {"fail", "inconclusive", "skipped", "blocked"}


def _status_kind(node: ast.AST) -> str:
    """``pass``, ``non_pass``, ``other`` (a string that is not a check status) or ``non_literal``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return "pass" if node.value == "pass" else "non_pass" if node.value in _NON_PASS else "other"
    if isinstance(node, ast.IfExp):
        arms = {_status_kind(node.body), _status_kind(node.orelse)}
        return "non_literal" if "non_literal" in arms else "pass" if arms == {"pass"} else "non_pass"
    return "non_literal"


def _mentions_reasons(node: ast.AST, local: str) -> bool:
    for part in ast.walk(node):
        if isinstance(part, ast.Name) and part.id == local or isinstance(part, ast.Attribute) and part.attr == "reasons":
            return True
        if isinstance(part, ast.Attribute) and part.attr in {"reason", "mapped_reason", "lead"} \
                and isinstance(part.value, ast.Name) and part.value.id == "rc":
            return True
    return False


def _flat(target: ast.AST) -> list[ast.AST]:
    return [item for elt in target.elts for item in _flat(elt)] if isinstance(target, (ast.Tuple, ast.List)) else [target]


def _writes(statement: ast.stmt) -> list[tuple[ast.AST, ast.AST | None]]:
    """``(target, value)`` for each name an assignment writes; value None when it cannot be split."""
    if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or statement.value is None:
        return []
    pairs = []
    for target in getattr(statement, "targets", [getattr(statement, "target", None)]):
        targets = _flat(target)
        values = statement.value.elts if isinstance(statement.value, ast.Tuple) else None
        pairs += [(item, values[index] if values is not None and len(values) == len(targets)
                   else statement.value if len(targets) == 1 else None) for index, item in enumerate(targets)]
    return pairs


def _empty(value: ast.AST | None) -> bool:
    """Literal null, an empty string or an empty sequence labels nothing."""
    return (isinstance(value, ast.Constant) and (value.value is None or value.value == "")
            or isinstance(value, (ast.List, ast.Tuple)) and not value.elts
            or isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "list"
            and not value.args)


def _carried(value: ast.AST | None) -> str | None:
    """The name a pairing value passes on unchanged: ``name`` or ``list(name)``."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "list" \
            and len(value.args) == 1 and not value.keywords:
        value = value.args[0]
    return ast.unparse(value) if isinstance(value, (ast.Name, ast.Attribute)) else None


class _Context:
    """One verdict function: its suites, assignments and allowed unpaired or carried-over sites."""

    def __init__(self, function, names, local, allowed, used):
        self.suites, self.names, self.allowed, self.used = _suites(function), names, allowed, used
        self.local = local.split(":")[-1]
        self.assigned = [(node.lineno, ast.unparse(target), value) for node in ast.walk(function)
                         for target, value in _writes(node)]

    def allows(self, statement) -> bool:
        """An allowed site: its key is the function (or module:function) and the start of the statement's source."""
        source = ast.unparse(statement)
        for key in self.allowed:
            if key[0] in self.names and source.startswith(key[1]):
                self.used.add(key)
                return True
        return False

    def labels(self, value, statement, carry_over_rejected) -> bool:
        """``value`` labels the status written by ``statement``: not empty, not empty by name, not carried over."""
        if value is not None and _empty(value):
            return False
        if carry_over_rejected and isinstance(value, ast.BoolOp) and isinstance(value.op, ast.Or) and any(
                (name := _carried(part)) is not None and self.carries(name, statement) for part in value.values):
            return self.allows(statement)
        name = _carried(value) if value is not None else None
        if name is None:
            return True
        if carry_over_rejected and self.carries(name, statement):
            return self.allows(statement)
        earlier = [(line, item) for line, written, item in self.assigned
                   if written == name and line < statement.lineno and item is not None]
        return not earlier or not _empty(max(earlier, key=lambda pair: pair[0])[1])

    def carries(self, name, statement) -> bool:
        """``name`` is the reasons already held: the local itself, or an object's ``reasons``."""
        return name == self.local or name.endswith(".reasons")


def _pairs(target, written, local, statement, context, literal) -> bool:
    if isinstance(target, ast.Name):
        found = [value for item, value in written if isinstance(item, ast.Name) and item.id == local]
    else:
        receiver = ast.unparse(target.value)
        found = [value for item, value in written if isinstance(item, ast.Attribute) and item.attr == "reasons"
                 and ast.unparse(item.value) == receiver]
    if literal is None:  # Only ask whether a label is written.
        return True if found else None
    return any(context.labels(value, statement, literal) for value in found)


def _suites(function: ast.AST) -> dict[int, list[ast.stmt]]:
    suites = {}
    for node in ast.walk(function):
        for name in ("body", "orelse", "finalbody"):
            block = getattr(node, name, None)
            if isinstance(block, list):
                for statement in block:
                    suites[id(statement)] = block
    return suites


def _scoped_nodes(function: ast.AST, scope: str | None) -> list[ast.AST]:
    nodes = list(ast.walk(function))
    nested = {node for owner in nodes[1:] if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
              for node in ast.walk(owner)}
    if scope is None:
        return [node for node in nodes if node not in nested]
    return [node for loop in nodes if isinstance(loop, ast.For) and ast.unparse(loop.iter) == scope
            for node in ast.walk(loop) if node not in nested]


def _evidence_writes(statement: ast.stmt, receiver: str) -> list[ast.AST]:
    """The status or summary values ``statement`` writes into the evidence dict ``receiver``.

    A summary write without a status keeps the earlier status under a new sentence, so it labels too.
    """
    def keyed(pairs):
        pairs = dict(pairs)
        if "status" in pairs:
            return [pairs["status"]]
        return [ast.Constant("inconclusive")] if "summary" in pairs else []
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target, value = statement.targets[0], statement.value
        if isinstance(target, ast.Name) and target.id == receiver and isinstance(value, ast.Dict):
            return keyed((key.value, item) for key, item in zip(value.keys, value.values)
                         if isinstance(key, ast.Constant))
        if isinstance(target, ast.Subscript) and ast.unparse(target.value) == receiver \
                and isinstance(target.slice, ast.Constant):
            return keyed([(target.slice.value, value)])
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) \
            and ast.unparse(statement.value.func) == receiver + ".update":
        return keyed((keyword.arg, keyword.value) for keyword in statement.value.keywords)
    return []


def _label_written(statement: ast.stmt, label: str) -> ast.AST | None:
    """The value ``statement`` assigns to ``label``, or to ``name[...]`` for a ``label`` spelled ``name[]``."""
    for target, value in _writes(statement):
        if (isinstance(target, ast.Name) and target.id == label
                or isinstance(target, ast.Subscript) and ast.unparse(target.value) + "[]" == label):
            return value if value is not None else statement.value
    return None


def pairing_problems(module: str, source: str, functions, non_literal=None, not_verdicts=None,
                     allowed=None) -> list[str]:
    """G2: every non-pass status write in the listed verdict functions writes reasons with it.

    A ``local`` of the form ``receiver:label`` gates the evidence dict ``receiver`` instead: each
    non-pass status or summary written into it pairs with a write of ``label`` (``label[...]``
    when spelled ``label[]``) in the same suite. Every non-pass returned row also carries its code.
    """
    non_literal = NON_LITERAL_STATUSES if non_literal is None else non_literal
    not_verdicts = NOT_VERDICTS if not_verdicts is None else not_verdicts
    allowed = PAIRING_ALLOWED if allowed is None else allowed
    problems, used, allowed_used = [], set(), set()
    tree = ast.parse(source)
    for name, scope, local in [(fn, scope, local) for mod, fn, scope, local in functions if mod == module]:
        matches = [node for node in ast.walk(tree)
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
        if not matches:
            problems.append(f"{module}: verdict function {name} not found")
            continue
        function = matches[0]
        context = _Context(function, {name, f"{module}:{name}"}, local, allowed, allowed_used)
        suites = context.suites

        def judge(node, value, paired):
            kind = _status_kind(value)
            expression = ast.unparse(value)
            qualified = (f"{module}:{name}", expression)
            key = qualified if qualified in non_literal else (name, expression)
            if key in not_verdicts:
                used.add(key)
                return
            if kind == "non_literal":
                if key not in non_literal:
                    problems.append(f"{module}:{node.lineno}: {name} writes non-literal status {key[1]!r}; list it")
                    return
                used.add(key)
            elif kind != "non_pass":
                return
            if not paired(kind == "non_pass") and not context.allows(node):
                problems.append(f"{module}:{node.lineno}: {name} writes status {key[1]!r} without reasons")

        if ":" in local:
            receiver, label = local.split(":")
            for node in _scoped_nodes(function, scope):
                if not isinstance(node, ast.stmt):
                    continue
                for value in _evidence_writes(node, receiver):
                    if context.allows(node):
                        continue
                    siblings = [_label_written(statement, label) for statement in suites.get(id(node), [node])]
                    judge(node, value, lambda literal: any(
                        item is not None and context.labels(item, node, literal) for item in siblings))
                if isinstance(node, ast.Return) and node.value is not None:
                    value = node.value
                    if (isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr)
                            and ast.unparse(value.left) == receiver):
                        value = value.right
                    fields = {key.value: item for key, item in zip(value.keys, value.values)
                              if isinstance(key, ast.Constant)} if isinstance(value, ast.Dict) else {}
                    judge(node, fields.get("status", ast.Constant("inconclusive")),
                          lambda _: label in fields and context.labels(fields[label], node, False))
            continue
        for node in _scoped_nodes(function, scope):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                written = _writes(node)
                if isinstance(node.value, ast.Call):
                    called = ast.unparse(node.value.func)
                    positions = RETURN_POSITIONS.get(called) if name in {"_checks", "results", "result"} else None
                    if name == "evaluate_workload" and called == "_workload_limits":
                        positions = RETURN_POSITIONS[called]
                    if name == "evaluate_cancellation" and called == "_finish":
                        # Cancellation unpacks the overlay to inspect its final status and attach evidence.
                        args = node.value.args
                        if len(args) <= 6 or ast.unparse(args[6]) != local:
                            problems.append(f"{module}:{node.lineno}: {name} calls _finish without reasons")
                        status_pos, reason_pos = RETURN_POSITIONS[called]
                        targets = [ast.unparse(item) for item, _ in written]
                        if len(targets) <= reason_pos or targets[reason_pos] != local:
                            problems.append(f"{module}:{node.lineno}: {name} discards _finish's reasons")
                        if len(targets) <= status_pos or targets[status_pos] != "final_status":
                            problems.append(f"{module}:{node.lineno}: {name} discards _finish's status")
                        continue
                    if name == "evaluate_cancellation" and called == "sections_of.cancellation_verdict":
                        positions = RETURN_POSITIONS["cancellation_verdict"]
                    if positions:
                        status_pos, reason_pos = positions
                        targets = [ast.unparse(item) for item, _ in written]
                        if (len(targets) <= reason_pos or targets[status_pos] != "status"
                                or targets[reason_pos] != local):
                            problems.append(f"{module}:{node.lineno}: {name} discards {called}'s reasons")
                        continue
                for target, value in written:
                    if not (isinstance(target, ast.Name) and target.id == "status"
                            or isinstance(target, ast.Attribute) and target.attr == "status"):
                        continue
                    value = node.value if value is None else value
                    siblings = [item for statement in suites.get(id(node), [node]) for item in _writes(statement)]
                    # The statement's own label write decides; otherwise a sibling in its suite.
                    own = _pairs(target, written, local, node, context, None)
                    judge(node, value, lambda literal: _pairs(target, written, local, node, context, literal)
                          if own is not None else _pairs(target, siblings, local, node, context, literal))
            elif isinstance(node, ast.Call):
                keywords = {keyword.arg: keyword.value for keyword in node.keywords}
                if "status" in keywords:
                    judge(node, keywords["status"], lambda literal: "reasons" in keywords
                          and _mentions_reasons(keywords["reasons"], local)
                          and context.labels(keywords["reasons"], node, literal))
            elif isinstance(node, ast.Return) and name in RETURN_POSITIONS:
                status_pos, reason_pos = RETURN_POSITIONS[name]
                value = node.value
                if (name in {"evaluate_cancellation", "evaluate_recovery"} and isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Name) and value.func.id == "_finish"):
                    # The two stress ladders forward their reasons into the shared answer overlay.
                    paired = len(value.args) > 6 and ast.unparse(value.args[6]) == local
                elif isinstance(value, ast.Tuple) and len(value.elts) > reason_pos:
                    status_value, reasons = value.elts[status_pos], value.elts[reason_pos]
                    paired = _status_kind(status_value) == "pass" or (
                        _mentions_reasons(reasons, local) and context.labels(reasons, node, False))
                else:
                    paired = False
                if not paired and not context.allows(node):
                    problems.append(f"{module}:{node.lineno}: {name} returns a verdict without reasons")
            elif isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                for element in node.value.elts:
                    if _status_kind(element) in {"non_pass", "pass"}:
                        judge(node, element, lambda literal: any(
                            _mentions_reasons(other, local) and context.labels(other, node, literal)
                            for other in node.value.elts if other is not element))
                        break
    names = {fn for mod, fn, _, _ in functions if mod == module}
    for key in set(non_literal) | set(not_verdicts):
        if any(key[0] in {name, f"{module}:{name}"} for name in names) and key not in used:
            problems.append(f"{module}: listed status {key} no longer exists")
    for key in allowed:
        if any(key[0] in {name, f"{module}:{name}"} for name in names) and key not in allowed_used:
            problems.append(f"{module}: allowed site {key} no longer exists")
    return problems


def test_every_non_pass_status_write_in_the_verdict_functions_writes_reasons():
    problems = []
    for module in sorted({module for module, *_ in VERDICT_FUNCTIONS}):
        problems += pairing_problems(module, (SRC / module).read_text(encoding="utf-8"), VERDICT_FUNCTIONS)
    assert problems == []


_FN = [("m.py", "verdict", None, "reasons")]


@pytest.mark.parametrize(("source", "problem"), [
    ("def verdict():\n    status = 'fail'\n", "writes status \"'fail'\" without reasons"),
    ("def verdict():\n    status, summary = 'blocked', 'x'\n", "without reasons"),
    ("def verdict(check):\n    check.status = 'inconclusive'\n    other.reasons = []\n", "without reasons"),
    ("def verdict(check):\n    check.status, check.summary = 'skipped', 'x'\n", "without reasons"),
    ("def verdict():\n    return CheckResult(id='a', status='fail', summary='x')\n", "without reasons"),
    ("def verdict():\n    return 'fail', 'summary'\n", "without reasons"),
    ("def verdict():\n    outcome(status='inconclusive', text='x')\n", "without reasons"),
    ("def verdict(row):\n    row.update(status='fail')\n", "without reasons"),
    ("def verdict(x):\n    status = 'blocked' if x else 'fail'\n", "without reasons"),
    ("def verdict(x):\n    status = 'pass' if x else 'inconclusive'\n", "without reasons"),
    ("def verdict(x):\n    if x:\n        status = 'fail'\n    reasons = [rc.reason('internal_error')]\n", "without reasons"),
    ("def verdict(x):\n    status = x.status\n    reasons = []\n", "non-literal status 'x.status'; list it"),
    ("def verdict(x):\n    CheckResult(status=x, reasons=[])\n", "non-literal status 'x'; list it"),
    ("def other():\n    pass\n", "verdict function verdict not found"),
    # A literal empty list labels nothing.
    ("def verdict():\n    status = 'fail'\n    reasons = []\n", "without reasons"),
    ("def verdict():\n    status, summary, reasons = 'fail', 'x', []\n", "without reasons"),
    ("def verdict(check):\n    check.status = 'blocked'\n    check.reasons = list()\n", "without reasons"),
    ("def verdict():\n    return CheckResult(id='a', status='fail', summary='x', reasons=[])\n", "without reasons"),
    ("def verdict(row):\n    row.update(status='inconclusive', reasons=[])\n", "without reasons"),
    # A name whose nearest earlier assignment is empty labels nothing (mutant M6b).
    ("def verdict():\n    why = []\n    status, reasons = 'fail', why\n", "without reasons"),
    ("def verdict():\n    why = ()\n    status = 'fail'\n    reasons = list(why)\n", "without reasons"),
    ("def verdict(check):\n    why = list()\n    check.status, check.reasons = 'blocked', why\n", "without reasons"),
    ("def verdict():\n    why = []\n    CheckResult(status='fail', reasons=why)\n", "without reasons"),
    # A carried-over label for a new literal status is the earlier status's reason (mutant M7b).
    ("def verdict():\n    reasons = [rc.reason('internal_error')]\n    status, summary, reasons = 'inconclusive', 'x', reasons\n",
     "without reasons"),
    ("def verdict():\n    status = 'fail'\n    reasons = list(reasons)\n", "without reasons"),
    ("def verdict(check):\n    check.status, check.reasons = 'skipped', check.reasons\n", "without reasons"),
    ("def verdict(row):\n    row.update(status='fail', reasons=reasons)\n", "without reasons"),
    ("def verdict():\n    status, reasons = 'fail', reasons or [rc.reason('internal_error')]\n", "without reasons"),
    ("def verdict(check):\n    check.status, check.reasons = 'blocked', check.reasons or [rc.reason('internal_error')]\n",
     "without reasons"),
    ("def verdict():\n    CheckResult(status='fail', reasons=list(reasons) or [rc.reason('internal_error')])\n",
     "without reasons"),
])
def test_pairing_gate_fails_for_each_unpaired_form(source, problem):
    assert any(problem in found for found in pairing_problems("m.py", source, _FN, {}, {})), \
        pairing_problems("m.py", source, _FN, {}, {})


@pytest.mark.parametrize("source", [
    "def verdict():\n    status, summary, reasons = 'fail', 'x', [rc.reason('internal_error')]\n",
    "def verdict(x):\n    if x:\n        status = 'fail'\n        reasons = [rc.reason('internal_error')]\n",
    "def verdict(check):\n    check.status = 'inconclusive'\n    check.reasons = rc.lead(rc.reason('not_dispatched'), check.reasons)\n",
    "def verdict():\n    return CheckResult(id='a', status='fail', summary='x', reasons=[rc.reason('internal_error')])\n",
    "def verdict():\n    return CheckResult(id='a', status='pass', summary='x', reasons=[])\n",
    "def verdict():\n    return 'fail', 'summary', [rc.reason('internal_error')]\n",
    "def verdict(row):\n    row.update(status='fail', reasons=[rc.reason('internal_error')])\n",
    # A name labels when its nearest earlier assignment is not empty.
    "def verdict():\n    why = [rc.reason('internal_error')]\n    status, reasons = 'fail', why\n",
    "def verdict(x):\n    why = []\n    why = [rc.reason('internal_error')]\n    status, reasons = 'fail', list(why)\n",
    # A carried-over label is fine for a non-literal status.
    "def verdict(x):\n    status, reasons = x.status, reasons\n",
    "def verdict(x):\n    status = 'pass' if x else 'pass'\n    check.status = 'pass'\n    record.status = 'completed'\n",
    "def verdict(x):\n    status = x.status\n    reasons = x.reasons\n",  # listed below
    "def unrelated():\n    status = 'fail'\n\ndef verdict():\n    pass\n",
])
def test_pairing_gate_accepts_paired_writes(source):
    assert pairing_problems("m.py", source, _FN, {("verdict", "x.status"): "listed"}, {}) in (
        [], ["m.py: listed status ('verdict', 'x.status') no longer exists"])


def test_pairing_gate_allows_listed_sites_and_reports_stale_ones():
    source = "def verdict():\n    status, summary, reasons = 'fail', 'x', reasons\n"
    allowed = {("verdict", "status, summary, reasons = ('fail'"): "why"}
    assert pairing_problems("m.py", source, _FN, {}, {}, allowed) == []
    assert pairing_problems("m.py", "def verdict():\n    pass\n", _FN, {}, {}, allowed) == [
        "m.py: allowed site ('verdict', \"status, summary, reasons = ('fail'\") no longer exists"]


_EVIDENCE = [("m.py", "verdict", None, "evidence:labels[]")]


@pytest.mark.parametrize(("source", "problems"), [
    # Each non-pass status or summary written into the evidence dict pairs a label in its suite.
    ("def verdict():\n    evidence = {'status': 'inconclusive', 'summary': 'x'}\n"
     "    labels[t] = rc.reason('internal_error')\n", []),
    ("def verdict():\n    evidence = {'status': 'inconclusive', 'summary': 'x'}\n", [2]),
    ("def verdict(x):\n    if x:\n        evidence.update(status='blocked', summary='y')\n        return\n"
     "    labels[t] = rc.reason('internal_error')\n", [3]),
    ("def verdict(x):\n    if x:\n        evidence['summary'] = 'y'\n        labels[t] = rc.reason('internal_error')\n", []),
    ("def verdict(x):\n    if x:\n        evidence['summary'] = 'y'\n", [3]),
    ("def verdict(x):\n    evidence.update(status='pass', summary='z')\n    evidence['runtime'] = x\n", []),
    ("def verdict(x):\n    evidence.update(status='fail')\n    labels[t] = []\n", [2]),
    # Binding the label dict itself labels nothing.
    ("def verdict(run):\n    labels = run.labels\n    evidence = {'status': 'inconclusive'}\n", [3]),
])
def test_pairing_gate_pairs_evidence_writes_with_a_label(source, problems):
    assert [int(problem.split(":")[1]) for problem in pairing_problems("m.py", source, _EVIDENCE, {}, {})] == problems


def test_pairing_gate_scopes_a_function_to_its_overlay_loops_and_checks_listed_sites():
    source = ("def verdict(result):\n    status = 'fail'\n    for check in result + more:\n"
              "        check.status = 'inconclusive'\n")
    scoped = [("m.py", "verdict", "result + more", "reasons")]
    assert pairing_problems("m.py", source, scoped, {}, {}) == [
        "m.py:4: verdict writes status \"'inconclusive'\" without reasons"]
    # A listed non-literal site must still pair reasons; a listed non-verdict is skipped.
    assert pairing_problems("m.py", "def verdict(x):\n    status = x.status\n", _FN,
                            {("verdict", "x.status"): "listed"}, {}) == [
        "m.py:2: verdict writes status 'x.status' without reasons"]
    assert pairing_problems("m.py", "def verdict(x):\n    status = x.status\n", _FN,
                            {}, {("verdict", "x.status"): "row"}) == []


def test_pairing_gate_fails_when_a_real_overlay_loses_its_reason():
    source = (SRC / "check_finalization.py").read_text(encoding="utf-8")
    line = "            check.reasons = rc.lead(run.stop_cause_reason(check.target), context)\n"
    assert line in source
    problems = pairing_problems("check_finalization.py", source.replace(line, ""), VERDICT_FUNCTIONS)
    assert len(problems) == 1 and "apply_interruptions writes status \"'inconclusive'\" without reasons" in problems[0]


@pytest.mark.parametrize(("module", "function", "old", "new", "problem"), [
    ("response_evaluation.py", "evaluate_serving",
     'why = [rc.reason("rate_limited", rate_limited=metrics["rate_limited"])]', "why = []",
     "evaluate_serving writes status \"'inconclusive'\" without reasons"),
    ("response_evaluation.py", "evaluate_serving", "return status, summary, metrics, why",
     "return status, summary, metrics, []", "evaluate_serving returns a verdict without reasons"),
    ("runner.py", "_checks", "status, summary, metrics, why = evaluate_serving(",
     "status, summary, metrics, _ = evaluate_serving(", "_checks discards evaluate_serving's reasons"),
    ("stress_evaluation.py", "evaluate_recovery", 'return _finish("recovery", records, warm, status, summary, metrics, why,',
     'return _finish("recovery", records, warm, status, summary, metrics, [],',
     "evaluate_recovery returns a verdict without reasons"),
    ("cancellation_results.py", "cancellation_verdict", ', rc.lead(why, [])', ', []',
     "cancellation_verdict returns a verdict without reasons"),
    ("stress_evaluation.py", "evaluate_cancellation", "status, summary, cause, why = sections_of.cancellation_verdict(",
     "status, summary, cause, _ = sections_of.cancellation_verdict(",
     "evaluate_cancellation discards sections_of.cancellation_verdict's reasons"),
    ("stress_evaluation.py", "evaluate_cancellation",
     '"cancellation", records, warm, status, summary, metrics, why,',
     '"cancellation", records, warm, status, summary, metrics, [],',
     "evaluate_cancellation calls _finish without reasons"),
    ("stress_evaluation.py", "evaluate_cancellation", "final_status, summary, metrics, detail, why = _finish(",
     "final_status, summary, metrics, detail, _ = _finish(", "evaluate_cancellation discards _finish's reasons"),
    ("stress_evaluation.py", "evaluate_cancellation", "final_status, summary, metrics, detail, why = _finish(",
     "_, summary, metrics, detail, why = _finish(", "evaluate_cancellation discards _finish's status"),
    ("backend_cancellation.py", "server_stop_result", '"reason": "kept_running",', '',
     "server_stop_result writes status \"'fail'\" without reasons"),
    ("backend_cancellation.py", "server_stop_result", '"reason": reason, "summary": summary or',
     '"reason": "", "summary": summary or', "server_stop_result writes status \"'inconclusive'\" without reasons"),
    ("check_finalization.py", "apply_cancellation_unfinished", 'rc.lead(rc.reason("unfinished"), reasons))', '[])',
     "apply_cancellation_unfinished returns a verdict without reasons"),
    ("interaction_evaluation.py", "_evaluate_sessions",
     'rc.reason("session_concurrency_below_two", concurrency=settings.concurrency)', "None",
     "_evaluate_sessions writes status \"'inconclusive'\" without reasons"),
    ("workloads.py", "results", "status, summary, reason, metrics = evaluate_workload(",
     "status, summary, _, metrics = evaluate_workload(", "results discards evaluate_workload's reasons"),
    ("load_test.py", "result", "reasons=reasons,", "reasons=[],",
     "result writes status 'status' without reasons"),
])
def test_pairing_gate_fails_when_a_real_evaluator_loses_its_reason(module, function, old, new, problem):
    source = (SRC / module).read_text(encoding="utf-8")
    [owner] = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == function]
    lines = source.splitlines(keepends=True)
    start, end = owner.lineno - 1, owner.end_lineno
    body = "".join(lines[start:end])
    assert body.count(old) == 1
    mutant = "".join(lines[:start]) + body.replace(old, new) + "".join(lines[end:])
    problems = pairing_problems(module, mutant, VERDICT_FUNCTIONS)
    assert len(problems) == 1 and problems[0].startswith(f"{module}:") and problems[0].endswith(f": {problem}"), problems


def _appends_to(statement, name):
    call = statement.value if isinstance(statement, ast.Expr) else None
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr == "append" and isinstance(call.func.value, ast.Name)
            and call.func.value.id == name)


def _multi_user_sentence_problems(source):
    [verdict] = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "_verdict"]
    suites = _suites(verdict)
    # A failed recovery comparison also fails its users, whose reason covers this detail.
    recovery_details = {id(statement) for branch in ast.walk(verdict) if isinstance(branch, ast.If)
                        and isinstance(branch.test, ast.Name) and branch.test.id == "recovery_failures"
                        for statement in branch.body}
    problems = []
    for sentence in ast.walk(verdict):
        if not _appends_to(sentence, "messages") or id(sentence) in recovery_details:
            continue
        if not any(_appends_to(statement, "reasons") for statement in suites[id(sentence)]):
            problems.append(f"multi_user.py:{sentence.lineno}: failure sentence has no reason in its branch")
    return problems


def test_multi_user_pairs_failure_sentences_with_reasons():
    source = (SRC / "multi_user.py").read_text(encoding="utf-8")
    assert _multi_user_sentence_problems(source) == []


def test_multi_user_sentence_gate_rejects_a_missing_fairness_reason():
    source = (SRC / "multi_user.py").read_text(encoding="utf-8")
    [fairness] = [node for node in ast.walk(ast.parse(source)) if _appends_to(node, "reasons")
                  and ast.unparse(node).startswith("reasons.append(rc.reason('delivery_fairness_failed'")]
    lines = source.splitlines(keepends=True)
    mutant = "".join(lines[:fairness.lineno - 1] + lines[fairness.end_lineno:])
    [problem] = _multi_user_sentence_problems(mutant)
    assert problem.endswith("failure sentence has no reason in its branch")


# --- Gateway policy label gate --------------------------------------------------------------------
# summarize labels through its nested ``outcome`` (each sentence with its ``label``), the stop
# sentence through labels written where _execute or credential_issue writes it.

def _blocks(function: ast.AST) -> list[list[ast.stmt]]:
    return list({id(block): block for block in _suites(function).values()}.values())


def _function(tree: ast.AST, name: str):
    return next(node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == name)


def policy_label_problems(source: str) -> list[str]:
    tree = ast.parse(source)
    problems = []
    for call in ast.walk(_function(tree, "summarize")):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "outcome"):
            continue
        status = call.args[2] if len(call.args) > 2 else ast.Constant("inconclusive")
        if isinstance(status, ast.Constant) and status.value == "pass":
            continue
        label = next((keyword.value for keyword in call.keywords if keyword.arg == "label"), None)
        if label is None or _empty(label):
            problems.append(f"{call.lineno}: outcome writes a sentence without its label")
    for suite in _blocks(_function(tree, "credential_issue")):
        for index, statement in enumerate(suite):
            if isinstance(statement, ast.Return) and isinstance(statement.value, ast.Constant) \
                    and isinstance(statement.value.value, str):
                before = ast.unparse(suite[index - 1]) if index else ""
                if not before.startswith("labels.append(rc.reason("):
                    problems.append(f"{statement.lineno}: credential_issue returns a sentence without its label")
    for suite in _blocks(_function(tree, "_execute")):
        for index, statement in enumerate(suite):
            text = ast.unparse(statement) if isinstance(statement, (ast.Expr, ast.Assign)) else ""
            if "budget_limited=True" in text or "credential_issue=True" in text \
                    or text.startswith("observation['budget_limited'] = True"):
                if not any(ast.unparse(later).startswith("run.gateway_policy_reasons[target.name] = ")
                           for later in suite[index + 1:index + 2]):
                    problems.append(f"{statement.lineno}: _execute writes a stop without its label")
    return problems


def test_gateway_policy_sentences_carry_their_labels():
    assert policy_label_problems((SRC / "gateway_policy.py").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(("old", "new", "problem"), [
    ('label=[rc.reason("no_policy_rejection_observed")]', "label=[]", "outcome writes a sentence without its label"),
    (',\n                       label=[rc.reason("gateway_capability_unsupported")])', ")",
     "outcome writes a sentence without its label"),
    ('        labels.append(rc.reason("credentials_not_distinct"))\n', "",
     "credential_issue returns a sentence without its label"),
    ('        run.gateway_policy_reasons[target.name] = labels\n', "", "_execute writes a stop without its label"),
    ('                run.gateway_policy_reasons[target.name] = [rc.reason("budget_limited")]\n', "",
     "_execute writes a stop without its label"),
])
def test_gateway_policy_label_gate_bites(old, new, problem):
    source = (SRC / "gateway_policy.py").read_text(encoding="utf-8")
    mutated = source.replace(old, new, 1)
    assert mutated != source
    assert [item.split(": ", 1)[1] for item in policy_label_problems(mutated)] == [problem]


# --- Gateway attribution label gate ----------------------------------------------------------------
# The attribution sentence lives in the observation dict, so its label is written beside each sentence
# write (run.gateway_attribution_reasons, read by result()). An _assess result labels through ``labels=``
# unless the next statement replaces its sentence.

def _sentence_writes(function, label_prefix):
    problems = []
    for suite in _blocks(function):
        for index, statement in enumerate(suite):
            if not isinstance(statement, (ast.Expr, ast.Assign)):
                continue
            text = ast.unparse(statement)
            assessed = "_assess(" in text
            if not (" reason=" in text or "(reason=" in text or "_state(" in text or assessed):
                continue
            following = [ast.unparse(later) for later in suite[index + 1:index + 3]]
            if assessed and ("labels=" in text or following and "reason=" in following[0]):
                continue
            if assessed and any(isinstance(later, ast.If) and all(
                    any(ast.unparse(item).startswith(label_prefix) for item in branch)
                    for branch in (later.body, later.orelse)) for later in suite[index + 1:index + 3]):
                continue  # every branch of the next ``if`` replaces the sentence with its own label
            if assessed or not any(later.startswith(label_prefix) for later in following):
                problems.append(f"{statement.lineno}: {function.name} writes a sentence without its label")
    return problems


def attribution_label_problems(source: str, runner_source: str) -> list[str]:
    tree = ast.parse(source)
    problems = _sentence_writes(_function(tree, "_execute"), "labels[target.name] = ")
    for suite in _blocks(_function(tree, "_assess")):
        for index, statement in enumerate(suite):
            if ast.unparse(statement).startswith("totals.update(state="):
                if not ast.unparse(suite[index + 1]).startswith("labels[:] = ") if index + 1 < len(suite) else True:
                    problems.append(f"{statement.lineno}: _assess writes a sentence without its label")
    problems += _sentence_writes(_function(ast.parse(runner_source), "_deferred_attribution"),
                                 "run.gateway_attribution_reasons[target.name] = ")
    return problems


def test_gateway_attribution_sentences_carry_their_labels():
    assert attribution_label_problems((SRC / "gateway_attribution.py").read_text(encoding="utf-8"),
                                      (SRC / "runner.py").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(("module", "old", "new", "problem"), [
    ("gateway_attribution.py", '        labels[target.name] = [rc.reason("gateway_profile_unsupported")]\n', "",
     "_execute writes a sentence without its label"),
    ("gateway_attribution.py", '            labels[target.name] = [rc.reason("time_limited")]\n        if budget_limited',
     "        if budget_limited", "_execute writes a sentence without its label"),
    ("gateway_attribution.py", '                    labels[target.name] = [rc.reason("spend_log_collection_incomplete", '
                               'attempts=attempts)]\n', "", "_execute writes a sentence without its label"),
    ("gateway_attribution.py", ", labels=assessed)", ")", "_execute writes a sentence without its label"),
    ("gateway_attribution.py", '        labels[:] = [rc.reason("attribution_mismatch", '
                               'mismatched_requests=totals["mismatched_requests"])]\n', "",
     "_assess writes a sentence without its label"),
    ("runner.py", '        run.gateway_attribution_reasons[target.name] = (\n'
                  '            run.failed_restart_reasons(target.name) or [rc.reason("restart_not_ready")])\n', "",
     "_deferred_attribution writes a sentence without its label"),
])
def test_gateway_attribution_label_gate_bites(module, old, new, problem):
    sources = {name: (SRC / name).read_text(encoding="utf-8") for name in ("gateway_attribution.py", "runner.py")}
    mutated = sources[module].replace(old, new, 1)
    assert mutated != sources[module]
    sources[module] = mutated
    found = attribution_label_problems(sources["gateway_attribution.py"], sources["runner.py"])
    assert [item.split(": ", 1)[1] for item in found] == [problem]


# --- G3: static call gate -----------------------------------------------------------------------

def _rc_call(node: ast.AST, name: str) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == name
            and isinstance(node.func.value, ast.Name) and node.func.value.id in {"rc", "reason_codes"})


def call_problems(module: str, source: str) -> list[str]:
    """G3: every ``rc.reason`` call names a registered literal code with exactly its params."""
    problems = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("reason_codes") \
                and any(alias.name in {"reason", "mapped_reason"} for alias in node.names):
            problems.append(f"{module}:{node.lineno}: call the helpers as rc.reason / rc.mapped_reason")
        if _rc_call(node, "reason"):
            code = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
            spec = rc.VERDICT_REASONS.get(code)
            if spec is None:
                problems.append(f"{module}:{node.lineno}: reason code {ast.unparse(node.args[0]) if node.args else None} is not a registered literal")
                continue
            names = [keyword.arg for keyword in node.keywords]
            if len(node.args) != 1 or None in names:
                problems.append(f"{module}:{node.lineno}: {code} takes only keyword params")
            elif missing := set(spec.required) - set(names):
                problems.append(f"{module}:{node.lineno}: {code} lacks {sorted(missing)}")
            elif extra := set(names) - set(spec.required) - set(spec.optional):
                problems.append(f"{module}:{node.lineno}: {code} has undeclared {sorted(extra)}")
            for keyword in node.keywords:
                if keyword.arg in spec.values:
                    # Literal arguments are checked here; non-literal ones only at runtime (G1).
                    literals = [part for part in ([keyword.value] if isinstance(keyword.value, ast.Constant)
                                                  else getattr(keyword.value, "elts", []) if isinstance(keyword.value, ast.List) else [])
                                if isinstance(part, ast.Constant)]
                    allowed = rc._allowed(spec.values[keyword.arg])
                    if bad := [part.value for part in literals if part.value not in allowed]:
                        problems.append(f"{module}:{node.lineno}: {code} {keyword.arg} {bad} is outside its vocabulary")
        if _rc_call(node, "mapped_reason"):
            table = node.args[0] if node.args else None
            if not (isinstance(table, ast.Attribute) and isinstance(table.value, ast.Name)
                    and table.value.id == "rc" and table.attr in rc.VERDICT_REASON_MAPS
                    and getattr(rc, table.attr, None) is rc.VERDICT_REASON_MAPS[table.attr]):
                problems.append(f"{module}:{node.lineno}: mapped_reason needs a table from VERDICT_REASON_MAPS")
    return problems


def test_every_reason_call_uses_a_registered_code_with_its_params():
    problems = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name != "reason_codes.py":
            problems += call_problems(path.name, path.read_text(encoding="utf-8"))
    assert problems == []


def test_every_mapping_table_maps_to_registered_codes_with_declared_params():
    for name, table in rc.VERDICT_REASON_MAPS.items():
        assert getattr(rc, name) is table
        for value in table.values():
            code, fixed = (value, {}) if isinstance(value, str) else value
            spec = rc.VERDICT_REASONS[code]
            assert set(fixed) <= set(spec.required) | set(spec.optional)


def _load_condition_verdicts(source):
    """Status/code pairs, with the parameter names supplied by each group verdict."""
    from giraffe.concurrent_load import window_cause

    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    for call in _scoped_nodes(functions["_score_group"], None):
        if not (isinstance(call, ast.Call) and ast.unparse(call.func) == "result"):
            continue
        status, code = call.args[:2]
        assert isinstance(status, ast.Constant), ast.unparse(call)
        if status.value == "pass":
            continue
        if isinstance(code, ast.Constant):
            yield status.value, code.value, {keyword.arg for keyword in call.keywords}
        else:
            assert isinstance(code, ast.Call) and ast.unparse(code.func) == "window_cause", ast.unparse(call)
            for stop in (states.STOP_REQUEST_BUDGET, states.STOP_MAX_DURATION, states.STOP_ERROR_THRESHOLD):
                yield status.value, window_cause(stop), None

    owner = functions["_calculate_point"]
    suites = _suites(owner)
    for statement in _scoped_nodes(owner, None):
        for name, code in _writes(statement):
            if not isinstance(name, ast.Name) or name.id != "code" or _empty(code):
                continue
            if isinstance(code, ast.Constant):
                [status] = [value.value for sibling in suites[id(statement)] for target, value in _writes(sibling)
                            if isinstance(target, ast.Name) and target.id == "status" and isinstance(value, ast.Constant)]
                yield status, code.value, None
            else:
                # Group decisions are covered above. The fallback labels an inconclusive comparison.
                code = statement.value if code is None else code
                assert isinstance(code, ast.Call) and ast.unparse(code.func) == "next", ast.unparse(statement)
                yield "inconclusive", ast.literal_eval(code.args[1].elts[0]), None


def _load_condition_reason_problems(source):
    problems = set()
    # These reasons get their required parameters from the target or point, outside the scorer.
    group_independent = {"context_exceeded", "load_not_delivered"}
    for status, code, params in _load_condition_verdicts(source):
        mapped = rc.LOAD_POINT_REASONS.get(code)
        reason_code = mapped[0] if isinstance(mapped, tuple) else mapped
        spec = rc.VERDICT_REASONS.get(reason_code)
        if spec is None or status not in spec.statuses:
            problems.add(f"{status} Load condition {code!r} has no matching verdict reason")
        elif params is not None and code not in group_independent:
            if missing := set(spec.required) - params:
                problems.add(f"Load group {code!r} lacks required reason params {sorted(missing)}")
    return sorted(problems)


def test_every_nonpass_load_condition_code_maps_to_a_reason_that_allows_its_status():
    source = (SRC / "load_test.py").read_text(encoding="utf-8")
    assert _load_condition_reason_problems(source) == []


@pytest.mark.parametrize(("original", "replacement", "problem"), [
    ('"fail", "calibration_failed",', '"fail", "unknown_calibration",',
     "fail Load condition 'unknown_calibration' has no matching verdict reason"),
    ('code = "interference_slowdown"', 'code = "missing_timing"',
     "fail Load condition 'missing_timing' has no matching verdict reason"),
    ('            count=sum(count == 0 for count in group["case_coverage"].values()),\n', '',
     "Load group 'missing_case_coverage' lacks required reason params ['count']"),
])
def test_load_condition_code_gate_rejects_invalid_branch_reasons(original, replacement, problem):
    source = (SRC / "load_test.py").read_text(encoding="utf-8")
    assert source.count(original) == 1
    assert _load_condition_reason_problems(source.replace(original, replacement)) == [problem]


@pytest.mark.parametrize(("source", "problem"), [
    ("rc.reason('made_up')", "'made_up' is not a registered literal"),
    ("rc.reason(code)", "code is not a registered literal"),
    ("rc.reason('error_threshold_reached')", "error_threshold_reached lacks ['max_errors']"),
    ("rc.reason('not_dispatched', url='x')", "not_dispatched has undeclared ['url']"),
    ("rc.reason('not_dispatched', **params)", "not_dispatched takes only keyword params"),
    ("rc.reason('internal_error', 'extra')", "internal_error takes only keyword params"),
    ("rc.mapped_reason(TABLE, key)", "mapped_reason needs a table from VERDICT_REASON_MAPS"),
    ("rc.mapped_reason(rc.NOT_A_TABLE, key)", "mapped_reason needs a table from VERDICT_REASON_MAPS"),
    ("from giraffe.reason_codes import reason", "call the helpers as rc.reason"),
    ("rc.reason('client_setup_failed', setup_cause='exception text')",
     "client_setup_failed setup_cause ['exception text'] is outside its vocabulary"),
    ("rc.reason('blocked_before_start', blocker='disk_full')", "blocked_before_start blocker ['disk_full'] is outside"),
    ("rc.reason('endpoint_unavailable', error_classes=['ConnectError', 'KeyError'])",
     "endpoint_unavailable error_classes ['KeyError'] is outside its vocabulary"),
    ("rc.reason('baseline_check_not_covered', missing_checks=['serving'])\n"
     "rc.reason('baseline_partially_comparable', reason_codes=['invented'], missing_checks=[])",
     "baseline_partially_comparable reason_codes ['invented'] is outside its vocabulary"),
    ("rc.reason('baseline_check_not_covered', missing_checks=['x'])",
     "baseline_check_not_covered missing_checks ['x'] is outside its vocabulary"),
])
def test_call_gate_fails_for_each_bad_call(source, problem):
    problems = call_problems("m.py", source)
    assert len(problems) == 1 and problem in problems[0], problems


def test_call_gate_accepts_good_calls():
    assert call_problems("m.py", "rc.reason('error_threshold_reached', max_errors=3)\n"
                                 "rc.reason('budget_limited')\nrc.reason('time_limited', minimum_seconds=1)\n"
                                 "rc.reason('client_setup_failed', setup_cause='local_os_error')\n"
                                 "rc.reason('client_setup_failed', setup_cause=cause)\n"
                                 "rc.reason('endpoint_unavailable', error_classes=['ConnectError', name])") == []


# --- G4: coverage gate --------------------------------------------------------------------------

def _parametrized_values(function: ast.AST, module_values: dict, name: str) -> list[ast.AST]:
    values = []
    for decorator in function.decorator_list:
        if not (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "parametrize" and len(decorator.args) >= 2):
            continue
        names, rows = decorator.args[:2]
        names = ([part.strip() for part in names.value.split(",")] if isinstance(names, ast.Constant)
                 else [part.value for part in getattr(names, "elts", []) if isinstance(part, ast.Constant)])
        if name not in names:
            continue
        rows = module_values.get(rows.id, rows) if isinstance(rows, ast.Name) else rows
        for row in getattr(rows, "elts", []):
            if isinstance(row, ast.Call) and isinstance(row.func, ast.Attribute) and row.func.attr == "param":
                row = ast.Tuple(elts=row.args) if len(names) > 1 else (row.args[0] if row.args else None)
            if len(names) == 1:
                values.append(row)
            elif isinstance(row, ast.Tuple) and len(row.elts) == len(names):
                values.append(row.elts[names.index(name)])
    return values


def _literal_sentence(value: ast.AST | None, function, module_values) -> bool:
    """A string literal, a choice between literals, or a parameter fed only literals."""
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return True
    if isinstance(value, ast.IfExp):
        return all(_literal_sentence(arm, function, module_values) for arm in (value.body, value.orelse))
    if isinstance(value, ast.Name) and value.id in {arg.arg for arg in function.args.args}:
        fed = _parametrized_values(function, module_values, value.id)
        return bool(fed) and all(_literal_sentence(item, function, module_values) for item in fed)
    return False


def sentence_problems(path, tree: ast.AST) -> list[str]:
    """G4: ``sentence=`` names the expected text itself, never the check's own output."""
    module_values = {target.id: node.value for node in getattr(tree, "body", [])
                     if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)}
    problems = []
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in ast.walk(function):
            if isinstance(call, ast.Call) and getattr(call.func, "id", getattr(call.func, "attr", None)) == "assert_reasons":
                sentence = next((keyword.value for keyword in call.keywords if keyword.arg == "sentence"), None)
                if not _literal_sentence(sentence, function, module_values):
                    problems.append(f"{path.name}:{call.lineno}: sentence= is not a string literal")
    return problems


def test_every_asserted_sentence_is_a_literal():
    problems = []
    for path in sorted(TESTS.rglob("test_*.py")):
        problems += sentence_problems(path, ast.parse(path.read_text(encoding="utf-8")))
    assert problems == []


@pytest.mark.parametrize(("source", "ok"), [
    ("def test_a(check):\n    assert_reasons(check, 'x', sentence='Words.')\n", True),
    ("def test_a(check, y):\n    assert_reasons(check, 'x', sentence='A.' if y else 'B.')\n", True),
    ("@pytest.mark.parametrize('s', ['A.', 'B.'])\ndef test_a(check, s):\n    assert_reasons(check, 'x', sentence=s)\n", True),
    ("def test_a(check):\n    assert_reasons(check, 'x', sentence=check.summary)\n", False),
    ("def test_a(check, n):\n    assert_reasons(check, 'x', sentence=f'{n} left.')\n", False),
    ("def test_a(check, s):\n    assert_reasons(check, 'x', sentence=s)\n", False),
])
def test_sentence_gate_takes_only_literals(source, ok):
    from pathlib import Path
    assert (sentence_problems(Path("t.py"), ast.parse(source)) == []) is ok


def asserted_codes(tree: ast.AST) -> set[str]:
    """Codes given to ``assert_reasons`` as its code argument, literally or through ``parametrize``."""
    codes = set()
    module_values = {target.id: node.value for node in getattr(tree, "body", [])
                     if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)}
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {arg.arg for arg in function.args.args}
        for call in ast.walk(function):
            if not (isinstance(call, ast.Call) and len(call.args) >= 2 and (
                    isinstance(call.func, ast.Name) and call.func.id == "assert_reasons"
                    or isinstance(call.func, ast.Attribute) and call.func.attr == "assert_reasons")):
                continue
            code = call.args[1]
            if isinstance(code, ast.Constant) and code.value in rc.VERDICT_REASONS:
                codes.add(code.value)
            elif isinstance(code, ast.Name) and code.id in params:
                codes |= {fed.value for fed in _parametrized_values(function, module_values, code.id)
                          if isinstance(fed, ast.Constant) and fed.value in rc.VERDICT_REASONS}
    return codes


@pytest.mark.parametrize(("source", "expected"), [
    ("def test_a():\n    assert_reasons(check, 'internal_error', sentence='x')", {"internal_error"}),
    ("def test_a():\n    reasons.assert_reasons(check, 'internal_error', sentence='x')", {"internal_error"}),
    ("@pytest.mark.parametrize(('x', 'code'), [(1, 'internal_error'), pytest.param(2, 'not_dispatched')])\n"
     "def test_a(x, code):\n    assert_reasons(check, code, sentence='x')", {"internal_error", "not_dispatched"}),
    ("CASES = [('internal_error', 1)]\n@pytest.mark.parametrize(('code', 'x'), CASES)\n"
     "def test_a(code, x):\n    assert_reasons(check, code, sentence='x')", {"internal_error"}),
    # Not counted: the code appears, but not as assert_reasons' code argument.
    ("def test_a():\n    assert check.reasons[0].code == 'internal_error'", set()),
    ("def test_a():\n    check = make(reasons=[rc.reason('internal_error')])\n    assert_reasons(check, other, sentence='x')",
     set()),
    ("def test_a():\n    assert_reasons(check, 'not_dispatched', sentence='internal_error')", {"not_dispatched"}),
    ("@pytest.mark.parametrize(('code', 'other'), [('internal_error', 'not_dispatched')])\n"
     "def test_a(code, other):\n    assert_reasons(check, code, sentence=other)", {"internal_error"}),
])
def test_coverage_gate_counts_only_the_code_argument_of_assert_reasons(source, expected):
    assert asserted_codes(ast.parse(source)) == expected


def test_every_verdict_reason_is_asserted_by_a_test():
    asserted = set()
    for path in TESTS.rglob("test_*.py"):
        asserted |= asserted_codes(ast.parse(path.read_text(encoding="utf-8")))
    assert sorted(set(rc.VERDICT_REASONS) - asserted) == []


# --- Contract snapshot ---------------------------------------------------------------------------

def test_verdict_reasons_are_a_closed_snapshot():
    def values(spec):
        return {name: sorted(value) if isinstance(value, frozenset) else value for name, value in spec.values.items()}
    snapshot = {code: [sorted(spec.statuses), dict(spec.required), dict(spec.optional), values(spec)]
                for code, spec in sorted(rc.VERDICT_REASONS.items())}
    assert list(snapshot) == sorted([
        # PR 2: overlays, recovery, baseline, synthesised checks.
        "baseline_check_not_covered", "baseline_load_acceptance_unverified", "baseline_nothing_comparable",
        "baseline_partially_comparable", "baseline_regression", "blocked_before_start", "budget_limited",
        "client_setup_failed", "endpoint_unavailable", "endpoint_unresponsive", "error_threshold_reached",
        "giraffe_stopped_before_finish", "internal_error", "memory_limit_reached", "not_dispatched",
        "run_blocked_before_check", "run_stopped", "run_stopped_by_user", "time_limited", "unmapped_cause",
        # PR 3: the runner ladder.
        "not_selected", "unfinished", "no_applicable_requests_completed", "reasoning_budget_exhausted",
        "rate_limited", "error_rate_exceeded", "restart_command_missing", "restart_hook_failed",
        "restart_not_ready", "auth_or_transport_failed", "no_valid_access_response", "no_evaluated_requests",
        "timing_limit_exceeded", "client_delayed", "missing_acceptance_limit", "too_few_samples", "missing_timing",
        "unseparated_reasoning_tokens", "too_few_streamed_samples", "requests_failed", "missing_judgments",
        "cancelled", "correctness_below_limit", "missing_concurrent_answers", "context_preparation_unavailable",
        "context_rejected_below_limit", "near_limit_recall_missed", "context_rejection_unverified",
        "scoring_disabled", "context_output_reservation", "reduced_position_coverage", "near_limit_unverified",
        "pack_coverage_incomplete", "output_cap_exceeded", "stop_ignored", "followup_failed",
        "client_disconnect_not_exercised", "stop_unverified", "usage_missing", "followup_delayed",
        "no_baseline_compare", "no_stream", "cap_not_run", "followup_not_run", "backend_unverified", "server_stop_failed",
        "sustained_not_fully_observed", "recovery_ratio_evidence_missing", "gpu_device_disappeared",
        "gpu_device_errors", "gpu_xid_history_unknown", "gpu_clock_history_unknown", "gpu_telemetry_truncated",
        "gpu_telemetry_malformed", "gpu_no_successful_scrape", "gpu_clock_rows_only", "gpu_measurements_absent",
        "gpu_coverage_short",
        "gpu_samples_stale", "gpu_coverage_unverified", "gpu_observation_window_incomplete",
        "placement_mismatch", "placement_unverified",
        # Bounded workloads.
        "cache_reporting_not_discriminative", "cache_evidence_missing", "prefix_below_cache_block",
        "prefix_reuse_not_observed", "insufficient_cache_reuse", "context_length_rejected", "workload_limits_violated",
        "sessions_stopped_early", "session_concurrency_below_two", "strict_consistency_violated",
        "answer_variation_not_enforced", "repetition_coverage_insufficient", "cross_level_comparison_unavailable",
        "logprob_consistency_failed", "logprob_comparison_incomplete", "tool_fixture_failed",
        "tool_evaluation_unverified", "tool_coverage_incomplete", "user_criteria_failed", "delivery_fairness_failed",
        "noisy_neighbor_interference_failed", "multi_user_evidence_incomplete", "knee_not_established",
        # Load.
        "load_not_delivered", "context_exceeded", "calibration_failed", "incomplete_delivery", "input_not_calibrated",
        "missing_case_coverage", "cached_input", "insufficient_coverage", "input_not_verified",
        "interference_comparison", "interference_slowdown_exceeded",
        # PR 7: gateway_access.
        "access_policy_mismatch", "gateway_not_configured", "access_matrix_incomplete",
        "identity_credentials_unavailable", "identity_changed", "auth_header_unverified", "credentials_not_distinct",
        "gateway_profile_unsupported", "fallback_reported", "model_group_mismatch",
        "incomplete_or_unsupported_response",
        # PR 7: gateway_policy.
        "gateway_not_exercised", "gateway_capability_unsupported", "priority_default_pool_declared",
        "gateway_cache_hit_reported", "policy_run_not_isolated", "policy_window_not_established",
        "operator_confirmation_missing", "policy_timing_unavailable", "rejection_not_attributed_to_policy",
        "no_policy_rejection_observed", "saturation_cache_nonzero", "declared_limits_contradicted",
        "priority_evidence_incomplete", "saturation_not_established", "saturation_evidence_contradictory",
        "model_tpm_confounds_rpm", "policy_limit_exceeded", "rejected_before_allowance", "prior_admissions_uncertain",
        "traffic_interrupted_or_failed", "peer_continuation_not_observed", "peer_rejected",
        # PR 7: gateway_attribution.
        "attribution_evidence_incomplete", "attribution_mismatch", "spend_log_row_limit", "reader_url_invalid",
        "spend_logs_unsupported", "spend_logs_unavailable", "spend_log_collection_incomplete",
    ])
    assert snapshot["unmapped_cause"][0] == ["blocked", "fail", "inconclusive", "skipped"]
    assert snapshot["client_setup_failed"] == [["blocked"], {"setup_cause": "str"}, {}, {"setup_cause": [
        "credential_env_missing", "http_client_error", "local_os_error", "tokenizer_unavailable"]}]
    assert snapshot["blocked_before_start"][3] == {"blocker": ["open_file_limit", "preflight_failed",
                                                              "tokenizer_unavailable"]}
    assert snapshot["run_stopped"] == [["blocked", "inconclusive"], {"stop_kind": "str"}, {}, {"stop_kind": [
        "cancelled", "duration", "endpoints_unresponsive", "error_threshold", "memory", "none", "rate_limit",
        "request_budget", "shutdown", "user"]}]
    assert rc.STOP_KIND_VALUES == {*states.STOP_KINDS, "none"}
    assert snapshot["backend_unverified"][0] == ["inconclusive"]
    assert snapshot["backend_unverified"][3]["backend_cause"] == [
        "capacity_release_only", "load_record_not_in_log", "probes_incomplete", "probes_unverified",
        "runtime_not_single_slot", "runtime_unconfirmed", "runtime_unrecognized", "runtime_unsupported",
        "single_slot_not_declared", "target_address_not_in_log", "target_not_same_host", "termination_unconfirmed",
        "trace_not_configured", "trace_too_large", "trace_unreadable", "verification_interrupted"]
    assert snapshot["client_disconnect_not_exercised"] == [["inconclusive"], {"unexercised": "list[str]"}, {}, {
        "unexercised": ["client_disconnect", "followup"]}]
    assert snapshot["context_preparation_unavailable"][3] == {
        "calibration_code": "response_evaluation.CONTEXT_PREPARATION_FAILURE_CODES"}
    calibration_codes = rc.VERDICT_REASONS["context_preparation_unavailable"].values["calibration_code"]
    assert rc._allowed(calibration_codes) == {"context_window_exceeded", "input_sizing_unavailable"}
    assert snapshot["baseline_regression"] == [["fail"], {
        "metric_regressions": "int", "load_regressions": "int", "uncompared_reason_codes": "list[str]"},
        {"baseline_run_id": "str"}, {"uncompared_reason_codes": "BASELINE_REASON_CODES"}]
    assert snapshot["baseline_nothing_comparable"][3] == {
        "reason_codes": "BASELINE_REASON_CODES", "load_reason_code": ["no_accepted_baseline"],
        "missing_checks": "models.CHECK_NAMES"}
    assert snapshot["baseline_partially_comparable"][3] == {
        "reason_codes": "BASELINE_REASON_CODES", "missing_checks": "models.CHECK_NAMES"}
    assert snapshot["baseline_check_not_covered"][3] == {"missing_checks": "models.CHECK_NAMES"}
    assert snapshot["client_delayed"] == [["inconclusive"], {}, {
        "violations": "int", "phase": "str", "slowdown": "float", "max_slowdown": "float"}, {
        "phase": ["continuity", "drain_window", "post_removal", "recovery"]}]
    assert snapshot["usage_missing"] == [["inconclusive"], {"count": "int"}, {}, {}]
    for code in ("gpu_clock_history_unknown", "gpu_telemetry_malformed", "gpu_no_successful_scrape",
                 "gpu_measurements_absent"):
        assert snapshot[code] == [["inconclusive"], {}, {}, {}]
    assert snapshot["gpu_clock_rows_only"] == [["inconclusive"], {"device_count": "int"}, {}, {}]
    for code in ("cap_not_run", "followup_not_run"):
        assert snapshot[code] == [["inconclusive"], {}, {}, {}]
    assert snapshot["reasoning_budget_exhausted"][3]["fixture"] == ["followup", "generation", "reference", "stop"]
    for code in ("near_limit_recall_missed", "near_limit_unverified"):
        assert snapshot[code][3] == {"positions": ["beginning", "end", "middle"]}
    assert "failed_cases" not in snapshot["correctness_below_limit"][2]
    assert snapshot["tool_fixture_failed"][1:3] == [{"failed_components": "list[str]", "count": "int"},
                                                    {"conversation_reasons": "list[str]"}]
    assert snapshot["tool_coverage_incomplete"] == [["inconclusive"], {"count": "int"}, {}, {}]
    for code, param in (("noisy_neighbor_interference_failed", "user_ids"), ("user_criteria_failed", "user_id"),
                        ("followup_failed", "user_id")):
        assert snapshot[code][3] == {param: "multi_user.SIMULATED_USER_IDS"}, code
    conversation_reasons = rc._allowed(rc.VERDICT_REASONS["tool_fixture_failed"].values["conversation_reasons"])
    assert "run_refused" in conversation_reasons and "budget_exhausted" not in conversation_reasons
    from giraffe import caps, multi_user
    from tests.test_multi_user import settings
    largest = multi_user.population_plan(settings(levels=[caps.MAX_SIMULATED_USERS]).multi_user)
    assert {user["user_id"] for user in largest} == multi_user.SIMULATED_USER_IDS
    assert len(largest) == caps.MAX_SIMULATED_USERS
    # Answer-overlay windows (rc.ANSWER_WINDOWS): phase optional on requests_failed, row-local window sets.
    assert snapshot["requests_failed"] == [["fail"], {}, {"phase": "str", "failed": "int", "measured": "int",
                                                          "strict": "bool"}, {"phase": [
        "after_cancellation", "baseline", "context", "continuity", "drain_window", "output_limit", "pack_serial",
        "post_removal", "recovery", "sustained"]}]
    assert snapshot["correctness_below_limit"][3]["phase"] == [
        "after_cancellation", "baseline", "output_limit", "pack_repeat", "pack_serial", "recovery", "sustained"]
    for code in ("timing_limit_exceeded", "reasoning_budget_exhausted", "cancelled"):
        assert snapshot[code][3]["phase"] == ["baseline", "continuity", "drain_window", "post_removal", "recovery",
                                              "sustained"], code
    # A restart refused or cut by the run carries the run's own cause on a blocked check (_Run.halt_reason).
    for code in ("run_stopped_by_user", "time_limited", "memory_limit_reached", "error_threshold_reached",
                 "endpoint_unresponsive", "run_stopped"):
        assert snapshot[code][0] == ["blocked", "inconclusive"], code
    assert rc.ANSWER_WINDOWS == {
        "cancellation_baseline": "baseline", "cancellation_probe": "after_cancellation", "limits": "output_limit",
        "stop_control": "output_limit", "backend_cancel_control": "after_cancellation",
        "backend_cancel_followup": "after_cancellation", "recovery_baseline": "baseline", "sustained": "sustained",
        "recovery": "recovery"}
    assert rc.MAX_REASON_STR_CHARS == 256
    assert rc.VERDICT_REASON_MAPS == {
        "CANCELLATION_FACT_REASONS": {"server_failed": "server_stop_failed",
                                      "output_cap": "output_cap_exceeded", "stop_ignored": "stop_ignored",
                                      "limit_requests_failed": ("requests_failed", {"phase": "output_limit"}),
                                      "followup_failed": "followup_failed"},
        "RECOVERY_FACT_REASONS": {"baseline_errors": ("requests_failed", {"phase": "baseline"}),
                                  "sustained_errors": ("error_rate_exceeded", {"phase": "sustained"}),
                                  "probe_errors": ("requests_failed", {"phase": "recovery"}),
                                  "probe_timing": ("timing_limit_exceeded", {"phase": "recovery"})},
        "ANSWER_PROBLEM_REASONS": {"request_errors": "requests_failed",
                                   "timing_exceeded": "timing_limit_exceeded"},
        "LOAD_POINT_REASONS": {
            "budget_limited": "budget_limited", "time_limited": "time_limited", "run_stopped": "run_stopped",
            "client_delay": "client_delayed", "incomplete_delivery": "incomplete_delivery", "cancelled": "cancelled",
            "input_not_calibrated": "input_not_calibrated", "insufficient_responses": "too_few_samples",
            "missing_judgments": "missing_judgments", "load_not_delivered": "load_not_delivered",
            "not_dispatched": "not_dispatched", "internal_error": "internal_error",
            "missing_case_coverage": "missing_case_coverage", "missing_timing": "missing_timing",
            "cached_input": "cached_input", "insufficient_coverage": "insufficient_coverage",
            "input_not_verified": "input_not_verified", "measure_only": "missing_acceptance_limit",
            "comparison": "interference_comparison",
            "incomparable_short_work": ("interference_comparison", {"causes": ["work_mismatch"]}),
            "interference_slowdown": "interference_slowdown_exceeded", "context_exceeded": "context_exceeded",
            "calibration_failed": "calibration_failed", "error_rate": "error_rate_exceeded",
            "output_cap": "output_cap_exceeded", "correctness": "correctness_below_limit",
            "timing": "timing_limit_exceeded",
        },
        "GATEWAY_ACCESS_CASE_REASONS": {
            "not_run": "unfinished", "request_cancelled": "cancelled", "identity_changed": "identity_changed",
            "identity_unavailable": "identity_credentials_unavailable", "fallback_reported": "fallback_reported",
            "model_group_mismatch": "model_group_mismatch",
            "incomplete_or_unsupported_response": "incomplete_or_unsupported_response",
            "auth_header_unverified": "auth_header_unverified", "identity_conflict": "credentials_not_distinct",
            "unsupported_profile": "gateway_profile_unsupported", "run_deadline": "time_limited",
            "request_budget_exhausted": "budget_limited",
            "request_not_dispatched": "not_dispatched"},
        "ATTRIBUTION_READER_STATES": {"unsupported": "spend_logs_unsupported", "unavailable": "spend_logs_unavailable"},
    }
    assert rc.LABELLED_CHECKS == frozenset({"baseline", "access", "serving", "first_output", "generation", "context",
                                            "correctness", "json", "cancellation", "recovery", "gpu",
                                            "prefix", "sessions", "consistency", "tools", "multi_user", "load", "knee",
                                            "gateway_access", "gateway_policy", "gateway_attribution",
                                            "placement"})
    assert snapshot["placement_mismatch"] == [["fail"], {"expected": "str", "observed": "str"}, {}, {
        "expected": ["cpu", "gpu", "partial"], "observed": ["cpu", "gpu", "mixed"]}]
    assert snapshot["placement_unverified"] == [["inconclusive"], {"expected": "str", "cause": "str"}, {}, {
        "expected": ["cpu", "gpu", "partial"],
        "cause": ["identity_mismatch", "not_observed", "replicas_unresolved", "split_not_conclusive"]}]
    assert snapshot["context_exceeded"] == [["blocked"], {"context": "int"}, {}, {}]
    assert snapshot["calibration_failed"] == [["fail"], {}, {}, {}]
    assert snapshot["interference_slowdown_exceeded"][0] == ["fail"]
    for code in ("load_not_delivered", "incomplete_delivery", "input_not_calibrated", "missing_case_coverage",
                 "cached_input", "insufficient_coverage", "input_not_verified", "interference_comparison"):
        assert snapshot[code][0] == ["inconclusive"], code
    assert snapshot["missing_case_coverage"] == [["inconclusive"], {"count": "int"}, {}, {}]
    # Configured gateway case names and policy users are counted (the rows stay in the gateway metrics).
    assert snapshot["access_policy_mismatch"][1] == {"count": "int", "evidence": "list[str]"}
    assert snapshot["peer_rejected"] == [["inconclusive"], {"count": "int"}, {}, {}]
    assert all(spec.statuses <= rc.NON_PASS and set(spec.required).isdisjoint(spec.optional)
               and set(spec.values) <= set(spec.required) | set(spec.optional)
               and set(spec.required.values()) | set(spec.optional.values()) <= rc.PARAM_TYPES
               for spec in rc.VERDICT_REASONS.values())
    for spec in rc.VERDICT_REASONS.values():
        for value in spec.values.values():
            if isinstance(value, str):
                module, _, name = value.rpartition(".")
                source = importlib.import_module(f"giraffe.{module or 'states'}")
                assert isinstance(getattr(source, name), (dict, frozenset, set, tuple)) and rc._allowed(value)
            else:
                assert isinstance(value, frozenset)


# --- PR 2 sites: overlays after the ladder (runner._checks) -------------------------------------

def _stopped_serving(stop_reason, **settings):
    """``_checks`` for a serving check the stop left unfinished with no requests."""
    from giraffe import runner
    from tests.test_runner import config
    run = runner._Run(config(checks=["serving"], **settings), None, None)
    run.unfinished["service"].add("serving")
    run.reason = stop_reason
    return run, next(check for check in runner._checks(run, run.config.targets[0]) if check.id == "serving")


def test_user_stop_overlay_leads_with_its_code():
    from giraffe.planning import request_plan
    run, check = _stopped_serving(states.STOP_CANCELLED_BY_USER)
    planned = request_plan(run.config)["planned_total"]
    assert check.status == "inconclusive" and check.metrics["reason_code"] == "unfinished"
    assert_reasons(check, "run_stopped_by_user", sentence="Stopped by you after 0 of",
                   sent=0, planned=planned)


def _user_stopped_run(monkeypatch, *, prepare_fails=False, preflight_counts=None, stop_after=1, send_order=None,
                      **settings):
    """A real ``run_suite`` the user stops when its ``stop_after``-th request completes: (report, last published counts).

    With ``prepare_fails`` every inference request fails local preparation, so it is retained but never sent.
    ``send_order`` (target names) runs the first requests one at a time in that order; later requests are
    released only once it is used up. Overlapping targets otherwise race: each sets up its HTTP client on a
    real thread (``LLMClient.__aenter__``), so a target whose setup finishes first can send all its requests
    before the other sends one.
    """
    import asyncio

    import httpx

    from giraffe import runner
    from tests.test_runner import config
    from tests.virtual_clock import run_virtual
    original = httpx.AsyncClient

    class Client(original):
        def build_request(self, method, *args, **kwargs):
            if prepare_fails and method == "POST":
                raise ValueError("unpreparable request body")
            return super().build_request(method, *args, **kwargs)

    def respond(request):
        if request.method == "GET":
            return httpx.Response(404)
        return httpx.Response(200, json={"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: Client(**kwargs, transport=httpx.MockTransport(respond)))
    if send_order is not None:
        order, busy, turn, unscripted = list(send_order), [False], asyncio.Condition(), runner._Run.request

        async def scripted(self, target, *args, **kwargs):
            async with turn:
                await turn.wait_for(lambda: not order or (order[0] == target.name and not busy[0]))
                scripted_turn = bool(order)
                busy[0] = scripted_turn
            try:
                return await unscripted(self, target, *args, **kwargs)
            finally:
                if scripted_turn:
                    async with turn:
                        order.pop(0)
                        busy[0] = False
                        turn.notify_all()

        monkeypatch.setattr(runner._Run, "request", scripted)
    stop, counts, completed = asyncio.Event(), [], []

    def progress(event):
        if "request_counts" in event:
            counts.append(event["request_counts"])
        if event["event"] == "request_completed":
            completed.append(event)
            if len(completed) == stop_after:
                stop.set()

    report = run_virtual(monkeypatch, runner.run_suite(config(stream=False, **settings), progress=progress,
                                                       stop_event=stop, preflight_counts=preflight_counts))
    return report, counts[-1]


def test_user_stop_after_an_unprepared_request_reports_no_request_sent(monkeypatch):
    """Regression: a request that failed local preparation is retained but was never sent."""
    report, counts = _user_stopped_run(monkeypatch, prepare_fails=True, checks=["serving"])
    assert [(record.sent, record.error_code) for record in report.requests] == [(False, rc.NOT_PREPARED)]
    check = next(check for check in report.checks if check.id == "serving")
    # The sentence keeps counting retained records (existing behaviour); the reason counts sends.
    assert check.summary == "Stopped by you after 1 of 3 planned requests."
    assert_reasons(check, "run_stopped_by_user", sentence="Stopped by you after 1 of 3 planned requests.",
                   sent=0, planned=3)
    assert check.reasons[0].params["sent"] == counts["sent"] == 0
    assert check.reasons[0].params["planned"] >= check.reasons[0].params["sent"]


def test_user_stop_after_sent_requests_states_the_same_count_in_sentence_and_reason(monkeypatch):
    report, counts = _user_stopped_run(monkeypatch, checks=["serving"])
    assert [record.sent for record in report.requests] == [True]
    check = next(check for check in report.checks if check.id == "serving")
    assert check.summary == "Stopped by you after 1 of 3 planned requests."
    assert_reasons(check, "run_stopped_by_user", sentence="Stopped by you after 1 of 3 planned requests.",
                   sent=1, planned=3)
    assert check.reasons[0].params["sent"] == counts["sent"] == len(report.requests)


@pytest.mark.parametrize("prepare_fails,sent", [(False, 1), (True, 0)])
def test_user_stop_without_a_fixed_count_reports_sent_from_the_counter(monkeypatch, prepare_fails, sent):
    report, counts = _user_stopped_run(monkeypatch, prepare_fails=prepare_fails, checks=["recovery"],
                                       max_requests=None)
    assert [record.sent for record in report.requests] == [not prepare_fails]
    check = next(check for check in report.checks if check.id == "recovery")
    assert check.summary == "Stopped by you after 1 requests. This duration-based workload has no fixed request count."
    assert_reasons(check, "run_stopped_by_user",
                   sentence="Stopped by you after 1 requests. This duration-based workload has no fixed request count.",
                   sent=sent)
    assert check.reasons[0].params == {"sent": counts["sent"] - counts["budget_exempt"]}


def test_user_stop_reason_counts_charged_sends_not_records_or_exempt_probes(monkeypatch):
    """Preflight probes are sent but not retained; the unprepared request is retained but not sent."""
    report, counts = _user_stopped_run(monkeypatch, prepare_fails=True, preflight_counts={"service": 2},
                                       checks=["serving"])
    assert (counts["sent"], counts["budget_exempt"], len(report.requests)) == (2, 2, 1)
    check = next(check for check in report.checks if check.id == "serving")
    assert_reasons(check, "run_stopped_by_user", sentence="Stopped by you after 1 of 3 planned requests.",
                   sent=0, planned=3)
    assert check.reasons[0].params["sent"] == counts["sent"] - counts["budget_exempt"]


def test_user_stop_reason_counts_run_wide_sends_on_every_target(monkeypatch):
    """Two overlapping targets stopped mid-run: each target's reason states the run's sends, not its own."""
    from giraffe.models import Target
    from giraffe.planning import count_plan
    from tests.test_runner import config
    settings = dict(checks=["serving"], overlap_models=True,
                    targets=[Target(name=name, model="local", url=f"http://localhost:{port}")
                             for name, port in [("a", 1234), ("b", 1235)]])
    # The send order is fixed so both targets have sent and neither target's own count equals the run's.
    report, counts = _user_stopped_run(monkeypatch, stop_after=3, send_order=["a", "b", "b"], **settings)
    planned = count_plan(config(stream=False, **settings))["planned_total"]
    per_target = {name: row["sent"] for name, row in counts["targets"].items()}
    # No budget-exempt sends, so charged sends and all dispatches agree.
    assert (counts["sent"], counts["budget_exempt"], per_target, planned) == (3, 0, {"a": 1, "b": 2}, 6)
    stopped = [check for check in report.checks
               if check.reasons and check.reasons[0].code == "run_stopped_by_user" and check.reasons[0].params]
    assert {check.target for check in stopped} == {"a", "b"}
    for check in stopped:
        assert check.summary == f"Stopped by you after {len(report.requests)} of {planned} planned requests."
        assert_reasons(check, "run_stopped_by_user", sentence="Stopped by you after ",
                       sent=counts["sent"], planned=planned)
        assert check.reasons[0].params["sent"] != counts["targets"][check.target]["sent"]


def test_user_stop_reason_plans_at_least_the_requests_sent(monkeypatch):
    """More charged sends than the plan total: the reason's planned count rises to the sent count."""
    import httpx

    from giraffe import runner
    from giraffe.client import LLMClient
    from giraffe.models import RequestSpec
    from giraffe.planning import count_plan
    from tests.test_runner import config
    from tests.virtual_clock import run_virtual
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                                                  "usage": {"prompt_tokens": 2, "completion_tokens": 1,
                                                            "total_tokens": 3}}))))
    plan_total = count_plan(config(checks=["serving"], stream=False))["planned_total"]

    async def send():
        run = runner._Run(config(checks=["serving"], stream=False), None, None)
        target = run.config.targets[0]
        async with LLMClient(target, run.config) as client:
            for scenario in ["initial"] + ["warm"] * plan_total:
                spec = RequestSpec(fixture_id="answer", scenario=scenario, check_ids=["serving"], stream=False,
                                   messages=[{"role": "user", "content": "Return 42"}])
                await run.request(target, client, spec)
        return run

    run = run_virtual(monkeypatch, send())
    target = run.config.targets[0]
    run.unfinished["service"].add("serving")
    run.reason = states.STOP_CANCELLED_BY_USER
    counts = run.request_counts()
    assert (plan_total, counts["sent"], counts["budget_exempt"], len(run.records)) == (3, 4, 0, 4)
    check = next(check for check in runner._checks(run, target) if check.id == "serving")
    assert check.summary == "Stopped by you after 4 of 4 planned requests."
    assert_reasons(check, "run_stopped_by_user", sentence="Stopped by you after 4 of 4 planned requests.",
                   sent=counts["sent"], planned=counts["sent"])
    assert check.reasons[0].params["planned"] == check.reasons[0].params["sent"] == counts["sent"] > plan_total


def test_user_stop_reason_leaves_out_a_retained_budget_exempt_request(monkeypatch):
    """A restart-readiness request is sent and retained but budget-exempt, so the reason does not count it."""
    import httpx

    from giraffe import runner
    from giraffe.client import LLMClient
    from giraffe.models import RequestSpec
    from tests.test_runner import config
    from tests.virtual_clock import run_virtual
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                                                  "usage": {"prompt_tokens": 2, "completion_tokens": 1,
                                                            "total_tokens": 3}}))))

    async def send():
        run = runner._Run(config(checks=["serving"], stream=False), None, None)
        target = run.config.targets[0]
        async with LLMClient(target, run.config) as client:
            for scenario, exemption in [("readiness", states.REQUEST_BUDGET_EXEMPTION_RESTART_READINESS),
                                        ("initial", None)]:
                spec = RequestSpec(fixture_id="answer", scenario=scenario, check_ids=["serving"], stream=False,
                                   messages=[{"role": "user", "content": "Return 42"}])
                await run.request(target, client, spec, budget_exemption=exemption)
        return run

    run = run_virtual(monkeypatch, send())
    target = run.config.targets[0]
    run.unfinished["service"].add("serving")
    run.reason = states.STOP_CANCELLED_BY_USER
    counts = run.request_counts()
    assert (counts["sent"], counts["budget_exempt"], len(run.records)) == (2, 1, 2)
    check = next(check for check in runner._checks(run, target) if check.id == "serving")
    assert check.summary == "Stopped by you after 2 of 3 planned requests."
    assert_reasons(check, "run_stopped_by_user", sentence="Stopped by you after 2 of 3 planned requests.",
                   sent=1, planned=3)


def test_budget_overlay_leads_with_its_code():
    _, check = _stopped_serving(states.STOP_REQUEST_BUDGET)
    assert_reasons(check, "budget_limited", sentence="Request budget reached before this check finished.",
                   minimum=check.remediation["minimum"])


def test_deadline_overlay_leads_with_its_code():
    _, check = _stopped_serving(states.STOP_MAX_DURATION)
    assert_reasons(check, "time_limited", sentence="Run deadline reached before this check finished.")


def test_error_threshold_overlay_leads_with_its_code():
    _, check = _stopped_serving(states.STOP_ERROR_THRESHOLD, stop_after_errors=7)
    assert_reasons(check, "error_threshold_reached",
                   sentence="Run stopped after the configured number of request errors", max_errors=7)


def test_disconnected_overlay_names_the_transport_classes_and_keeps_the_status():
    from giraffe import runner
    from tests.test_runner import config
    run = runner._Run(config(checks=["serving"]), None, None)
    run.records = [RequestRecord(id=str(index), target="service", fixture_id="f", scenario="warm",
                                 check_ids=["serving"], started_at="now", status="failed", valid=False,
                                 error=f"request failed ({name})", error_code="request_failed", exception_class=name)
                   for index, name in enumerate(["ConnectError", "httpx.ConnectTimeout", "ConnectError"])]
    check = next(check for check in runner._checks(run, run.config.targets[0]) if check.id == "serving")
    assert check.status in {"fail", "inconclusive", "blocked"}
    assert check.remediation == {"action": "review_check", "check": "access", "code": "endpoint_unavailable"}
    assert_reasons(check, "endpoint_unavailable",
                   sentence="Could not connect to http://localhost:1234 (ConnectError, ConnectTimeout); no checks could run.",
                   error_classes=["ConnectError", "ConnectTimeout"])


def test_preparation_failure_overlay_turns_a_pass_inconclusive_with_its_code(monkeypatch):
    from giraffe import load_test, runner
    from giraffe.models import RunConfig, Target
    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["load"]), None, None)
    run.records = [RequestRecord(id="r", target="service", fixture_id="f", scenario="warm", check_ids=["load"],
                                 started_at="now", status="failed", valid=False, not_dispatched=True)]
    monkeypatch.setattr(load_test, "result", lambda *args: CheckResult(
        id="load", target=target.name, title="Load", status="pass", summary="Load accepted."))
    check = next(check for check in runner._checks(run, target) if check.id == "load")
    assert check.metrics["reason_code"] == "not_dispatched"
    assert_reasons(check, "not_dispatched", sentence="1 request(s) could not be prepared locally and were not sent")


def test_ladder_reasons_stay_after_an_overlay_code(monkeypatch):
    """An earlier reason stays second; the overlay assigns a new list (results are shallow-copied)."""
    from giraffe import load_test, runner
    from giraffe.models import RunConfig, Target
    target = Target(name="service", url="http://service", model="test")
    run = runner._Run(RunConfig(targets=[target], checks=["load"]), None, None)
    run.records = [RequestRecord(id=str(index), target="service", fixture_id="f", scenario="warm",
                                 check_ids=["load"], started_at="now", status="failed", valid=False,
                                 error="request failed (ConnectError)", error_code="request_failed",
                                 exception_class="ConnectError") for index in range(2)]
    earlier = [rc.reason("internal_error")]
    monkeypatch.setattr(load_test, "result", lambda *args: CheckResult(
        id="load", target=target.name, title="Load", status="blocked", summary="1: x", reasons=earlier))
    check = next(check for check in runner._checks(run, target) if check.id == "load")
    assert [item.code for item in check.reasons] == ["endpoint_unavailable", "internal_error"]
    assert check.reasons is not earlier and [item.code for item in earlier] == ["internal_error"]


# --- PR 2 sites: journal recovery, baseline check, synthesised checks ----------------------------

def test_journal_recovery_replaces_reasons_with_its_own(tmp_path):
    from giraffe.evidence import EvidenceWriter, recover_evidence
    writer = EvidenceWriter(tmp_path, {"config": {"retention": "all"}}, run_id="original")
    for index in range(3):
        writer.record_finished(RequestRecord(id=f"request-{index}", target="local", fixture_id="f",
                                             scenario="warm", check_ids=["correctness"], started_at="now",
                                             status="completed", valid=True))
    journalled = CheckResult(id="serving", target="local", title="Serving", status="fail", summary="Errors.",
                             reasons=[rc.reason("endpoint_unavailable", error_classes=["ConnectError"])])
    writer.progress({"event": "check_finished", "check": journalled.model_dump(mode="json")})
    writer.close()
    report = recover_evidence(tmp_path, {})
    assert {check.id for check in report.checks} == {"serving", "correctness"}
    for check in report.checks:
        assert_reasons(check, "giraffe_stopped_before_finish",
                       sentence="Giraffe stopped before this run finished; 3 requests recorded.", requests_recorded=3)
        assert len(check.reasons) == 1


@pytest.fixture
def baseline_reports():
    from tests.test_reporting import make_report
    return make_report(count=5), make_report("baseline", count=5)


def test_baseline_regression_reason(baseline_reports):
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import baseline_check, make_report
    current, previous = make_report(count=5, latency=500), baseline_reports[1]
    check = baseline_check(compare_baseline(current, previous))
    assert_reasons(check, "baseline_regression", sentence="material metric regression(s) against baseline.",
                   load_regressions=0, baseline_run_id="baseline", uncompared_reason_codes=[])
    assert check.reasons[0].params["metric_regressions"] == check.metrics["regressions"] > 0


@pytest.mark.parametrize("length", [256, 257, 10_000])
def test_baseline_regression_keeps_the_full_imported_id_outside_bounded_params(length):
    from giraffe.models import RunReport
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import baseline_check, make_report
    run_id = "b" * length
    previous = RunReport.model_validate_json(make_report(run_id, count=5).model_dump_json())
    result = compare_baseline(make_report(count=5, latency=500), previous)
    check = baseline_check(result)
    assert check.status == "fail"
    assert check.metrics["baseline_run_id"] == result.baseline["run_id"] == run_id
    regressions = check.metrics["regressions"]
    assert regressions > 0
    assert check.summary == f"{regressions} material metric regression(s) against {run_id}."
    assert_reasons(check, "baseline_regression", sentence="material metric regression(s) against",
                   metric_regressions=regressions, load_regressions=0, uncompared_reason_codes=[])
    if length <= rc.MAX_REASON_STR_CHARS:
        assert check.reasons[0].params["baseline_run_id"] == run_id
    else:
        assert "baseline_run_id" not in check.reasons[0].params


def test_baseline_nothing_comparable_reason_lists_the_baseline_codes(baseline_reports):
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import baseline_check
    current, previous = baseline_reports
    current.manifest["timing_measurement_version"] = 3
    previous.manifest["timing_measurement_version"] = 2
    check = baseline_check(compare_baseline(current, previous))
    assert_reasons(check, "baseline_nothing_comparable", sentence="Nothing comparable between the runs. Client timing",
                   reason_codes=["timing_method_differs"], missing_checks=["correctness"])


def test_baseline_nothing_comparable_without_reasons(baseline_reports):
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import baseline_check
    current, previous = baseline_reports
    for report in (current, previous):
        report.checks[0].required = False
        for record in report.requests:
            record.check_ids = ["correctness"]
    check = baseline_check(compare_baseline(current, previous))
    assert check.summary == "Nothing comparable between the runs."
    assert_reasons(check, "baseline_nothing_comparable", sentence="Nothing comparable between the runs.",
                   reason_codes=[], missing_checks=[])


def test_baseline_partially_comparable_reason(baseline_reports):
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import baseline_check
    current, previous = baseline_reports
    for report in (current, previous):
        report.manifest["config"]["checks"].append("scale_down")
        report.checks.append(CheckResult(id="scale_down", target="local", title="Scale-down",
                                         status="inconclusive", summary="Not observed."))
    check = baseline_check(compare_baseline(current, previous))
    assert_reasons(check, "baseline_partially_comparable", sentence="Baseline comparison is inconclusive: Automatic",
                   reason_codes=["scale_down_unsupported"], missing_checks=[])


def test_baseline_check_not_covered_reason(baseline_reports):
    from giraffe.reporting import compare_baseline
    from tests.test_reporting import baseline_check
    current, previous = baseline_reports
    for report in (current, previous):
        for record in report.requests:
            record.score = None
    check = baseline_check(compare_baseline(current, previous))
    assert_reasons(check, "baseline_check_not_covered",
                   sentence="No comparable verdict metric for selected check(s): correctness.",
                   missing_checks=["correctness"])


@pytest.mark.usefixtures("local_tokenizer")
def test_baseline_load_acceptance_unverified_reason():
    from giraffe.reporting import compare_baseline
    from tests.test_load_test_baseline import arrival_report, lose_rate
    from tests.test_reporting import baseline_check
    previous = arrival_report()
    current = previous.model_copy(deep=True)
    point = lose_rate(current)
    point["status"] = point["groups"][0]["status"] = "inconclusive"
    check = baseline_check(compare_baseline(current, previous))
    assert_reasons(check, "baseline_load_acceptance_unverified",
                   sentence="1 not established in current. Preservation of previously accepted load is unverified.",
                   not_established_in_current=1, not_tested_in_current=0, work_changed=0, unmatched_levels=0)


@pytest.mark.usefixtures("local_tokenizer")
def test_baseline_nothing_comparable_names_a_load_without_an_accepted_baseline_level():
    from giraffe.reporting import compare_baseline
    from tests.test_load_test_baseline import arrival_report
    from tests.test_reporting import baseline_check
    previous = arrival_report()
    current = previous.model_copy(deep=True)
    for report in (current, previous):
        for point in report.checks[0].metrics["points"]:
            point["status"] = "fail"
            for group in point.get("groups", []):
                group["status"] = "fail"
    compared = compare_baseline(current, previous)
    assert compared.baseline["targets"][0]["load_test"]["reason_code"] == "no_accepted_baseline"
    assert_reasons(baseline_check(compared), "baseline_nothing_comparable",
                   sentence="Nothing comparable between the runs. No comparable verdict metric for selected check(s): load.",
                   reason_codes=[], missing_checks=["load"], load_reason_code="no_accepted_baseline")


@pytest.mark.parametrize(("blocker", "code", "expected"), [
    ("open_files", "blocked_before_start", "open_file_limit"),
    ("tokenizer", "blocked_before_start", "tokenizer_unavailable"),
    ("preflight", "blocked_before_start", "preflight_failed"),
])
def test_ci_outputs_of_a_blocked_run_name_the_guard(blocker, code, expected, tmp_path, monkeypatch):
    from giraffe import cli
    from giraffe.local_tokenizer import TokenizerUnavailable
    from giraffe.preflight import PreflightError
    reason = f"{blocker} blocking reason"

    async def prepare(*args):
        if blocker == "tokenizer":
            raise TokenizerUnavailable(reason)

    async def preflight(*args, **kwargs):
        raise PreflightError(reason, blocking=True)

    monkeypatch.setattr("giraffe.local_tokenizer.ensure_tokenizers", prepare)
    monkeypatch.setattr("giraffe.preflight.check_target", preflight)
    if blocker == "open_files":
        monkeypatch.setattr("giraffe.open_files.open_file_guard", lambda *a, **kw: {
            "errors": [{"msg": reason}], "warnings": []})
    monkeypatch.setattr("giraffe.cli._run", lambda *a, **kw: pytest.fail("blocked suite executed"))
    written = []
    monkeypatch.setattr(cli, "_ci_outputs", lambda report, *args: written.append(report))
    assert cli.main(["run", "--url", "http://server/v1", "--model", "tiny", "--checks", "access,serving",
                     "--output", str(tmp_path / "run"), "--junit", str(tmp_path / "blocked.xml")]) == states.EXIT_CODE_BLOCKED
    [report] = written
    assert [check.id for check in report.checks] == ["access", "serving"]
    for check in report.checks:
        assert check.status == "blocked"
        assert reason in check.summary
        assert_reasons(check, code, sentence=" blocking reason", blocker=expected)


# The --json object and stderr line each guard printed before the reason was added: unchanged but for "reasons".
_OPEN_FILE_ERRORS = [{"msg": "Synthetic open-file blocker", "type": "open_files"}]
PRE_START_BLOCKS = [
    ("preflight", "preflight_failed",
     {"target": "local", "message": "Synthetic preflight blocker. Use --skip-preflight to run anyway."},
     "giraffe: preflight failed for local: Synthetic preflight blocker. Use --skip-preflight to run anyway.\n"),
    ("tokenizer", "tokenizer_unavailable", {"message": "Synthetic tokenizer blocker"},
     "giraffe: Synthetic tokenizer blocker\n"),
    ("open_files", "open_file_limit", {"message": "Synthetic open-file blocker", "errors": _OPEN_FILE_ERRORS},
     "giraffe: Synthetic open-file blocker\n"),
]


@pytest.mark.parametrize("ci_files", [False, True])
@pytest.mark.parametrize(("guard", "blocker", "details", "stderr"), PRE_START_BLOCKS)
def test_cli_json_of_a_run_blocked_before_start_names_the_guard(guard, blocker, details, stderr, ci_files,
                                                                 tmp_path, monkeypatch, capsys):
    """The reviewer's repro and its two siblings, through ``main`` with ``--json``, with and without CI files."""
    import xml.etree.ElementTree as ET
    from giraffe import cli
    from giraffe.local_tokenizer import TokenizerUnavailable
    from giraffe.preflight import PreflightError

    async def prepare(*args):
        if guard == "tokenizer":
            raise TokenizerUnavailable("Synthetic tokenizer blocker")

    async def preflight(*args, **kwargs):
        raise PreflightError("Synthetic preflight blocker", blocking=True)

    monkeypatch.setattr("giraffe.local_tokenizer.ensure_tokenizers", prepare)
    monkeypatch.setattr("giraffe.preflight.check_target", preflight)
    if guard == "open_files":
        monkeypatch.setattr("giraffe.open_files.open_file_guard", lambda *a, **kw: {
            "errors": [dict(item) for item in _OPEN_FILE_ERRORS], "warnings": []})
    monkeypatch.setattr("giraffe.cli._run", lambda *a, **kw: pytest.fail("blocked suite executed"))
    validated, written, ci_outputs, check_reasons = [], [], cli._ci_outputs, rc.check_reasons
    monkeypatch.setattr(rc, "check_reasons", lambda check, **kw: (validated.append(check), check_reasons(check, **kw)))
    monkeypatch.setattr(cli, "_ci_outputs", lambda report, *args: (written.append(report), ci_outputs(report, *args)))
    junit, summary = tmp_path / "blocked.xml", tmp_path / "blocked.md"
    files = ["--junit", str(junit), "--summary-md", str(summary)] if ci_files else []
    assert cli.main(["run", "--url", "http://localhost:8000/v1", "--model", "test", "--checks", "serving", "--json",
                     "--output", str(tmp_path / "run"), *files]) == states.EXIT_CODE_BLOCKED
    captured = capsys.readouterr()
    reasons = [{"code": "blocked_before_start", "params": {"blocker": blocker}}]
    assert json.loads(captured.out) == {"kind": "run", "outcome": "blocked", "exit_code": 3, "abort_reason": None,
                                        "stop_kind": None, **details, "reasons": reasons}
    assert captured.err == stderr
    # The JSON reason is the one the runtime gate validated on every synthesised check.
    [report] = written
    assert validated == report.checks and len(report.checks) == 1
    for check in report.checks:
        assert [item.model_dump(mode="json") for item in check.reasons] == reasons
        assert check.summary == details["message"]
        assert_reasons(check, "blocked_before_start", sentence="Synthetic ", blocker=blocker)
    assert junit.exists() == summary.exists() == ci_files
    if ci_files:
        [case] = ET.parse(junit).findall(".//testcase")
        assert case.find("error").get("message") == details["message"]
        assert details["message"] in summary.read_text()
    assert not (tmp_path / "run").exists()


def pre_start_block_problems(source: str) -> list[str]:
    """Every pre-start blocked exit in cli.py goes through ``_blocked_before_start``, once per blocker."""
    tree = ast.parse(source)
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    if "_blocked_before_start" not in functions or "_main" not in functions:
        return ["cli.py: _blocked_before_start or _main not found"]
    owner = {id(node) for node in ast.walk(functions["_blocked_before_start"])}

    def blocked_code(node):  # states.EXIT_CODE_BLOCKED by name, or the expression is its integer value as a literal
        return "EXIT_CODE_BLOCKED" in ast.unparse(node) or (
            type(node) is ast.Constant and type(node.value) is int and node.value == states.EXIT_CODE_BLOCKED)
    problems = []
    for node in ast.walk(tree):
        if id(node) in owner:
            continue
        if isinstance(node, ast.Return) and node.value is not None and blocked_code(node.value):
            problems.append(f"cli.py:{node.lineno}: returns EXIT_CODE_BLOCKED outside _blocked_before_start")
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "emit" and (
                node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "blocked"
                or any(blocked_code(arg) for arg in node.args)):
            problems.append(f"cli.py:{node.lineno}: emits a blocked outcome outside _blocked_before_start")
        if _rc_call(node, "reason") and node.args and ast.unparse(node.args[0]) == "'blocked_before_start'":
            problems.append(f"cli.py:{node.lineno}: builds blocked_before_start outside _blocked_before_start")
    returned = {id(node.value) for node in ast.walk(functions["_main"]) if isinstance(node, ast.Return)}
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == "_blocked_before_start"]
    for call in calls:
        if id(call) not in returned:
            problems.append(f"cli.py:{call.lineno}: _blocked_before_start's exit code is not what _main returns")
    blockers = sorted(call.args[4].value for call in calls if len(call.args) > 4 and isinstance(call.args[4], ast.Constant))
    if blockers != sorted(rc.BLOCKERS):
        problems.append(f"cli.py: blockers {blockers} are not one call per BLOCKERS value")
    return problems


def test_every_pre_start_block_goes_through_one_function():
    assert pre_start_block_problems((SRC / "cli.py").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(("old", "new", "problem"), [
    ("            if guard[\"errors\"]:\n",
     "            if guard[\"errors\"]:\n                emit(\"blocked\", 3, message='x')\n",
     "emits a blocked outcome outside"),
    ("                return _blocked_before_start(config, args, directory, emit if json_output else None,\n"
     "                                             \"preflight_failed\"",
     "                _blocked_before_start(config, args, directory, emit if json_output else None,\n"
     "                                             \"preflight_failed\"",
     "exit code is not what _main returns"),
    ("        except TokenizerUnavailable as error:\n",
     "        except TokenizerUnavailable as error:\n            return states.EXIT_CODE_BLOCKED\n",
     "returns EXIT_CODE_BLOCKED outside"),
    ("        except TokenizerUnavailable as error:\n",
     "        except TokenizerUnavailable as error:\n            return 3\n",
     "returns EXIT_CODE_BLOCKED outside"),
    ("            if guard[\"errors\"]:\n",
     "            if guard[\"errors\"]:\n                emit(\"error\", 3, message='x')\n",
     "emits a blocked outcome outside"),
    ("\"tokenizer_unavailable\", str(error))", "\"open_file_limit\", str(error))", "not one call per BLOCKERS value"),
])
def test_pre_start_block_gate_fails_when_a_site_drifts(old, new, problem):
    source = (SRC / "cli.py").read_text(encoding="utf-8")
    assert source.count(old) == 1
    problems = pre_start_block_problems(source.replace(old, new))
    assert len(problems) == 1 and problem in problems[0], problems


def stop_kind_code_problems(source: str) -> list[str]:
    """The stop overlays in ``runner._finalize_target_checks`` and ``_Run.stop_cause_reason`` give each stop kind one code.

    Each ``stop_kind == states.STOP_KIND_*`` branch of ``_finalize_target_checks`` that writes its own ``rc.reason`` code must
    write the code ``stop_cause_reason`` returns for that kind on a run with only that kind latched.
    """
    from giraffe import runner
    from tests.test_runner import config
    tree = ast.parse(source)
    [checks] = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_finalize_target_checks"]
    written = {}
    for branch in ast.walk(checks):
        if not isinstance(branch, ast.If):
            continue
        kinds = [compare.comparators[0].attr for compare in ast.walk(branch.test)
                 if isinstance(compare, ast.Compare) and ast.unparse(compare.left) == "stop_kind"
                 and isinstance(compare.ops[0], ast.Eq) and ast.unparse(compare.comparators[0]).startswith(
                     "states.STOP_KIND_")]
        for kind in kinds:
            for node in branch.body:
                if (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "check.reasons"
                        and _rc_call(node.value, "lead")):
                    codes = {ast.literal_eval(call.args[0]) for call in ast.walk(node.value.args[0])
                             if _rc_call(call, "reason")}
                    if codes:
                        written.setdefault(getattr(states, kind), set()).update(codes)
    # The overlays that carry their own params; reading none of them would make this gate vacuous.
    missing = {states.STOP_KIND_USER, states.STOP_KIND_REQUEST_BUDGET, states.STOP_KIND_DURATION} - set(written)
    problems = [f"runner._finalize_target_checks: no overlay code read for stop kind {kind}" for kind in sorted(missing)]
    for kind, codes in sorted(written.items()):
        run = runner._Run(config(), None, None)
        run._latch_stop(kind)
        assert run.stop_cause.kind == kind
        mapped = run.stop_cause_reason("service")
        if codes != {getattr(mapped, "code", None)}:
            problems.append(f"stop kind {kind}: _finalize_target_checks writes {sorted(codes)}, stop_cause_reason gives "
                            f"{getattr(mapped, 'code', None)}")
    return problems


def test_checks_stop_overlays_and_stop_cause_reason_agree_on_each_kinds_code():
    source = (SRC / "runner.py").read_text(encoding="utf-8")
    assert stop_kind_code_problems(source) == []


def test_stop_kind_code_gate_fails_when_an_overlay_drifts():
    source = (SRC / "runner.py").read_text(encoding="utf-8")
    old = 'check.reasons = rc.lead(rc.reason("budget_limited", minimum=check.remediation["minimum"]), check.reasons)'
    assert source.count(old) == 1
    problems = stop_kind_code_problems(source.replace(old, old.replace('"budget_limited"', '"time_limited"')))
    assert problems == ["stop kind request_budget: _finalize_target_checks writes ['time_limited'], "
                        "stop_cause_reason gives budget_limited"], problems


def test_blocked_report_fills_missing_selected_checks_with_their_code():
    from giraffe.models import RunReport
    from giraffe.summary_model import checks_with_baseline_notes
    from tests.test_runner import config
    report = RunReport(run_id="r", started_at="now", finished_at="now", overall="blocked",
                       manifest={"config": config(checks=["access", "serving"]).model_dump(mode="json")})
    checks = [check for check, _ in checks_with_baseline_notes(report)]
    assert [check.id for check in checks] == ["access", "serving"]
    for check in checks:
        assert_reasons(check, "run_blocked_before_check", sentence="Run blocked before this check could execute.")


def test_failure_summary_passes_reasons_through(tmp_path):
    from giraffe.models import RunReport
    from giraffe.reporting import save_failure_summary
    report = RunReport(run_id="r", started_at="now", finished_at="now", overall="blocked", manifest={}, checks=[
        CheckResult(id="serving", target="t", title="Serving", status="pass", summary="ok"),
        CheckResult(id="access", target="t", title="Access", status="blocked", summary="Internal error.",
                    reasons=[rc.reason("internal_error")])])
    save_failure_summary(report, tmp_path, OSError(28, "disk full"))
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert "reasons" not in saved["checks"][0]
    assert saved["checks"][1]["reasons"] == [{"code": "internal_error", "params": {}}]


# --- A reason cannot grow with the run (the fallback summary copies reasons whole) ---------------

def _delayed_first_output(slow):
    """The first_output ladder with ``slow`` violations, each inside a client scheduling delay (client_delayed)."""
    import uuid
    from giraffe import runner
    from giraffe.models import Limits, RunConfig
    from giraffe.timing import TimingHealth
    from tests.test_check_intent_round2_core import record
    configured = RunConfig(targets=[dict(name="t", url="http://local", model="m")], checks=["first_output"],
                           limits=Limits(first_output_ms=10_000))
    run = runner._Run(configured, None, None)
    run.timing_health = TimingHealth(0)
    run.records = [record(uuid.uuid4().hex, check_ids=["first_output"], timing_start_ms=i * 30_000,
                          completed_ms=i * 30_000 + 21_000, elapsed_ms=21_000, first_output_ms=20_000 if i else 1,
                          last_output_ms=20_001, stream_end_ms=21_000) for i in range(slow + 1)]
    run.timing_health.windows.extend(dict(start_ms=i * 30_000 + 1, end_ms=i * 30_000 + 15_000, lag_ms=14_949)
                                     for i in range(1, slow + 1))
    checks = runner._checks(run, configured.targets[0])
    first = next(check for check in checks if check.id == "first_output")
    assert first.reasons[0].code == "client_delayed" and len(first.metrics["unattributed_timing_violations"]) == slow
    return checks, run.records


def _usage_missing_cancellation(caps):
    """The cancellation ladder with ``caps`` output-cap replies that carry no usage (usage_missing)."""
    import uuid
    from giraffe import runner
    from tests.test_ladder_reasons import record
    from tests.test_runner import config
    common = dict(check="cancellation", target="service")
    records = [
        record("cancel", scenario="client_cancel", status="cancelled", valid=False, first_output_ms=1.0,
               client_cancelled_ms=5.0, client_cancelled_at_ns=1, answer_chunks=5, **common),
        record("probe", scenario="cancellation_probe", output="ok", score=True, **common),
        record("control", scenario="limits", fixture_id="limits.stop_control.v1", output="blue [END] green", **common),
        record("stop", scenario="limits", fixture_id="limits.stop.v1", output="blue", finish_reason="stop", **common),
        *(record(uuid.uuid4().hex, scenario="limits", fixture_id="limits.output_cap.v1", output="",
                 finish_reason="stop", requested_max_tokens=8, **common) for _ in range(caps))]
    run = runner._Run(config(checks=["cancellation"]), None, None)
    run.records = records
    checks = runner._checks(run, run.config.targets[0])
    assert next(check for check in checks if check.id == "cancellation").reasons[0].code == "usage_missing"
    return checks, records


def _failure_summary(checks, records, directory):
    from giraffe.models import RunReport
    from giraffe.reporting import save_failure_summary
    report = RunReport(run_id="r", started_at="now", finished_at="now", overall="inconclusive", manifest={},
                       checks=checks, requests=records)
    return save_failure_summary(report, directory, OSError(28, "No space left on device"))


def test_failure_summary_of_400_delayed_requests_fits_a_nearly_full_disk(tmp_path, monkeypatch):
    """Review sequence: 400 violating request ids, and the disk takes no file over 8 KiB; main saved this summary."""
    import errno
    from giraffe import reporting, storage
    checks, records = _delayed_first_output(400)
    write = reporting._atomic_write_chunks

    def nearly_full(path, chunks):
        chunks = list(chunks)
        if path.name == "summary.json" and sum(len(chunk.encode()) for chunk in chunks) > 8 * 1024:
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return write(path, chunks)
    monkeypatch.setattr(reporting, "_atomic_write_chunks", nearly_full)
    message = _failure_summary(checks, records, tmp_path)
    assert message.endswith("a summary was saved."), message
    assert storage.read_json_object(tmp_path / "summary.json")["summary_saved"] is True


@pytest.mark.parametrize("build", [_delayed_first_output, _usage_missing_cancellation],
                         ids=["client_delayed", "usage_missing"])
def test_failure_summary_does_not_grow_with_offending_requests(build, tmp_path):
    """The fallback summary of 20 and of 2,000 offending requests differ only in their numbers."""
    encoded = []
    for count in (20, 2_000):
        directory = tmp_path / str(count)
        directory.mkdir()
        assert _failure_summary(*build(count), directory).endswith("a summary was saved.")
        encoded.append(re.sub(rb"\d+", b"0", (directory / "summary.json").read_bytes()))
    assert encoded[0] == encoded[1]


# --- R1: a reason's size is bounded by the registry alone ------------------------------------

def unbounded_list_params(registry) -> list[str]:
    """M1: every ``list[str]`` param, required or optional, declares a closed vocabulary."""
    return [f"{code}.{name} is a list with no closed vocabulary: declare values={{'{name}': <frozenset, a giraffe.states "
            f"set name, or a dotted \"module.NAME\">}}, or carry a count (int) instead of the list"
            for code, spec in registry.items() for name, kind in {**spec.required, **spec.optional}.items()
            if kind == "list[str]" and name not in spec.values]


def test_every_list_param_declares_a_closed_vocabulary():
    assert unbounded_list_params(rc.VERDICT_REASONS) == []


def test_list_param_gate_names_the_row_and_what_it_must_declare(monkeypatch):
    monkeypatch.setitem(rc.VERDICT_REASONS, "open_list", rc.ReasonSpec(frozenset({"inconclusive"}),
                                                                       optional={"ids": "list[str]"}))
    assert unbounded_list_params(rc.VERDICT_REASONS) == [
        "open_list.ids is a list with no closed vocabulary: declare values={'ids': <frozenset, a giraffe.states set "
        "name, or a dotted \"module.NAME\">}, or carry a count (int) instead of the list"]


def reason_construction_problems(module: str, source: str) -> list[str]:
    """M3a: ``rc.reason`` is the one constructor of a ``Reason`` in ``src/``.

    An aliased import of ``Reason`` from the models module is reported, and each alias counts as ``Reason`` for
    the call forms; an unaliased import used only in annotations is allowed.
    """
    tree = ast.parse(source)
    names, problems = {"Reason"}, []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "models":
            for alias in node.names:
                if alias.name == "Reason" and alias.asname:
                    names.add(alias.asname)
                    problems.append((node.lineno, f"{module}:{node.lineno}: import Reason without an alias"))

    def named_reason(node):
        return (isinstance(node, ast.Name) and node.id in names) or (
            isinstance(node, ast.Attribute) and node.attr == "Reason")
    problems += [(node.lineno, f"{module}:{node.lineno}: build a Reason with rc.reason")
                 for node in ast.walk(tree) if isinstance(node, ast.Call) and (
                     named_reason(node.func) or (isinstance(node.func, ast.Attribute)
                                                 and node.func.attr in {"model_validate", "model_construct"}
                                                 and named_reason(node.func.value)))]
    return [problem for _, problem in sorted(problems)]


def test_reasons_are_built_only_by_the_one_constructor():
    problems = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name != "reason_codes.py":
            problems += reason_construction_problems(path.name, path.read_text(encoding="utf-8"))
    assert problems == []


def test_constructor_gate_reports_each_construction_form():
    source = ("from giraffe.models import Reason\nfrom giraffe import models\nReason(code='x')\n"
              "models.Reason(code='x')\nReason.model_validate({'code': 'x'})\nReason.model_construct(code='x')\n"
              "rc.reason('internal_error')\n")
    assert reason_construction_problems("m.py", source) == [
        f"m.py:{line}: build a Reason with rc.reason" for line in (3, 4, 5, 6)]


def test_constructor_gate_reports_an_aliased_import_and_calls_through_the_alias():
    source = ("from .models import Reason as R\nfrom giraffe.models import Reason as Why\nR(code='x')\n"
              "Why.model_validate({'code': 'x'})\nR.model_construct(code='x')\n")
    assert reason_construction_problems("m.py", source) == [
        "m.py:1: import Reason without an alias", "m.py:2: import Reason without an alias",
        *(f"m.py:{line}: build a Reason with rc.reason" for line in (3, 4, 5))]
    # An unaliased import used only in an annotation (backend_cancellation.server_stop_result) is allowed.
    assert reason_construction_problems("m.py", "from giraffe.models import Reason\ndef f() -> Reason | None: ...\n") == []


@pytest.mark.parametrize(("build", "code", "params"), [
    (lambda: rc.reason("endpoint_unavailable", error_classes=["ConnectError", "KeyError"]),
     "endpoint_unavailable", {"error_classes": ["ConnectError"]}),
    (lambda: rc.reason("endpoint_unavailable", error_classes=["ConnectError", "SSLError", "ConnectError"]),
     "endpoint_unavailable", {"error_classes": ["ConnectError", "SSLError"]}),
    (lambda: rc.reason("endpoint_unavailable", error_classes=("ConnectError",)), "endpoint_unavailable", {}),
    (lambda: rc.reason("endpoint_unavailable", error_classes={"ConnectError"}), "endpoint_unavailable", {}),
    (lambda: rc.reason("endpoint_unavailable", error_classes="ConnectError"), "endpoint_unavailable", {}),
    (lambda: rc.reason("client_delayed", violations=["r1", "r2"]), "client_delayed", {}),
    (lambda: rc.reason("strict_consistency_violated", scope="within_level", scenario="u" * 10_000),
     "strict_consistency_violated", {"scope": "within_level"}),
    (lambda: rc.reason("followup_failed", user_id="user-33"), "followup_failed", {}),
    (lambda: rc.reason("client_setup_failed", setup_cause="exception text"), "client_setup_failed", {}),
    (lambda: rc.reason("not_dispatched", url="http://x", count=2), "not_dispatched", {"count": 2}),
    (lambda: rc.reason("made_up", count=1), "made_up", {}),
    (lambda: rc.mapped_reason(rc.CANCELLATION_FACT_REASONS, "output_cap", violations=[1]), "output_cap_exceeded", {}),
], ids=["outside-vocabulary-item", "repeated-item", "tuple", "set", "str-for-list", "list-for-int",
        "over-long-str", "outside-vocabulary-user-id", "outside-vocabulary-str", "undeclared", "unregistered", "mapped"])
def test_the_constructor_keeps_only_params_its_row_allows(build, code, params, monkeypatch, caplog):
    with pytest.raises(AssertionError, match=re.escape(repr(code))):
        build()
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    with caplog.at_level(logging.WARNING, logger="giraffe.reason_codes"):
        built = build()
    assert (built.code, built.params) == (code, params)
    assert len(caplog.records) == 1


def test_the_constructor_never_changes_its_argument_and_keeps_conforming_params(monkeypatch, caplog):
    given = ["ConnectError", "KeyError", "ConnectError"]
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", False)
    with caplog.at_level(logging.WARNING, logger="giraffe.reason_codes"):
        built = rc.reason("endpoint_unavailable", error_classes=given)
    assert given == ["ConnectError", "KeyError", "ConnectError"]
    assert built.params["error_classes"] == ["ConnectError"] and built.params["error_classes"] is not given
    caplog.clear()
    monkeypatch.setattr(states, "STRICT_TRANSITIONS", True)
    longest = rc.reason("strict_consistency_violated", scope="within_level", scenario="u" * rc.MAX_REASON_STR_CHARS)
    assert longest.params == {"scope": "within_level", "scenario": "u" * rc.MAX_REASON_STR_CHARS}
    assert rc.reason("followup_failed", user_id="user-32").params == {"user_id": "user-32"}
    assert rc.reason("baseline_check_not_covered", missing_checks=["serving", "first_output"]).params == {
        "missing_checks": ["serving", "first_output"]}
    # A list that already conforms is still copied: the reason never shares the caller's list.
    conforming = ["serving", "first_output"]
    kept = rc.reason("baseline_check_not_covered", missing_checks=conforming).params["missing_checks"]
    assert kept == ["serving", "first_output"] and kept is not conforming
    assert caplog.records == []


# --- A reason states only what its site has established: four static gates ----------------------
# Each lists today's sites with why each is a single window / single failure / run-level fact; a new site fails
# until it is derived from its records or listed here with its justification, and a listed site that is gone fails.

def _owners(tree):
    """Each node's innermost enclosing ``def`` / ``class`` qualname ('' at module level)."""
    owner = {}

    def walk(node, name):
        for child in ast.iter_child_nodes(node):
            inner = (f"{name}.{child.name}" if name else child.name) if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else name
            owner[child] = inner
            walk(child, inner)
    walk(tree, "")
    return owner


def _rc_calls(tree, names=("reason", "mapped_reason")):
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "rc"):
            yield node, node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None


def _ancestors(tree, node):
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    while node in parents:
        node = parents[node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        yield node


def _literal_phases(value):
    """The string literals a ``phase=`` value can take: the constant itself, or every branch of a (nested)
    conditional expression, so ``phase="a" if x else "b"`` reports both."""
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return [value.value]
    if isinstance(value, ast.IfExp):
        return _literal_phases(value.body) + _literal_phases(value.orelse)
    return []


def fixed_phase_sites(sources):
    """(file, function, code, phase) -> count, for every reason call whose ``phase=`` is a string literal or a
    conditional expression with string-literal branches (each literal branch is reported)."""
    from collections import Counter
    found = Counter()
    for name, text in sources.items():
        tree = ast.parse(text)
        owner = _owners(tree)
        for call, code in _rc_calls(tree):
            for keyword in call.keywords:
                if keyword.arg == "phase":
                    for phase in _literal_phases(keyword.value):
                        found[(name, owner.get(call), code, phase)] += 1
    return dict(found)


def fixed_phase_rows(maps):
    """(map, key, phase) for every map row whose params fix a ``phase``."""
    return {(name, key, row[1]["phase"]) for name, table in maps.items() for key, row in table.items()
            if isinstance(row, tuple) and "phase" in row[1]}


def except_reason_sites(sources):
    """(file, function, code) -> count, for every reason call lexically inside an ``except`` handler."""
    from collections import Counter
    found = Counter()
    for name, text in sources.items():
        tree = ast.parse(text)
        owner = _owners(tree)
        for call, code in _rc_calls(tree):
            if any(isinstance(node, ast.ExceptHandler) for node in _ancestors(tree, call)):
                found[(name, owner.get(call), code)] += 1
    return dict(found)


def refusal_sites(sources):
    """``budget_limited`` built lexically under a test that calls ``allowed(``: forbidden outright."""
    def calls_allowed(test):
        return any(isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) == "allowed"
                   for node in ast.walk(test))
    found = []
    for name, text in sources.items():
        tree = ast.parse(text)
        for call, code in _rc_calls(tree, ("reason",)):
            if code == "budget_limited" and any(isinstance(node, (ast.If, ast.IfExp, ast.While)) and calls_allowed(node.test)
                                                for node in _ancestors(tree, call)):
                found.append(f"{name}:{call.lineno}")
    return found


def stop_cause_reads(sources):
    """The operations reading the run-wide cause, and their source lines, outside its declaring owner."""
    found = {}
    for name, source in sources.items():
        if name == "stop_cause.py":
            continue
        tree = ast.parse(source)
        owner = _owners(tree)
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Attribute) and node.attr == "stop_cause" and isinstance(node.ctx, ast.Load)):
                continue
            where = owner.get(node) or "<module>"
            if name == "runner.py" and where.startswith("_Run."):
                continue
            operation = node
            while isinstance(parents.get(operation), ast.Attribute):
                operation = parents[operation]
            parent = parents.get(operation)
            if isinstance(parent, (ast.Compare, ast.Call)) and (
                not isinstance(parent, ast.Call) or isinstance(parent.func, ast.Name)
                and parent.func.id in {"asdict", "replace", "finished_fields", "stopping_fields"}
            ):
                operation = parent
            found.setdefault((name, where, ast.unparse(operation)), []).append(node.lineno)
    return found


def _sources():
    return {path.relative_to(SRC).as_posix(): path.read_text(encoding="utf-8") for path in sorted(SRC.rglob("*.py"))}


# G-phase: (file, function, code, phase): (count, why its records are in one window).
FIXED_PHASES = {
    ("response_evaluation.py", "evaluate_context", "requests_failed", "context"): (
        1, "the context check's own records: every request of that check is a context prompt"),
    ("stress_evaluation.py", "evaluate_recovery", "missing_timing", "recovery"): (1, "_missing_timing over probes only (scenario recovery)"),
    ("answer_evaluation.py", "evaluate_pack", "requests_failed", "pack_serial"): (
        1, "pack_control records of this target's pack_specs fixtures: the serial pack only"),
    ("answer_evaluation.py", "evaluate_pack", "correctness_below_limit", "pack_serial"): (1, "the same serial pack_control records"),
    ("answer_evaluation.py", "pack_verdict", "pack_coverage_incomplete", "serial"): (1, "control_status: the serial pack only"),
    ("answer_evaluation.py", "pack_verdict", "correctness_below_limit", "pack_repeat"): (
        1, "loaded_status from _cannot_meet_correctness: the loaded repeat only"),
    ("answer_evaluation.py", "pack_verdict", "pack_coverage_incomplete", "repeat"): (1, "loaded_status: the loaded repeat only"),
}
# G-phase map rows: (map, key, phase): why every consumer of that key feeds it one window.
FIXED_PHASE_ROWS = {
    ("CANCELLATION_FACT_REASONS", "limit_requests_failed", "output_limit"): "failed_limits: limits/stop_control records",
    ("RECOVERY_FACT_REASONS", "baseline_errors", "baseline"): "recovery_baseline records only",
    ("RECOVERY_FACT_REASONS", "sustained_errors", "sustained"): "sustained records only",
    ("RECOVERY_FACT_REASONS", "probe_errors", "recovery"): "probes only (scenario recovery)",
    ("RECOVERY_FACT_REASONS", "probe_timing", "recovery"): "_timing_violations over probes only",
}
# G-except: (file, function, code): (count, the single failure it labels).
EXCEPT_REASONS = {
    ("runner.py", "_restart", "time_limited"): (1, "a TimeoutError of a wait the run deadline bounded"),
    ("runner.py", "_restart", "restart_hook_failed"): (1, "a launch failure, or a wait the request timeout bounded"),
    ("gateway_attribution.py", "_execute", "identity_credentials_unavailable"): (
        1, "ValueError from identities.credential_headers / identity_headers: a credential reference that does not "
           "resolve (reader or selected identity), the one failure those functions raise"),
    ("gateway_attribution.py", "_execute", "reader_url_invalid"): (1, "httpx.InvalidURL from the spend-log reader"),
    ("gateway_attribution.py", "_execute", "spend_log_collection_incomplete"): (
        1, "any reader failure (HTTPError, OSError, TimeoutError, ValueError): the code states only that collection "
           "did not complete, with its attempt count, and names no cause"),
    ("runner.py", "_deferred_attribution", "internal_error"): (
        1, "any unexpected exception from the deferred attribution phase: internal_error names no specific cause"),
}
# G-stopkind. Group repeated operations by owner and expression, and document their use.
STOP_CAUSE_READS = {
    ("runner.py", "_run_suite", "run.stop_cause is not None"): "run-level guards and serialization",
    ("runner.py", "_run_suite", "asdict(run.stop_cause)"): "the report's run-level stop_cause field",
    ("runner.py", "_run_suite", "run.stop_cause.kind == states.STOP_KIND_REQUEST_BUDGET"):
        "the run-level verdict_reason reads the latched request budget stop",
    ("runner.py", "_run_suite", "run.stop_cause.kind == states.STOP_KIND_MEMORY"):
        "the run-level memory verdict reads the latched memory stop",
    ("runner.py", "_run_suite", "finished_fields(run.stop_cause, verdict_reason)"): "run_finished emits the run's stop",
    ("runner.py", "_target", "run.stop_cause.kind not in states.STOP_SOFT_KINDS"):
        "the readiness loop distinguishes hard run-wide stops after checking for this target's own endpoint abort",
    ("runner.py", "_checks", "run.stop_cause is not None"): "guards the hard-stop test for restart readiness",
    ("runner.py", "_checks", "run.stop_cause.kind not in states.STOP_SOFT_KINDS"):
        "restart readiness uses this predicate only after checking for a target endpoint abort; halt_reason selects the label",
    ("request_engine.py", "stop_reason", "replace(run.stop_cause, scope='gateway')"):
        "the request engine narrows the run's user-stop scope when only gateway work remains",
    ("request_engine.py", "stop_reason", "asdict(run.stop_cause)"): "emits the run's scoped stop via its sink",
    ("request_engine.py", "stop_reason", "run.stop_cause is not None"): "guards the run_stopping event",
    ("request_engine.py", "stop_reason", "run.stop_cause.kind not in states.STOP_SOFT_KINDS"):
        "only hard stops stop dispatch and emit run_stopping here",
    ("request_engine.py", "request", "run.stop_cause is not None"): "guards the record's lookups of the run stop",
    ("request_engine.py", "request", "run.stop_cause.kind"):
        "a cut request records the run stop that cut it; this target's own endpoint abort is the next branch",
    ("request_engine.py", "request", "run.stop_cause.kind == states.STOP_KIND_CANCELLED"):
        "counts the sent requests a forced cancellation cut after the suite absorbed it",
    ("request_engine.py", "stop_reason", "stopping_fields(run.stop_cause)"): "run_stopping emits the run's stop",
    ("check_finalization.py", "apply_interruptions", "run.stop_cause.kind == states.STOP_KIND_MEMORY"):
        "a memory-interrupted check avoids duplicating the memory reason when the run stop already labels it",
    ("evidence.py", "recover_evidence", "line.stop_cause"): "the recovered report's run-level stop_cause field",
    ("live_journal.py", "_announced", "line.stop_cause"): "live views show the journaled run's stop",
}


def test_every_fixed_phase_is_listed_with_why_its_records_are_in_one_window():
    assert fixed_phase_sites(_sources()) == {key: count for key, (count, _) in FIXED_PHASES.items()}
    assert fixed_phase_rows(rc.VERDICT_REASON_MAPS) == set(FIXED_PHASE_ROWS)


def test_every_reason_built_in_an_except_handler_is_listed_with_the_failure_it_labels():
    assert except_reason_sites(_sources()) == {key: count for key, (count, _) in EXCEPT_REASONS.items()}


def test_no_refusal_is_labelled_budget_limited_under_an_allowed_test():
    assert refusal_sites(_sources()) == []


def test_every_read_of_the_run_wide_stop_cause_outside_the_run_is_listed():
    reads = stop_cause_reads(_sources())
    unexpected = [f"{path}:{line}: {function} reads {expression}"
                  for (path, function, expression), lines in reads.items()
                  if (path, function, expression) not in STOP_CAUSE_READS for line in lines]
    assert unexpected == []
    assert reads.keys() == STOP_CAUSE_READS.keys()


def test_the_four_gates_report_planted_violations():
    planted = {"scratch.py": (
        "def label(run, target, records):\n"
        "    why = rc.reason('requests_failed', phase='sustained')\n"
        "    again = rc.mapped_reason(TABLE, 'x', phase='sustained')\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError:\n"
        "        why = rc.reason('trace_unreadable')\n"
        "    if not run.allowed(target):\n"
        "        why = rc.reason('budget_limited')\n"
        "    why = rc.reason('budget_limited') if run.allowed(target) else why\n"
        "    kind = run.stop_cause.kind\n"
        "    cause = run.stop_cause\n")}
    assert fixed_phase_sites(planted) == {("scratch.py", "label", "requests_failed", "sustained"): 1,
                                          ("scratch.py", "label", None, "sustained"): 1}
    assert fixed_phase_rows({"TABLE": {"x": ("requests_failed", {"phase": "sustained"}), "y": "requests_failed"}}) == {
        ("TABLE", "x", "sustained")}
    assert except_reason_sites(planted) == {("scratch.py", "label", "trace_unreadable"): 1}
    assert refusal_sites(planted) == ["scratch.py:9", "scratch.py:10"]
    assert stop_cause_reads(planted) == {("scratch.py", "label", "run.stop_cause.kind"): [11],
                                         ("scratch.py", "label", "run.stop_cause"): [12]}
    # A second identical fixed-phase call is counted, so it does not pass unseen.
    doubled = {"m.py": "def f():\n    rc.reason('a', phase='p')\n    rc.reason('a', phase='p')\n"}
    assert fixed_phase_sites(doubled) == {("m.py", "f", "a", "p"): 2}
    # A literal phase chosen by a conditional expression is still fixed: every literal branch is reported, nested too.
    chosen = {"m.py": "def f(check_id, x):\n"
                      "    rc.reason('a', phase='after_cancellation' if check_id == 'cancellation' else 'recovery')\n"
                      "    rc.reason('b', phase='p' if x else ('q' if check_id else window))\n"}
    assert fixed_phase_sites(chosen) == {("m.py", "f", "a", "after_cancellation"): 1, ("m.py", "f", "a", "recovery"): 1,
                                         ("m.py", "f", "b", "p"): 1, ("m.py", "f", "b", "q"): 1}
    # The run itself and stop_cause.py read the cause freely; a nested function inside _Run is still the run.
    inside = {"runner.py": "class _Run:\n    def halt(self):\n        return self.stop_cause.kind\n",
              "stop_cause.py": "def f(run):\n    return run.stop_cause\n"}
    assert stop_cause_reads(inside) == {}
    table = {"load.py": "REASONS = {\n    'stopped': lambda run: run.stop_cause.kind,\n}\n"}
    assert stop_cause_reads(table) == {("load.py", "<module>", "run.stop_cause.kind"): [2]}
    # A new label reading the cause in a trusted function gets its own source location.
    reads = {"runner.py": "def _checks(run):\n"
                          "    if run.stop_cause.kind not in states.STOP_SOFT_KINDS:\n"
                          "        label = rc.reason('run_stopped', stop_kind=run.stop_cause.kind)\n"}
    assert {key: lines for key, lines in stop_cause_reads(reads).items() if key not in STOP_CAUSE_READS} == {
        ("runner.py", "_checks", "run.stop_cause.kind"): [3]}
