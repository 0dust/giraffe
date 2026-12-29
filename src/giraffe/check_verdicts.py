"""Per-check verdict wording: who to blame, what was measured, and the one next step.

The runner decides each check's status; these helpers only phrase it. Every surface (terminal, CI Markdown,
live web UI and exported HTML) renders ``CheckResult.summary``, ``CheckResult.advice`` and
``CheckResult.caveat``, so wording lives here once.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

from . import reason_codes as rc
from .display_format import plain_number
from .fixtures import RECALL_MISS_TEXT, final_answer, is_context_recall, is_refusal
from .models import RequestRecord
from .request_outcome import request_outcome
from .timeout_warning import REQUEST_TIMEOUT_REASONS, output_started, setting_label, timeout_setting

# What each check exercises, as "the miss does not depend on <condition>".
CONDITION = {"cancellation": "cancellation", "recovery": "sustained traffic"}
MECHANISM = {"cancellation": "Cancellation", "recovery": "Recovery after load"}
# The cancellation sections that make up the mechanism (the answer section is judged on its own).
MECHANISM_SECTIONS = (("client_cancelled", "client cancelled"), ("output_limits", "output limits"),
                      ("followup", "follow-up"), ("server_stopped", "server stop"))


def with_advice(summary: str, advice: str | None) -> str:
    """The finding followed by its next step (``withAdvice`` in run-view.mjs)."""
    return f"{summary} {advice}" if advice else summary


def user_stop_summary(retained: int, planned: int | None, opening: str) -> str:
    if planned is None:
        return f"{opening} after {retained} requests. This duration-based workload has no fixed request count."
    return f"{opening} after {retained} of {max(planned, retained)} planned requests."


def _percent(value: float) -> str:
    return f"{value:.1%}".replace(".0%", "%")


FORBIDDEN_KIND = "contained forbidden text"
TOOL_CALL_KIND = "answered with a tool call"
REPEATED_KIND = "repeated text until the output cap"
REPEATED_TEXT_STEP = ("check the chat template, stop sequences and sampling settings "
                      "(for example repetition_penalty in request_options)")


def forbidden_fixtures(records: list) -> str:
    return ", ".join(sorted({r.fixture_id for r in records if r.forbidden_matches}))


def forbidden_sentence(records: list) -> str:
    """Plain verdict wording for wrong answers that contained must_not_contain text (texts stay in the evidence)."""
    return f"Forbidden text (must_not_contain) found in answers to {forbidden_fixtures(records)}."


def forbidden_step(fixtures: str) -> str:
    # Observed fact only: why the model produced the text is for the reader to judge from each reply.
    return f"review the answers to {fixtures}: they contain must_not_contain text; inspect each reply in context"


def miss_kind(record: RequestRecord) -> str:
    """Why one scored answer was wrong, in a user's words (never a server fault)."""
    if record.forbidden_matches:
        # Configured texts are not repeated here; the request evidence names them.
        return (f"{FORBIDDEN_KIND} (cut off at the output cap)" if record.finish_reason == "length"
                else FORBIDDEN_KIND)
    if record.tool_call_reply:
        return TOOL_CALL_KIND
    if record.score_code == rc.ANSWER_REPEATED_TEXT:
        return REPEATED_KIND
    answer = final_answer(record.output or "")[0]
    normalized = " ".join(answer.split())
    evaluation = record.evaluation
    message = record.score_message or ""
    if is_refusal(record, normalized):
        return "refused"
    if record.finish_reason == "length":
        return "cut off at the output cap"
    if record.choice_diagnostic is not None:
        return "wrong choice" if record.choice_diagnostic == "wrong_option" else "unclear choice"
    if record.recall_diagnostic is not None:
        return RECALL_MISS_TEXT[record.recall_diagnostic]
    if evaluation is not None and evaluation.scorer == "json":
        if "differs from the expected" in message:
            return "wrong JSON values"
        return "schema violation" if "schema violation" in message.lower() else "invalid JSON"
    expected = evaluation.expected if evaluation is not None else None
    if is_context_recall(record) and evaluation is not None and evaluation.scorer == "exact" and isinstance(expected, str):
        return "wrong answer"
    if isinstance(expected, str) and normalized and record.finish_reason in {"stop", None}:
        expected = " ".join(expected.split())
        if len(normalized) < len(expected) and expected.startswith(normalized):
            return "stopped early"
        if len(normalized) > len(expected) and normalized.startswith(expected):
            return "kept going past the expected answer"
    if evaluation is not None and evaluation.scorer == "label":
        return "wrong label"
    return "wrong answer"


def _kind_text(kind: str, records: list) -> str:
    if kind == "kept going past the expected answer":
        words = sorted({len(final_answer(r.output or "")[0].split()) for r in records})
        expected = len(str(records[0].evaluation.expected).split())
        found = f"{words[0]}" if len(words) == 1 else f"{words[0]}–{words[-1]}"
        return f"{kind} ({found} words, expected {expected})"
    if kind != "stopped early":
        return kind
    tokens = sorted({r.completion_tokens if r.completion_tokens is not None else r.output_tokens
                     for r in records} - {None})
    reasons = sorted({r.finish_reason for r in records if r.finish_reason})
    detail = []
    if tokens:
        detail.append(f"{tokens[0]} tokens" if len(tokens) == 1 else f"{tokens[0]}–{tokens[-1]} tokens")
    if reasons:
        detail.append("finish_reason " + "/".join(reasons))
    return f"stopped early ({', '.join(detail)})" if detail else kind


def capped_unscored(record: RequestRecord) -> bool:
    return record.score is None and record.score_code is not None and record.finish_reason == "length"


def capped_sentence(records: list) -> str:
    """How many replies reached the output cap unscored, or ""."""
    codes = [r.score_code for r in records if capped_unscored(r)]
    if not codes:
        return ""
    repeated = codes.count(rc.ANSWER_REPEATED_TEXT)
    cut, of = len(codes) - repeated, f"of {len(records)} {'reply' if len(records) == 1 else 'replies'}"
    if cut:
        text = f"{cut} {of} {'was' if cut == 1 else 'were'} cut off at the output cap"
        if repeated:
            text += f" and {repeated} repeated text until it"
    else:
        text = f"{repeated} {of} {REPEATED_KIND}"
    return f" {text}, so {'it counts' if len(codes) == 1 else 'they count'} as neither right nor wrong."


def misses(records: list) -> list[dict]:
    """Wrong scored answers grouped by fixture, each with every distinct miss kind."""
    scored = Counter(r.fixture_id for r in records if r.score is not None)
    # Unscored answers (reasoning spent the budget, truncated, invalid) are named so counts add up.
    unscored = Counter(r.fixture_id for r in records if r.score is None)
    grouped: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record.score is False:
            grouped[record.fixture_id][miss_kind(record)].append(record)
    rows = []
    for fixture in sorted(grouped):
        kinds = grouped[fixture]
        rows.append({"fixture_id": fixture, "failed": sum(len(items) for items in kinds.values()),
                     "scored": scored[fixture], "unscored": unscored[fixture],
                     "kinds": {_kind_text(kind, items): len(items) for kind, items in kinds.items()}})
    return rows


def misses_text(rows: list[dict], scope: str = "") -> str:
    """'short.copy.v2 refused in 3 of 3; x wrong in 2 of 3 (refused ×1, wrong answer ×1)'."""
    parts = []
    for row in rows:
        kinds = row["kinds"]
        extra = f" ({row['unscored']} more not scored)" if row.get("unscored") else ""
        counted = f"in {row['failed']} of {row['scored']}{scope}{extra}"
        if len(kinds) == 1:
            kind = next(iter(kinds))
            parts.append(f"{row['fixture_id']} {'wrong' if kind == 'wrong answer' else kind} {counted}")
        else:
            parts.append(f"{row['fixture_id']} wrong {counted} ("
                         + ", ".join(f"{kind} ×{count}" for kind, count in kinds.items()) + ")")
    return "; ".join(parts)


def _precise_percent(value: float) -> str:
    return f"{Decimal(str(value)).scaleb(2).normalize():f}%"


def correctness_sentence(correct: int, scored: int, required: float, what: str = "answers", *,
                         precise: bool = False) -> str:
    if not scored:
        return ""
    accuracy = correct / scored
    measured = _percent(accuracy)
    required_text = _percent(required)
    if precise:
        required_text = _precise_percent(required)
        rounded = float(measured.removesuffix("%")) / 100
        if (rounded < required) != (accuracy < required) or (rounded > required) != (accuracy > required):
            measured = _precise_percent(accuracy)
    return f"{correct} of {scored} {what} correct ({measured}; required {required_text})"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _low(text: str) -> str:
    return text[:1].lower() + text[1:]


CONTROL_SCENARIOS = {"warm", "cancellation_baseline", "recovery_baseline"}


def _scope(check_id: str, records: list) -> str:
    return (" sustained-traffic requests" if check_id == "recovery"
            and all(r.scenario == "sustained" for r in records if r.score is not None) else "")


PROBLEMS = {"request_errors": "request or protocol failures were observed",
            "timing_exceeded": "configured timing limits were exceeded"}


def fixture_attribution(row: dict) -> str:
    """One wrong fixture: ``model`` only when it missed, scored, both before the condition and under it, about as often.

    ``baseline`` when every miss came before the condition and its answers under the condition were right;
    ``uncertain`` when nothing under the condition was scored, so the two cannot be compared.
    """
    if not row.get("control_scored"):
        return "uncontrolled"
    if not row["condition_scored"]:
        return "uncertain"
    if not row["condition_failed"]:
        return "baseline"
    control = row["control_failed"] / row["control_scored"]
    condition = row["condition_failed"] / row["condition_scored"]
    return "model" if row["control_failed"] and control >= condition / 2 else "condition"


def server_stop_only(mechanism: dict) -> bool:
    """Cancellation inconclusive only because server stop was not confirmed; everything else passed."""
    return mechanism.get("status") == "inconclusive" and (mechanism.get("cause") or "").startswith("server_")


def answer_failures(records: list[RequestRecord], warm: list[RequestRecord]) -> list[dict]:
    failed = Counter(r.fixture_id for r in records if r.score is False)
    scored = Counter(r.fixture_id for r in records if r.score is not None)
    control_failed = Counter(r.fixture_id for r in warm if r.score is False)
    control_scored = Counter(r.fixture_id for r in warm if r.score is not None)
    control_refused = Counter(r.fixture_id for r in warm if r.score is False and miss_kind(r) == "refused")
    # Answers under the check's own condition, so control and condition miss rates can be compared.
    controls = {r.id for r in warm}
    condition_failed = Counter(r.fixture_id for r in records if r.score is False and r.id not in controls)
    condition_scored = Counter(r.fixture_id for r in records if r.score is not None and r.id not in controls)
    return [{"fixture_id": fixture, "failed": failed[fixture], "scored": scored[fixture],
             "control_failed": control_failed[fixture], "control_scored": control_scored[fixture],
             "control_refused": control_refused[fixture],
             "condition_failed": condition_failed[fixture], "condition_scored": condition_scored[fixture]}
            for fixture in sorted(failed)]


def answer_attribution(failures: list[dict], mechanism: dict, problems: list[str]) -> str:
    """Who to blame for wrong cancellation/recovery answers, from evidence only.

    ``mechanism`` when the mechanism failed or was inconclusive, or other faults occurred (it leads);
    otherwise the shared per-fixture class (``model``, ``condition``, ``uncontrolled``) or ``mixed``.
    An unconfirmed server stop alone does not lead: the answers are judged as for a passing mechanism.
    """
    if (mechanism["status"] != "pass" and not server_stop_only(mechanism)) or problems:
        return "mechanism"
    kinds = {fixture_attribution(row) for row in failures}
    return kinds.pop() if len(kinds) == 1 else "mixed"


def mechanism_sentence(check_id: str, mechanism: dict, metrics: dict) -> str:
    """The mechanism's own result; says what was verified and what was not, one fact per detail line."""
    status, summary = mechanism["status"], mechanism["summary"].rstrip(".")
    name = MECHANISM[check_id]
    verified = "client disconnect, output cap, stop sequence and follow-up requests passed"
    if check_id == "cancellation" and server_stop_only(mechanism):
        stopped = (metrics.get("cancellation_results") or {}).get("server_stopped") or {}
        reason = (stopped.get("summary") or "").rstrip(".")
        return (f"Cancellation verified: {verified}.\nNot verified: server-side stop"
                + (f" ({_low(reason)})" if reason else "") + ".")
    if status != "pass":
        return f"{name} itself is {status}: {_low(summary)}."
    if check_id == "cancellation":
        return f"Cancellation worked:\n- {verified}\n- the server stopped the cancelled requests"
    errors, ratio = metrics.get("sustained_error_rate"), metrics.get("latency_ratio")
    parts = []
    if errors is not None:
        parts.append("sustained traffic had no request errors" if errors == 0 else
                     f"sustained traffic stayed within the error allowance ({_percent(errors)} errors)")
    if ratio is not None:
        parts.append(f"light-load requests afterwards took {ratio:.1f}× the baseline median latency")
    return "Recovery itself worked" + (":" + "".join("\n- " + part for part in parts) if parts else ".")


def _control(row: dict) -> str:
    return f"{row['fixture_id']} wrong {row['control_failed']} of {row['control_scored']}"


def _right(rows: list[dict]) -> str:
    return "; ".join(f"{row['fixture_id']} right {row['condition_scored']} of {row['condition_scored']}" for row in rows)


def _row_text(group: str, row: dict, miss: dict | None, scope: str, condition: str) -> str:
    """One fixture, named once: its misses with the condition, then how it did before it."""
    fixture, before = row["fixture_id"], f"{row['control_failed']} of {row['control_scored']}"
    if group == "baseline":
        return (f"{fixture} wrong {before} only before any {condition}, "
                f"right with it ({row['condition_scored']} of {row['condition_scored']})")
    if group == "uncertain":
        return f"{fixture} wrong {before} before any {condition}, none scored with it"
    if group == "model":
        kinds = miss["kinds"]
        counted = (f"in {miss['failed']} of {miss['scored']}{scope}"
                   + (f" ({miss['unscored']} more not scored)" if miss.get("unscored") else ""))
        # One miss word for both phases: "refused" only when every miss in both was a refusal.
        if set(kinds) == {"refused"} and row.get("control_refused") == row["control_failed"]:
            text = f"refused {fixture} {counted}"
        else:
            text = f"answered {fixture} wrong {counted}" + (
                "" if set(kinds) == {"wrong answer"} else
                " (" + ", ".join(f"{kind} ×{count}" for kind, count in kinds.items()) + ")")
        return f"{text}, and also before any {condition} ({before})"
    wrong = misses_text([miss], scope)
    if group == "condition":
        return (f"{wrong}, but right before it ({row['control_scored']} of {row['control_scored']})"
                if not row["control_failed"] else f"{wrong}, versus {before} before it")
    if condition == CONDITION["cancellation"]:
        return f"{wrong}, no comparable scored answer before cancellation"
    return f"{wrong}, never ran without {condition}"


def _group_text(group: str, rows: list[dict], by_fixture: dict, scope: str, condition: str) -> str:
    return ("the model " if group == "model" else "") + "; ".join(
        _row_text(group, row, by_fixture.get(row["fixture_id"]), scope, condition) for row in rows)


def followup_misses(failures: list[dict], records: list) -> str:
    """Wrong cancellation follow-ups, each fixture named once with its evidenced cause, in the verdict's wording."""
    by_fixture = {row["fixture_id"]: row for row in misses(records)}
    groups = {}
    for row in failures:
        groups.setdefault(fixture_attribution(row), []).append(row)
    return "; ".join(_group_text(group, rows, by_fixture, "", CONDITION["cancellation"]) for group, rows in groups.items())


def answer_verdict(check_id: str, kind: str, failures: list[dict], records: list, metrics: dict, limits,
                   mechanism: dict, problems: list[str]) -> tuple[str, list[str]]:
    """One head sentence naming the failure and its layer, plus detail sentences for the detail layer."""
    condition, name = CONDITION[check_id], MECHANISM[check_id]
    # Counts "with the condition" exclude warm-up and baseline answers, as condition_failed/scored do.
    records = [r for r in records if r.scenario not in CONTROL_SCENARIOS]
    scope = _scope(check_id, records)
    by_fixture = {row["fixture_id"]: row for row in misses(records)}

    def wrong(rows, scope=scope):
        return misses_text([by_fixture[row["fixture_id"]] for row in rows if row["fixture_id"] in by_fixture], scope)

    detail = []
    controlled = [row for row in failures if row.get("control_scored")]
    if controlled:
        lead = f"Before any {condition} (warm-up or baseline requests):"
        detail.append(f"{lead} {_control(controlled[0])}." if len(controlled) == 1
                      else lead + "".join("\n- " + _control(row) for row in controlled))
    groups = {}
    for row in failures:
        groups.setdefault(fixture_attribution(row), []).append(row)
    # Only answers failed and the mechanism itself passed: say so first, then name each fixture once.
    worked = f"{name.split()[0]} worked; "
    if check_id == "cancellation":
        # "Worked" only when every mechanism section passed; otherwise name the ones that did not.
        sections = metrics.get("cancellation_results") or {}
        open_parts = [f"{label} {sections[key]['status']}" if key in sections else f"{label} not checked"
                      for key, label in MECHANISM_SECTIONS if (sections.get(key) or {}).get("status") != "pass"]
        if open_parts:
            worked = f"Cancellation not fully verified ({', '.join(open_parts)}); "

    def text(group, rows=failures):
        return _group_text(group, rows, by_fixture, scope, condition)

    if kind == "model":
        head = f"{worked}{text('model')}."
    elif kind == "condition":
        lead = "only with" if all(not row["control_failed"] for row in failures) else "far more often with"
        head = f"{worked}answers went wrong {lead} {condition}: {text('condition')}."
    elif kind == "baseline":
        head = f"{worked}{text('baseline')}."
    elif kind == "uncertain":
        head = (f"{worked}{'; '.join(_control(row) for row in failures)} before any {condition}; "
                f"no answers with {condition} were scored, so the cause is unknown.")
    elif kind == "uncontrolled":
        head = (f"{worked}{wrong(failures, '')} during {condition}; it never ran without {condition}, "
                f"so the cause (model or {condition}) is unknown.")
    elif kind == "mixed":
        head = (f"{worked}answers went wrong with {condition}: "
                + "; ".join(text(group, rows) for group, rows in groups.items()) + ".")
    else:
        if mechanism["status"] == "pass":
            lead = _cap("; ".join(PROBLEMS[code] for code in problems))
        elif mechanism["status"] == "fail":
            lead = mechanism["summary"].rstrip(".") + "".join("; " + PROBLEMS[code] for code in problems)
        else:
            lead = f"{name} {mechanism['status']}: {_low(mechanism['summary'].rstrip('.'))}"
        # Misses with no condition answer wrong happened only in the baseline phase; name them as such.
        during = [row for row in failures if row["fixture_id"] in by_fixture]
        before = [row for row in failures if row["fixture_id"] not in by_fixture and row["control_failed"]]
        right = [row for row in before if row["condition_scored"]]
        unscored = [row for row in before if not row["condition_scored"]]
        parts = ([wrong(during)] if during else []) + (
            [f"{'; '.join(_control(row) for row in right)} (only before any {condition})"] if right else []) + (
            [f"{'; '.join(_control(row) for row in unscored)} (before any {condition}; none scored with it)"]
            if unscored else [])
        head = f"{lead}; answers were also wrong: {'; '.join(parts)}." if parts else f"{lead}."
    if kind != "mechanism":
        detail.append(mechanism_sentence(check_id, mechanism, metrics))
    if check_id == "recovery" and metrics.get("scored"):
        detail.append("Overall " + correctness_sentence(metrics["correct"], metrics["scored"], limits.min_correctness,
                                                        "recovery-check answers") + ".")
    return head, detail


def _model_step(check_id: str, rows: list[dict]) -> str:
    fixtures = ", ".join(row["fixture_id"] for row in rows)
    kinds = {kind.split(" (")[0] for row in rows for kind in row["kinds"]}
    if kinds == {"refused"}:
        step = (f"check the model's chat template and system prompt for {fixtures}, or use a model "
                "that follows its instruction")
    elif kinds == {"kept going past the expected answer"}:
        step = f"use a model that follows the length instruction in {fixtures}"
    elif kinds == {"stopped early"}:
        step = f"use a model that completes {fixtures}"
    elif kinds == {REPEATED_KIND}:
        step = f"{REPEATED_TEXT_STEP} for {fixtures}"
    elif kinds == {"cut off at the output cap"}:
        step = f"raise the output cap for {fixtures} so the model can finish its answer"
    else:
        step = f"use a model or prompt format that answers {fixtures} correctly"
    if check_id == "recovery":
        step += ", or lower test_options.recovery.limits.min_correctness to judge recovery on errors and timing alone"
    return step


def answer_remedy(check_id: str, kind: str, rows: list[dict], failures: list[dict]) -> str:
    """The next step for wrong answers, from the evidenced layer of each fixture.

    Mixed evidence takes the step for the most server-side group: condition-dependent, then uncontrolled,
    then uncertain, model, baseline-only, naming only that group's fixtures.
    """
    by_fixture = {row["fixture_id"]: row for row in rows}
    groups = {}
    for row in failures:
        groups.setdefault(fixture_attribution(row), []).append(by_fixture.get(row["fixture_id"], row))
    group = kind if kind in groups else next(g for g in ("condition", "uncontrolled", "uncertain", "model", "baseline")
                                             if g in groups)
    chosen = groups[group]
    fixtures = ", ".join(row["fixture_id"] for row in chosen)
    if group == "condition":
        step = (f"check whether the server reuses state from cancelled requests (slot or cache reuse) for {fixtures}"
                if check_id == "cancellation" else
                f"check how the server handles concurrent requests (batching, cache reuse, sampling settings) for {fixtures}")
    elif group == "uncontrolled":
        step = (f"send one failing {fixtures} prompt on its own: if it is right alone, check how the server "
                f"handles {CONDITION[check_id]}; if not, the model cannot answer it. Then rerun")
    elif group == "uncertain":
        step = (f"get scored {fixtures} answers with {CONDITION[check_id]} to compare with those before it "
                "(check for truncated or reasoning-only answers)")
    else:  # model, or misses only before the condition: without it the model answered wrong
        step = _model_step(check_id, [row for row in chosen if "kinds" in row])
    return step if group == "uncontrolled" else step + ", then rerun"


_AT_CAP = "raise test_options.cancellation.max_output_tokens so the reply is still streaming after the cancellation trigger"
_UNSTREAMED = "disable response buffering or event coalescing between Giraffe and the server so output streams as it is generated"
_EARLY = "lower test_options.cancellation.cancel_after_chunks so the reply is still streaming when the client cancels"
# Server stop cannot be confirmed here: how to accept the inconclusive result in CI.
_ACCEPT_IN_CI = "; in CI, run with `--fail-on fail` to accept an inconclusive server stop"
_OLLAMA_CAPACITY = ("accept server stop as unconfirmed on Ollama, which reports only capacity release, not a native abort; "
                    "only SGLang or vLLM traces can confirm it" + _ACCEPT_IN_CI)
_DECLARE_ENGINE = ("declare the engine (metrics_profile or deployment runtime) so Giraffe knows which server evidence "
                   "to read")
# What to configure so a same-host engine's trace reaches Giraffe.
_TRACE_SETUP = {
    "vllm": ("start vLLM with --scheduler-cls giraffe.vllm_cancellation_hooks.CancellationScheduler, with Giraffe installed in "
             "the vLLM server's Python environment, GIRAFFE_TRACE_FILE (an existing file) and GIRAFFE_TRACE_MODEL "
             "(the served model name), then set test_options.cancellation.trace_file to that file"),
    "sglang": ("run `giraffe sglang-traces --output FILE` (sglang-tracing extra) with SGLang exporting OTLP traces to "
               "127.0.0.1:4318, then set test_options.cancellation.trace_file to FILE"),
    "ollama": _OLLAMA_CAPACITY,
}
# Why no trace matched a cancelled request, per engine: only vLLM's scheduler hook reads GIRAFFE_TRACE_MODEL.
_NO_MATCH = {
    "vllm": ("check the trace file is the one this server writes now, GIRAFFE_TRACE_MODEL equals the served model, "
             "and raise trace_wait_seconds if the exporter is slow"),
    "sglang": ("check the trace file is the one `giraffe sglang-traces --output FILE` writes for this server now, "
               "that SGLang exports OTLP traces to 127.0.0.1:4318, and raise trace_wait_seconds if the exporter is slow"),
    "ollama": "check server_log is the log this Ollama server writes now and that no other client uses the server during the run",
}

# Steps that are not "change something, then rerun": the engine cannot show a native abort, or the step is the rerun
# (or names it before how to accept the result in CI).
_NO_RERUN = {"server_runtime_unsupported", "server_capacity_only", "server_natural_completion_race", "server_remote_target"}

_CAUSE_STEPS = {
    "cancellation": {
        "output_cap": "check that the server enforces max_tokens on every request",
        "stop_ignored": "check the server's stop-sequence support (the stop parameter)",
        "limit_requests_failed": "inspect the failed output-limit requests' HTTP or protocol errors and fix their cause",
        "followup_failed": "inspect the follow-up requests that failed after cancellation and fix the server error",
        "not_exercised": "make sure the server streams output before the client disconnects (stream: true) and that follow-up requests complete",
        "reply_finished_at_cap": _AT_CAP,
        "reply_finished_unstreamed": _UNSTREAMED,
        "reply_finished_early": _EARLY,
        "reasoning_budget": "raise the output cap or configure the model to answer without long reasoning",
        "stop_unverified": "check that the server returns finish_reason stop and honours the stop parameter",
        "usage_missing": "enable completion token usage reporting (stream_options.include_usage)",
        "followup_not_run": "check why the run ended before the follow-up requests completed",
        "cap_not_run": "give the run enough request budget for the output-cap request",
        "followup_delayed": "check whether the server keeps generating cancelled requests (cancellation support, slot release)",
        "no_baseline_compare": "let both the pre-cancellation baseline and the follow-up request complete",
        "no_stream": "enable streaming (stream: true, omit --no-stream) so the client can interrupt a request",
        "server_failed": "check that the server aborts cancelled requests and releases their capacity",
        # Server stop not confirmed: one step per reason (see backend_cancellation.server_stop_result).
        "server_no_stream": "enable streaming (stream: true, omit --no-stream) so the client can interrupt a request",
        "server_runtime_unsupported": ("accept server stop as unconfirmed: this engine writes no per-request termination trace "
                                       "Giraffe can read (only SGLang and vLLM can confirm it)" + _ACCEPT_IN_CI),
        "server_runtime_undeclared": _DECLARE_ENGINE,
        "server_remote_target": ("rerun Giraffe on the server's machine against a localhost URL, since server traces need a "
                                 "shared clock" + _ACCEPT_IN_CI),
        # Only reached without a declared engine; a declared one gets its own setup (_TRACE_SETUP).
        "server_no_trace_configured": _DECLARE_ENGINE,
        "server_trace_unavailable": "check that the trace or log path exists and Giraffe can read it",
        "server_trace_prerequisite": "fix the reported prerequisite: {prerequisite}",
        "server_reply_finished_at_cap": _AT_CAP,
        "server_reply_finished_unstreamed": _UNSTREAMED,
        "server_reply_finished_early": _EARLY,
        "server_natural_completion_race": "rerun, and if it repeats, check that the server aborts a request when its client disconnects",
        "server_exporter_delay": "raise cleanup_seconds or reduce the trace exporter's batching delay",
        "server_trace_timing_unavailable": "collect SGLang traces through `giraffe sglang-traces --output FILE`",
        "server_no_matching_trace": "check the trace file is the one this server writes now, and raise trace_wait_seconds if the exporter is slow",
        "server_request_id_missing": ("check that the server's streamed responses carry a request id (the OpenAI-compatible id field) "
                                      "and that no proxy between Giraffe and the server removes it"),
        "server_capacity_only": _OLLAMA_CAPACITY,
        "server_incomplete": "give the run enough request budget and time for every server-stop probe",
        "server_not_run": "give the run enough request budget and time for every server-stop probe",
        "unscored_answers": "check the unscored answers (truncated or reasoning-only)",
    },
    "recovery": {
        "baseline_errors": "inspect the light-load baseline requests that failed before any sustained traffic and fix their cause",
        "sustained_errors": "inspect the requests that failed during sustained traffic and fix the server's error cause",
        "probe_errors": "inspect the recovery requests that failed after sustained traffic and fix the server's error cause",
        "probe_timing": "inspect the slow recovery requests and server load after sustained traffic",
        "reasoning_budget": "raise the output cap or configure the model to answer without long reasoning",
        "unfinished": "allow the full sustained window and recovery batches within the run's time and request limits",
        "unscored_answers": "check the unscored answers (truncated or reasoning-only)",
        "client_delayed": "rerun from an idle load-generator machine so timing can be attributed to the server",
        "missing_timing": "enable streaming and token usage so the configured recovery limits can be measured",
        "ratio_evidence": "let both baseline and recovery batches complete with streamed first-output timing",
    },
}


def cancellation_section_prefix(metrics: dict) -> str:
    sections = metrics.get("cancellation_results")
    if not sections:
        return ""
    return (f"Client cancelled: {sections['client_cancelled']['status']}; "
            f"follow-up: {sections['followup']['status']}; "
            f"output limits: {sections['output_limits']['status']}; "
            f"server stopped: {sections['server_stopped']['status']}; "
            f"answer check: {sections['answer']['status']}. ")


def cancellation_inconclusive_remedy(metrics: dict) -> str | None:
    # Unfinished work uses the run's stop guidance, and budget advice needs the observed caps.
    cause = metrics.get("mechanism_cause")
    if (metrics.get("reason_code") != "unfinished" and cause != "reasoning_budget"
            and cause in _CAUSE_STEPS["cancellation"]):
        return mechanism_remedy("cancellation", cause, [], (metrics.get("cancellation_results") or {}).get("server_stopped"))
    return None


_BACKEND_FAILURE_STEPS = {
    "reference": "inspect the failed uncancelled Ollama reference request and fix the server error",
    "generation": "inspect the server-stop probe's generation request and fix the server error or timeout",
    "followup": "inspect the failed server-stop probe's follow-up request and fix the server error or timeout",
}


def mechanism_remedy(check_id: str, cause: str | None, problems: list[str], server_stopped: dict | None = None,
                     *, followup_stage: str | None = None) -> str:
    """The next step for the cancellation/recovery mechanism, chosen by its recorded cause code.

    ``server_stopped`` (the cancellation server-stop result) names the engine whose trace setup
    is missing and the unmet evidence prerequisite.
    """
    server_stopped = server_stopped or {}
    if cause is None and "request_errors" in problems:
        step = "inspect the failed requests' HTTP or protocol errors and fix the server or timeout cause"
    elif cause is None and problems:
        step = "inspect the slow requests and server load during sustained traffic"
    elif cause == "followup_failed" and followup_stage in _BACKEND_FAILURE_STEPS:
        step = _BACKEND_FAILURE_STEPS[followup_stage]
    elif cause == "server_no_trace_configured" and server_stopped.get("runtime") in _TRACE_SETUP:
        step = _TRACE_SETUP[server_stopped["runtime"]]
    elif cause == "server_no_matching_trace" and server_stopped.get("runtime") in _NO_MATCH:
        step = _NO_MATCH[server_stopped["runtime"]]
    else:
        step = _CAUSE_STEPS[check_id].get(cause or "", "inspect the failed requests and fix their cause")
        if cause == "server_trace_prerequisite":
            step = step.format(prerequisite=(server_stopped.get("prerequisite") or "see the server-stop result").rstrip("."))
    return step if cause in _NO_RERUN or step == _OLLAMA_CAPACITY else step + ", then rerun"


# Server parallelism: one evidence phrase, one engine identification and one remedy wording, shared by
# the correctness/JSON "Concurrency not tested" caveat and the load test's serialisation diagnosis.
ENGINE_NAMES = {"ollama": "Ollama", "llamacpp": "llama.cpp", "vllm": "vLLM", "sglang": "SGLang",
                "tgi": "TGI", "lmdeploy": "LMDeploy", "tensorrt-llm": "TensorRT-LLM", "mlx-lm": "mlx-lm",
                "mtplx": "MTPLX"}
# Settings that bound how many requests an engine runs at once.
PARALLEL_REMEDIES = {
    "ollama": "Set OLLAMA_NUM_PARALLEL={level} or higher where Ollama runs (Ollama can fall back to 1 when memory is short), restart it and rerun.",
    "llamacpp": "Start llama-server with --parallel {level} or higher and raise --ctx-size to match, because the context is split across the parallel slots; then rerun.",
    "vllm": "Raise vLLM --max-num-seqs to at least {level} and check that KV-cache memory allows {level} running requests, then rerun.",
    "sglang": "Raise SGLang --max-running-requests to at least {level} and check that KV-cache memory allows {level} running requests, then rerun.",
    "lmdeploy": "Raise LMDeploy --max-batch-size to at least {level}, then rerun.",
}
STREAMING_OFF_REMEDY = "Enable streaming (stream: true, omit --no-stream) and rerun."
UNATTRIBUTED = "Giraffe cannot tell whether a gateway or the server limits it"


def _engine_key(value: str) -> str:
    value = value.lower()
    return "vllm" if value.startswith("vllm") else {"llama.cpp": "llamacpp"}.get(value, value)


def target_engines(run, target) -> set[str]:
    """Engine declarations, or known placement when no declaration exists."""
    deployment = target.deployment
    declared = {_engine_key(value) for value in (target.metrics_profile, deployment.discovery,
                                                 deployment.runtime.get("engine"))
                if isinstance(value, str) and value.lower() not in {"unknown", "none"}}
    if declared:
        return declared
    placement = (run.observations.get(target.name, {}).get("deployment") or {}).get("model_placement") or {}
    runtime = placement.get("runtime")
    return {runtime} if runtime in ENGINE_NAMES else set()


def server_engine(run, target) -> str | None:
    """Prefer consistent declarations or placement, then Ollama's response marker."""
    engines = target_engines(run, target)
    if engines:
        return next(iter(engines)) if len(engines) == 1 else None
    if any(r.target == target.name and r._system_fingerprint == "fp_ollama" for r in run.records):
        return "ollama"
    return None


def behind_gateway(run, target, points=()) -> bool:
    return bool(target.route != "direct" or target.gateway is not None
                or any(t.parent == target.name for t in run.config.targets)
                or any((p.get("delivery_evidence") or {}).get("backend_ids", 0) > 1 for p in points))


def remedy_engine(run, target, points=()) -> str | None:
    """The engine to name in advice: only for a direct server Giraffe identified."""
    return None if behind_gateway(run, target, points) else server_engine(run, target)


def engine_subject(engine: str | None) -> str:
    return ENGINE_NAMES.get(engine or "", "the endpoint")


def overlap_evidence(level, peak) -> str:
    """What the streamed answers showed against the requested concurrency."""
    seen = ("no two streamed answers overlapped" if (peak or 0) <= 1
            else f"streamed answers overlapped at most {peak} at a time")
    return f"Giraffe kept up to {level} requests open at once, but {seen}"


def delivery_phrase(cause, peak, subject="the endpoint") -> str:
    """The one wording for a queueing server: load verdict, condition rows and baseline comparison."""
    if cause == "serialised" or (peak or 0) <= 1:
        return f"{subject} did not run requests in parallel"
    return f"{subject} ran at most {peak} requests at once"


def parallel_remedy(engine: str | None, level, lower: str = "") -> str:
    """Next step for a server that runs fewer requests at once than requested; neutral for an unknown engine."""
    if engine in PARALLEL_REMEDIES:
        return PARALLEL_REMEDIES[engine].format(level=level)
    if engine:
        return f"Configure {engine_subject(engine)} to run at least {level} requests at once{lower or ','} then rerun."
    return (f"Raise the parallel request limit of the server (or of each replica behind a gateway) "
            f"to at least {level}{lower or ','} then rerun.")


def one_answer_remedy(stream: bool) -> str:
    """Next step when a single scored answer left nothing to overlap; server settings are not the cause."""
    return ("Rerun with at least 2 scored answers"
            + ("." if stream else " and streaming on (stream: true, omit --no-stream)."))


def concurrency_caveat(metrics: dict, stream: bool, engine: str | None = None, *, overlap: dict | None = None) -> dict:
    """Requested overlap that never happened: a separate caveat stating only the evidence.

    Without the load test's queue-wait evidence, serialisation is a likely cause, not a finding.
    ``overlap`` is ``reply_overlap``'s result; its text is quoted when overlap could not be measured.
    """
    level = metrics.get("configured_concurrency")
    if overlap and metrics.get("scored") == 1:
        return {"label": "Concurrency not tested", "text": overlap["text"],
                "next_step": one_answer_remedy(stream)}
    if not stream:
        return {"label": "Concurrency not tested",
                "text": f"Giraffe kept up to {level} requests open at once, but streaming was off, so overlap "
                        "could not be observed; correctness under concurrent load was not tested.",
                "next_step": STREAMING_OFF_REMEDY}
    remedy = parallel_remedy(engine, level)
    step = f"If {engine_subject(engine)} runs requests one at a time, {remedy[0].lower()}{remedy[1:]}"
    if overlap and not overlap["complete"]:
        return {"label": "Concurrency not tested", "text": overlap["text"],
                "next_step": f"If a proxy buffers responses, disable that. {step}"}
    return {"label": "Concurrency not tested",
            "text": f"{overlap_evidence(level, metrics.get('evidenced_overlap'))}, so correctness under "
                    "concurrent load was not tested.",
            "next_step": step}


def caveat_text(caveat: dict | None) -> str:
    """One line for text surfaces (terminal, CI Markdown, JUnit)."""
    if not caveat:
        return ""
    return f"Caveat · {caveat['label']}: {caveat['text']} {caveat.get('next_step', '')}".strip()


def _count(metrics: dict) -> str:
    count = metrics.get("completed") or metrics.get("attempted") or 0
    return f"{count} {'request' if count == 1 else 'requests'}"


def timing_pass(check_id: str, metrics: dict, limits, *, precise: bool = False) -> str:
    """What a timing check measured, against its limit; measured values alone when no limit is set."""
    rows = ([("first answer p95", metrics.get("first_output_p95_ms"), limits.first_output_ms, "ms", False)]
            if check_id == "first_output" else [
            ("completion p95", metrics.get("p95_ms"), limits.latency_ms, "ms", False),
            ("longest stream pause", metrics.get("max_stream_gap_ms"), limits.stream_gap_ms, "ms", False),
            ("slowest generation pace", metrics.get("generation_tokens_per_second_min"),
             limits.min_output_tokens_per_second, "tokens/s", True)])
    def number(value: float) -> str:
        return str(value).removesuffix(".0") if precise else plain_number(value)

    limited = [f"{name} {number(value)} {unit} {'≥' if minimum else '≤'} {number(allowed)} {unit} limit"
               for name, value, allowed, unit, minimum in rows if value is not None and allowed is not None]
    if limited:
        return f"{_cap('; '.join(limited))} ({_count(metrics)})."
    measured = [f"{name} {plain_number(value)} {unit}" for name, value, _, unit, _ in rows if value is not None]
    text = _cap("; ".join(measured)) + f" ({_count(metrics)})" if measured else "Timing observed"
    return text + "; no acceptance limit configured."


_SCENARIO_NAMES = {"initial": "connection", "warm": "warm-up", "generation": "generation",
                   "correctness": "answer-correctness", "json": "JSON", "context": "context"}


def serving_pass(metrics: dict, limits, stream: bool, scenarios: list[str]) -> str:
    """Counted requests are named: Response validity judges every ordinary request other checks sent."""
    evaluated, good = metrics.get("evaluated") or 0, metrics.get("completed") or 0
    rate = metrics.get("error_rate") or 0
    names = list(dict.fromkeys(_SCENARIO_NAMES.get(name.split("_c")[0], name.replace("_", " ")) for name in scenarios))
    which = (" (" + ", ".join(names) + " requests)") if names else ""
    return (f"{good} of {evaluated} responses valid and complete{which}"
            + (" with correct stream termination" if stream else "")
            + f"; error rate {_percent(rate)} (allowed {_percent(limits.max_error_rate)}).")


def recovery_pass(metrics: dict, limits, config) -> str:
    sustained = metrics.get("sustained") or {}
    errors, ratio = metrics.get("sustained_error_rate"), metrics.get("latency_ratio")
    text = (f"{sustained.get('completed', 0)} requests over {config.sustained_seconds:g} s of sustained traffic "
            f"at {config.concurrency} concurrent")
    if errors is not None:
        text += f", {_percent(errors)} errors (allowed {_percent(limits.max_error_rate)})"
    if ratio is not None:
        text += (f"; {(metrics.get('recovery') or {}).get('completed', 0)} light-load requests afterwards took "
                 f"{ratio:.1f}× the baseline median latency" + (
                     f" (limit {limits.recovery_max_ratio:g}×)" if limits.recovery_max_ratio is not None else
                     " (no ratio limit configured)"))
    return text + "."


def cancellation_pass(metrics: dict, server_stopped: dict) -> str:
    """What the cancellation check measured; the last clause is the server-stop result and its reason."""
    caps = metrics.get("output_cap_token_evidence") or []
    # Reported usage is a count; without it only a lower bound (tokens seen in the stream) is known.
    used = [row["usage"] for row in caps if row.get("usage") is not None]
    least = [row["lower_bound"] for row in caps if row.get("usage") is None and row.get("lower_bound") is not None]
    cap = max((row.get("requested_max_tokens") or 0 for row in caps), default=0)
    parts = [f"{metrics.get('client_disconnect_observed', 0)} of {metrics.get('intentional_cancellations', 0)} "
             "client disconnects observed"]
    if used:
        parts.append(f"{len(used)} output-cap {'request' if len(used) == 1 else 'requests'} used at most "
                     f"{max(used)} of {cap} tokens")
    if least:
        who = (f"{len(least)} more" if used else
               f"{len(least)} output-cap {'request' if len(least) == 1 else 'requests'}")
        parts.append(f"{who} used at least {min(least)} of {cap} tokens (usage not reported)")
    if (metrics.get("stop_enforcement") or {}).get("status") == "pass":
        parts.append("the stop sequence ended the answer")
    delay = metrics.get("followup_delay") or {}
    if delay.get("followup_first_output_ms") is not None and delay.get("baseline_first_output_ms") is not None:
        parts.append(f"follow-up first answer {plain_number(delay['followup_first_output_ms'])} ms vs "
                     f"{plain_number(delay['baseline_first_output_ms'])} ms before cancellation "
                     f"(limit {plain_number(delay['threshold_ms'])} ms)")
    parts.append("server released capacity" if server_stopped["status"] == "pass" else
                 f"server-side stop {server_stopped['status']} ({_low(server_stopped['summary'].rstrip('.'))})")
    return _cap("; ".join(parts)) + "."


def load_pass(metrics: dict, criteria) -> str:
    """Worst measured values across passed load conditions, against the configured criteria."""
    groups = [group for point in metrics.get("points", []) for group in point.get("groups", [])]
    if not groups:
        return ""
    def worst(key, low=False):
        values = [group[key] for group in groups if group.get(key) is not None]
        return (min(values) if low else max(values)) if values else None
    parts = []
    for name, key, limit, unit in (("first answer p95", "first_answer_p95_ms", "max_first_answer_ms", "ms"),
                                   ("completion p95", "completion_p95_ms", "max_completion_ms", "ms")):
        value, allowed = worst(key), getattr(criteria, limit, None)
        if value is not None:
            parts.append(f"worst {name} {plain_number(value)} {unit}" + (f" ≤ {plain_number(allowed)} {unit} limit" if allowed else ""))
    if (error := worst("error_percent")) is not None:
        parts.append(f"highest error rate {error:.3g}% (allowed {criteria.max_error_percent:g}%)")
    if (correct := worst("correct_percent", low=True)) is not None:
        parts.append(f"lowest correctness {correct:.3g}% (required {criteria.min_correct_percent:g}%)")
    return f"{_cap('; '.join(parts))} across {len(metrics.get('points', []))} load conditions." if parts else ""


# A warm server's internal error arrives in well under a second. A 5xx after 10 s (Ollama returns 500 ~60 s
# after its runner fails to start; nginx's default upstream read timeout gives 504 at 60 s) or an HTTP 503
# (llama.cpp and HF endpoints answer "Loading model") points to a model still loading. Fixed, not relative to
# the request timeout: the reported 61 s case is far below the 300 s default.
MODEL_LOADING_HINT_MS = 10_000
# Verb-led clauses (lowercase, no trailing period); callers add "then rerun" / "then try again".
FAILURE_ADVICE = {
    "server_error": "check the model server's logs: it returned an internal error",
    "unavailable": "check the model server's logs: it reported itself unavailable",
    "gateway_error": "check that the model server behind the gateway is running, then check its logs and the gateway's upstream timeout",
    "dropped": "check the model server's logs: it closed the connection mid-response",
    "timeout": "check the model server's logs: it did not finish responding within the request timeout",
    "not_found": "check the target URL path and the model name",
    "rate_limited": "verify the endpoint or gateway request quota",
}
LOADING_ADVICE = "the model may still have been loading, so wait until it is ready"
_LOG_CAUSES = ("server_error", "unavailable", "dropped", "timeout")


def access_failure_cause(record) -> str | None:
    """Why the server answered an access request without a usable reply, or None when no status-specific
    advice applies (success, stops, 401/403 and transport failures keep the access wording)."""
    outcome = request_outcome(record)
    if outcome in {"ok", "cancelled", "not_dispatched", "intentional_stop"}:
        return None
    if outcome == "timeout" and record.termination_reason not in REQUEST_TIMEOUT_REASONS:
        return None
    status = record.http_status
    # These rejections are actionable even if reading the error body fails.
    if status == 404:
        return "not_found"
    if status == 429:
        return "rate_limited"
    if outcome == "timeout":
        return "timeout"
    # Without a status no response started (TLS-only server on http://, proxy reset): access wording applies.
    if status is None:
        return None
    if outcome == "failed" and record.exception_class in {
            "ReadError", "RemoteProtocolError", "WriteError", "CloseError"}:
        return "dropped"
    if status in {502, 504}:
        return "gateway_error"
    if status == 503:
        return "unavailable"
    if 500 <= status < 600:
        return "server_error"
    return None


def may_be_loading(record) -> bool:
    cause = access_failure_cause(record)
    slow = record.elapsed_ms >= MODEL_LOADING_HINT_MS
    return (cause == "timeout" and not output_started(record) or cause == "unavailable"
            or cause == "server_error" and slow or cause == "gateway_error" and record.http_status == 504 and slow)


def access_remedy(records) -> str | None:
    """Advice grouped by cause across the access evidence; the caller appends ", then rerun"."""
    causes = {cause for record in records if (cause := access_failure_cause(record))}
    if not causes:
        return None
    logs = next((cause for cause in _LOG_CAUSES if cause in causes), None)
    clauses = [FAILURE_ADVICE[cause] for cause in FAILURE_ADVICE
               if cause in causes and (cause not in _LOG_CAUSES or cause == logs)][:2]
    loading = [record for record in records if may_be_loading(record)]
    if loading:
        clauses.append(LOADING_ADVICE)
        # Only a timeout before any output says the deadline may be shorter than the load.
        if timed_out := next((r for r in loading if access_failure_cause(r) == "timeout"), None):
            clauses[-1] += f", or raise {setting_label(timeout_setting(timed_out))} if loading takes longer"
    return "; ".join(clauses)
