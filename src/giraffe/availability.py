"""Explain missing performance evidence using facts from one request window."""
from __future__ import annotations


from collections import Counter
from dataclasses import dataclass, replace

from .run_evidence import RunEvidence, request_phase_end_ms, run_stop_action
from .scoring_facts import scoring_gap

CAUSES = ("check_not_selected", "data_missing", "too_few_samples", "not_applicable",
          "endpoint_unsupported", "not_configured", "collector_unavailable", "not_observed", "unknown")
ELSEWHERE = {"not_applicable", "check_not_selected"}
NO_ACTION_OK = {"not_applicable", "endpoint_unsupported", "not_observed"}
FORBIDDEN_TEXT = ("No eligible observations in this scope.", "Collect eligible observations for this scope.",
    "Select the corresponding workload or transport to collect this measure.",
    "Enable the corresponding collector and rerun the workload.",
    "No fresh compatible observations or nonzero measurement population.",
    "Collect at least two fresh compatible exporter samples during the workload.")
LIMITS = {"reason": 200, "action": 170}
# Multi-word commands that fixed action texts contain; ``--checks`` commands are recorded as they are built.
# Renderers keep each one whole, so a hint never splits a flag from its value.
ACTION_COMMANDS = ("--retention all", "giraffe run --baseline REPORT")


def window_action(label):
    """The one sentence that sends the user to another Measurement window, by its menu label."""
    return f'Choose "{label}" in the Measurement menu.'


def action_commands(action, issued=()):
    """The commands an action text contains, in reading order."""
    if not action:
        return []
    found = {command for command in (*issued, *ACTION_COMMANDS) if command in action}
    # A command inside a longer recorded command is part of it, not a second one.
    found = {command for command in found if not any(command != other and command in other for other in found)}
    return sorted(found, key=action.index)


@dataclass(frozen=True)
class Explanation:
    cause: str
    reason: str
    action: str | None = None
    detail: str | None = None
    state: str | None = None
    full_reason: str | None = None
    full_action: str | None = None
    # The kind of window ("full" or "stage") that may hold this measure; "full" unless set for the causes in
    # ``ELSEWHERE``. ``explain_window`` names one only when its own summary has the value; ``action`` is the advice when
    # none does, so it never names a window.
    elsewhere: str | None = None


def window_check_ids(window, cohort):
    """Checks owning a window, independent of its completed-reply population."""
    if window.get("check_ids") is not None:
        return frozenset(window["check_ids"])
    ids = {check for record in cohort for check in record.check_ids}
    if any(record.load_point for record in cohort):
        ids.add("load")
    return frozenset(ids)


@dataclass(frozen=True)
class WindowIdentity:
    owned_checks: frozenset[str]
    cohort: list
    dispatched: list


@dataclass
class WindowFacts:
    report: object
    window: dict
    population: list
    good: list
    rate_good: list
    duration: float | None
    cohort: list | None = None
    dispatched: list | None = None
    cache_den: int | None = None
    occupancy_average: float | None = None
    # (measure, owning check, window kind) -> another offered window with a value, else None.
    measured_in: object = None

    def __post_init__(self):
        from .models import CHECK_NAMES
        self.cohort = self.population if self.cohort is None else self.cohort
        self.dispatched = ([r for r in self.cohort if r.dispatch_ms is not None]
                           if self.dispatched is None else self.dispatched)
        self.identity = WindowIdentity(window_check_ids(self.window, self.cohort), self.cohort, self.dispatched)
        self.owned_checks = self.identity.owned_checks
        self.d = len(self.dispatched)
        self.config = self.report.manifest.get("config", {})
        target = self.window.get("target") or (self.cohort[0].target if self.cohort else None)
        self.evidence = RunEvidence.from_report(self.report, target, self.good)
        self.run_stop, self.scoring = self.evidence.stop, self.evidence.scoring
        self.judging_stop = self.evidence.judging_stop
        # A cohort identifies workload ownership, never interruption of a stage.
        # Only this window's dispatches/completions can establish that it stopped.
        interrupted = any(r.missing_reasons.get("outcome") == "cancelled_by_stop" for r in self.population)
        start = self.window.get("start_ms")
        stop_ms = request_phase_end_ms(self.report, target) if self.run_stop and not self.d else None
        unreached = (not self.population and not self.d
                     and (start is None or (stop_ms is not None and stop_ms <= start)))
        self.stop_affected = bool(self.run_stop and (interrupted or unreached))
        selection = self.report.manifest.get("effective_checks") or self.config.get("checks") or ()
        self.selected = tuple(dict.fromkeys(selection))
        self.run_checks = {check for r in self.report.requests for check in r.check_ids}
        if any(r.load_point for r in self.report.requests):
            self.run_checks.add("load")
        # Keep the authoritative selection, then recover omitted selection metadata
        # from recorded checks. All hints use the same canonical, ordered list.
        recorded = (check for r in self.report.requests for check in r.check_ids)
        self.hint_checks = tuple(dict.fromkeys((*(c for c in self.selected if c in CHECK_NAMES),
                                               *(c for c in recorded if c in CHECK_NAMES),
                                               *(("load",) if "load" in self.run_checks else ()))))
        self.configured_stream = self.config.get("stream", True)
        design_checks = {"gateway_access", "gateway_policy"}
        self.nonstreaming_by_design = tuple(bool(design_checks.intersection(r.check_ids)) or
                                           r.scenario in {"judging", "preflight"} for r in self.cohort)
        self.answer_scored = any(r.score is not None for r in self.good)
        self.load_window = self.owns("load")
        load = self.config.get("load_test") or {}
        self.patterns = {pattern for r in self.cohort
                         if (pattern := (r.load_point or {}).get("pattern") or r.workload.get("pattern"))}
        observation = self.report.observations.get("targets", {}).get(self.window.get("target") or
                      (self.cohort[0].target if self.cohort else None), {})
        transitions = [row for i, row in enumerate(observation.get("schedule_transitions", []))
                       if i in self.window.get("schedule_indices", []) and row.get("kind") != "drain"]
        transition_patterns = {row.get("pattern") or ("concurrent" if row.get("intended_concurrency") is not None else "constant")
                               for row in transitions}
        if self.window.get("kind") == "stage" and transition_patterns:
            self.patterns = transition_patterns
        elif not self.patterns:
            self.patterns.update(transition_patterns)
        if not self.patterns:
            self.patterns = {name for name, pattern in load.get("patterns", {}).items()
                             if isinstance(pattern, dict) and pattern.get("enabled")}
        arrival_patterns = {"constant", "poisson", "bursts", "steady_with_bursts"}
        self.arrival_pattern = bool(self.patterns.intersection(arrival_patterns))
        points = [r.load_point for r in self.cohort if r.load_point]
        self.bursts_only = "bursts" in self.patterns and self.patterns <= {"bursts", "concurrent"}
        arrivals = [point for point in points if point.get("pattern") != "concurrent"]
        self.all_bursty = bool(arrivals) and all(point.get("bursts") or point.get("pattern") == "bursts" for point in arrivals)
        self.held_concurrency = self.load_window and bool(self.patterns) and self.patterns <= {"concurrent", "interference"}
        criteria = load.get("pass_criteria", {})
        self.latency_limits = any(criteria.get(key) is not None for key in ("max_first_answer_ms", "max_completion_ms"))
        interference = load.get("workloads", {}).get("interference", {})
        self.interference_enabled = (
            interference.get("enabled", False)
            or any(point.get("type") == "interference" or point.get("pattern") == "interference" for point in points)
        )
        self.interference_mode = next((point["interference_mode"] for point in points if point.get("interference_mode")),
                                      interference.get("mode"))

    @property
    def n(self):
        return len(self.population)

    def owns(self, check):
        return check in self.owned_checks

    def ran(self, check):
        return check in self.selected or self.owns(check) or check in self.run_checks

    def checks_flag(self, add):
        command = "--checks " + ",".join(dict.fromkeys((*self.hint_checks, add)))
        self.__dict__.setdefault("issued_commands", set()).add(command)
        return command

    def add_check(self, check):
        suffix = "" if self.hint_checks else " (added to your selected checks)"
        return self.checks_flag(check) + suffix


def applicability(check, f):
    if check:
        from .models import CHECK_NAMES
        name = CHECK_NAMES[check]
        if not f.ran(check):
            return Explanation("check_not_selected", f"{name} was not selected, and this window's workload does not record this measure.",
                               f"Add it: {f.add_check(check)}.")
        if not f.owns(check):
            return Explanation("not_applicable", f"This window measures {f.window.get('workload_label', 'another workload')}, which is not part of {name}, so this measure does not apply.",
                               f"Open the {name} results.")
    return None


def no_arrivals(key, reason):
    """States what Load test needs for the measure; other checks may record it too, and then their window is named.
    Whether other settings then validate, send requests or pass is not known here."""
    steady = "Constant arrivals (load_test.patterns.constant.enabled) or Poisson arrivals"
    needs = {"offered_rate": steady, "highest_acceptable_rate": steady + " without Bursts,"}.get(
        key, "Constant arrivals (load_test.patterns.constant.enabled), Poisson arrivals or Bursts")
    return Explanation("not_applicable", reason, f"Load test records this only with {needs} and never for interference.")


# The client and scheduler choose these codes. Never inspect reply text, probe
# metadata or missing timestamps here to reconstruct their decisions.
LATENCY_ACTION = "Set Maximum completion time per response (ms) (load_test.pass_criteria.max_completion_ms)."
CHECK_OUTCOMES = "Open the request evidence in Outcomes."
SINGLE_READ_ACTION = "Raise the output length. Check for buffering only if long answers still arrive all at once."
REASONS = {
    "prepared_failed": Explanation("data_missing", "Local preparation failed before sending.", "Check the request inputs and retry."),
    "timed_out": Explanation("data_missing", "The request timed out.", "Check the request deadline and endpoint latency."),
    "cancelled_by_stop": Explanation("data_missing", "A run stop cancelled the request.", "Check why the run stopped and rerun."),
    "cancelled": Explanation("data_missing", "The request was cancelled.", CHECK_OUTCOMES),
    "intentional_stop": Explanation("not_applicable", "The workload deliberately stopped the request.", "Use a workload that waits for completion."),
    "client_failed": Explanation("data_missing", "The client failed.", "Check the client error in Outcomes."),
    "http_error_status": Explanation("data_missing", "The HTTP request failed.", "Fix the failing requests shown in Outcomes."),
    "request_failed": Explanation("data_missing", "The request failed.", "Fix the failing requests shown in Outcomes."),
    "invalid_reply": Explanation("data_missing", "The reply was invalid.", "Fix the failing requests shown in Outcomes."),
    "no_answer_text": Explanation("data_missing", "The reply contained no answer text.", "Check the finish reason and the returned answer."),
    "reasoning_budget_exhausted": Explanation("data_missing", "Reasoning exhausted the output cap before the answer.",
                                             "Raise Output cap (--max-output-tokens) so the model can finish reasoning and answer."),
    "tool_only_reply": Explanation("not_applicable", "Tool-call replies had no answer text."),
    "tool_call": Explanation("not_applicable", "Tool-call replies do not establish answer-token pace."),
    "not_streamed": Explanation("not_applicable", "The reply was not streamed.", "Turn streaming on (omit --no-stream)."),
    "no_content_event": Explanation("data_missing", "No qualifying streamed content event was observed.", "Check the streamed content events."),
    "no_reasoning": Explanation("not_applicable", "The reply had no reasoning content.", "No change is needed for replies without reasoning."),
    "reasoning_untimed": Explanation("data_missing", "Reasoning had no timestamp.", "Use a server parser that streams reasoning separately."),
    "single_reasoning_read": Explanation("too_few_samples", "Reasoning arrived in one network read.", "Check the reasoning read count."),
    "read_timestamps_capped": Explanation("data_missing", "The client reached its read timestamp cap.", "Collect a shorter response."),
    "output_events_capped": Explanation("data_missing", "Receipt-event evidence was truncated.", "Collect a shorter response."),
    "short_answer": Explanation("too_few_samples", "The answer had one token or fewer.", "Raise Output cap (--max-output-tokens) or request longer answers."),
    "single_read": Explanation("data_missing", "Only a single network read contained visible answer text, leaving no first-to-last interval.",
                               SINGLE_READ_ACTION),
    "single_arrival": Explanation("data_missing", "Every answer token arrived in one network read, leaving no interval to time.", SINGLE_READ_ACTION),
    "single_answer_read": Explanation("too_few_samples", "Answer text arrived in one network read, leaving no first-to-last interval.",
                                      SINGLE_READ_ACTION),
    "zero_elapsed": Explanation("too_few_samples", "The request had no positive elapsed time.", "Check the recorded client timing interval."),
    "no_timing": Explanation("data_missing", "First/last answer times did not establish a positive interval.", "Check the answer-read timestamps."),
    "no_usage_counts": Explanation("data_missing", "The reply had no token counts for completion (usage.completion_tokens).", "Check for usage.completion_tokens."),
    "no_prompt_tokens": Explanation("data_missing", "The endpoint returned no usage.prompt_tokens.", "Check for usage.prompt_tokens."),
    "no_cached_tokens": Explanation("data_missing", "The reply had no usage.prompt_tokens_details.cached_tokens.",
                                    "Check for usage.prompt_tokens_details.cached_tokens."),
    "no_reasoning_tokens": Explanation("data_missing", "Final usage omitted usage.completion_tokens_details.reasoning_tokens.",
                                       "Use an endpoint that reports usage.completion_tokens_details.reasoning_tokens."),
    "usage_rejected": Explanation("endpoint_unsupported", "The endpoint rejected stream_options.include_usage for token counts (usage.prompt_tokens and usage.completion_tokens).",
                                  "Use an endpoint that supports stream_options.include_usage."),
    "reasoning_unseparated": Explanation("data_missing", "Replies include reasoning without separate reasoning_tokens.",
                                         "Use an endpoint that reports usage.completion_tokens_details.reasoning_tokens."),
    "reasoning_inline": Explanation("data_missing", "Reasoning appeared inline in the answer.", "Use a server reasoning parser that separates reasoning."),
    "final_only_usage": Explanation("data_missing", "The final token total cannot show how many tokens arrived between the first and last parts of the answer.",
                                    "Use streamed logprobs or enable request_options.stream_options.continuous_usage_stats on a compatible server."),
    "unproven_tokens": Explanation("data_missing", "Streamed logprobs did not account for every answer token or match usage.",
                                   "Check logprobs.content on every answer chunk against the usage counts."),
    "no_logprobs_probe": Explanation("data_missing", "No streamed token-evidence probe result was recorded.",
                                     "Check the streamed token and usage support line in the run output."),
    "logprobs_rejected": Explanation("endpoint_unsupported", "The endpoint rejected logprobs.", "Use an endpoint that supports streamed logprobs."),
    "logprobs_not_returned": Explanation("endpoint_unsupported", "The endpoint returned no token boundaries.", "Check streamed logprobs.content."),
    "shape_unverified": Explanation("not_applicable", "Automatic logprobs were omitted for this request shape.", "Run a plain-text Generation check."),
    "disabled_by_request": Explanation("not_configured", "The request disabled logprobs.", "Remove the logprobs override from request_options."),
    "not_scheduled": no_arrivals("scheduled_ms", "This request has no scheduled arrival time."),
    "held_concurrency": no_arrivals("scheduled_ms", "Requests at fixed concurrency have no scheduled arrival time."),
    "journal_not_retained": Explanation("data_missing", "The recovery journal does not retain this run-level observation.",
                                        "Let the workload finish and save the complete report."),
}


def timing_exclusion(code):
    return REASONS[code].reason if code in REASONS else None


# Mirror the populations used by performance._window_summary. Partial responses
# can supply receipt timing. Throughput uses only the window's rate population.
ALL_REQUESTS = {
    "first_useful_output": ("first_output_ms",), "client_ttft": ("first_token_ms",),
    "first_reasoning": ("first_reasoning_ms",), "reasoning_read_gap": ("reasoning_read_gaps_ms",),
    "answer_read_gap": ("read_gaps_ms",), "longest_stream_pause": ("read_gaps_ms",),
    "client_preparation": ("client_preparation_ms",),
    "client_wait": ("scheduled_ms",), "dispatch_delay": ("scheduled_ms", "dispatch_lag_ms"),
    "arrival_first_output": ("scheduled_ms", "arrival_first_output_ms"),
    "arrival_completion": ("scheduled_ms", "arrival_elapsed_ms"),
}
TOTAL_FIELDS = ("input_tokens", "completion_tokens")
RATE_FIELDS = {
    "input_throughput": ("input_tokens",), "completion_throughput": ("completion_tokens",),
    "output_throughput": ("output_tokens",), "output_per_in_flight": ("output_tokens",),
    "total_throughput": TOTAL_FIELDS, "total_per_in_flight": TOTAL_FIELDS,
}
REQUEST_FIELDS = {
    **ALL_REQUESTS, **RATE_FIELDS,
    "response_latency": ("elapsed_ms",), "completion_tail": ("last_output_ms",),
    "answer_streaming": ("answer_streaming_ms",),
    "itl": ("token_timing",), "tpot_direct": ("token_timing",),
    "tpot": ("generation_pace",), "tpot_estimate": ("generation_pace",), "generation_pace": ("generation_pace",),
    "output_rate": ("output_tokens", "elapsed_ms"), "total_tokens": TOTAL_FIELDS,
    "cached_share": ("cached_prompt_tokens", "input_tokens"),
    **{name + suffix: (field,) for name, field in (("input", "input_tokens"), ("completion", "completion_tokens"),
        ("answer", "output_tokens"), ("reasoning", "reasoning_tokens"), ("cached", "cached_prompt_tokens"))
       for suffix in ("_tokens", "_length")},
}


def _recorded_codes(record, fields):
    reasons = record.missing_reasons
    # A paired measurement can lack both fields. Count each distinct reason
    # at most once per request, and use the outcome only as a fallback.
    codes = dict.fromkeys(reasons[field] for field in fields if field in reasons)
    return codes or (reasons.get("outcome"),)


def _measurement_action(code, item, f):
    if not item:
        return CHECK_OUTCOMES
    if code == "no_reasoning":
        return None
    if code == "cancelled_by_stop" and f.run_stop:
        return run_stop_action(f.run_stop[0])
    if code == "short_answer" and not f.ran("generation"):
        return f"Add Generation, which requests a longer answer: {f.add_check('generation')}."
    if code == "not_streamed" and (f.configured_stream or all(f.nonstreaming_by_design)):
        return None
    if code == "shape_unverified":
        return None if f.ran("generation") else f"Run a plain-text Generation check: {f.add_check('generation')}."
    if code == "not_scheduled" and not f.ran("load"):
        return f"For arrival-based timing add Load test with an arrival rate: {f.add_check('load')}."
    return item.action


# These outcomes explain a missing observation without establishing that the
# reply had reasoning. Partial replies with reasoning have field-specific codes.
INTERRUPTIONS = {"prepared_failed", "timed_out", "cancelled_by_stop", "cancelled", "intentional_stop",
                 "client_failed", "request_failed", "http_error_status", "invalid_reply", "no_answer_text"}


def _counted(key, records, fields, f):
    counts = Counter()
    for record in records:
        for code in _recorded_codes(record, fields):
            # A status is evidence only for an HTTP failure recorded at source.
            status = record.http_status if code == "http_error_status" else None
            if type(status) is not int or not 400 <= status <= 599:
                status = None
            counts[code, status] += 1
    reasons, actions = [], []
    ordered = counts.most_common()
    for (code, status), count in ordered:
        item = REASONS.get(code)
        fraction = f"{count}/{len(records)}"
        reason = f"{fraction} — {item.reason}" if item else f"Not recorded for {fraction} requests."
        if status:
            reason = f"{fraction} — The request failed with HTTP {status}."
        if code == "cancelled_by_stop" and f.run_stop:
            reason = f"{f.run_stop[1]} {reason}"
        reasons.append(reason)
        action = _measurement_action(code, item, f)
        if code == "single_answer_read" and (count != len(records) or any(
                "read_timestamps_capped" in r.missing_reasons.values() or r.missing_reasons.get("generation_pace") == "tool_call"
                for r in records)):
            action = "Check the answer-read count."
        if action and action not in actions:
            actions.append(action)

    codes = {code for code, _ in counts}
    if codes == {"no_cached_tokens"} and not f.ran("prefix"):
        actions.append(f"To test prefix caching add Prompt cache evidence: {f.add_check('prefix')}.")
    usage_only = codes <= {"no_usage_counts", "no_prompt_tokens"}
    if usage_only and key in RATE_FIELDS and not f.ran("load"):
        actions.append(f"Separately, to compare rates under traffic add Load test: {f.add_check('load')}.")

    # Keep cards concise, but retain every count, action and complete command.
    reason = " ".join(reasons)
    action = " ".join(actions) or None
    full_reason = full_action = None
    if len(reason) > LIMITS["reason"]:
        full_reason, reason = reason, reasons[0]
    if len(actions) > 1 and len(action) > LIMITS["action"]:
        full_action, action = action, actions[0]

    state = "not_measured" if key in RATE_FIELDS and usage_only else None
    (primary_code, _), _ = ordered[0]
    primary = REASONS.get(primary_code)
    cause = primary.cause if primary else "data_missing"
    if key in {"first_reasoning", "reasoning_read_gap", "reasoning_tokens", "reasoning_length"}:
        # A failed request cannot turn plain replies into missing reasoning
        # evidence. Unknowns and observed reasoning still affect applicability.
        if codes - INTERRUPTIONS == {"no_reasoning"}:
            cause = "not_applicable"
        else:
            causes = {REASONS[c].cause if c in REASONS else "data_missing" for c in codes}
            causes.discard("not_applicable")
            if causes:
                cause = causes.pop() if len(causes) == 1 else "data_missing"
            elif key == "first_reasoning":
                cause = "data_missing"
    return Explanation(cause, reason, action, state=state, full_reason=full_reason, full_action=full_action)


def no_replies(f):
    if not f.n:
        if f.stop_affected:
            return Explanation("too_few_samples", f"{f.run_stop[1]} No request had been sent in this window.",
                               run_stop_action(f.run_stop[0]))
        return Explanation("too_few_samples", "No requests fell in this window.",
                           "Rerun with more requests.")
    if not f.good:
        if any("outcome" in r.missing_reasons for r in f.population):
            return _counted(None, f.population, ("outcome",), f)
        return Explanation("data_missing", "No valid completed replies in this window.", CHECK_OUTCOMES)
    return None


def request_measurement(key, row, f):
    records = f.population if key in ALL_REQUESTS else f.good
    if not records:
        return no_replies(f)
    if key in RATE_FIELDS:
        if not f.duration:
            return request_rate(key, row, f)
        records = f.rate_good
        if not records:
            return Explanation("data_missing", "No valid completion was recorded inside the rate window.",
                               "Check request completion times against the window bounds.")
        if key.endswith("_per_in_flight") and not f.occupancy_average:
            return Explanation("too_few_samples", "This window has no positive average concurrency.",
                               "Check the recorded request lifetimes and window duration.")
    if key == "cached_share" and row["sample_count"] and not f.cache_den:
        return Explanation("too_few_samples", "The matching prompt token counts sum to zero.",
                           "Use a nonempty prompt and check usage.prompt_tokens.")
    return _counted(key, records, REQUEST_FIELDS[key], f)


def request_rate(key, row, f):
    if not f.n:
        return no_replies(f)
    if f.window.get("start_ms") is None or f.window.get("end_ms") is None:
        return Explanation("data_missing", "Request timestamps do not establish the window bounds.",
                           "Check the dispatch and completion timestamps in Outcomes.")
    span = f.window["end_ms"] - f.window["start_ms"]
    action = (f"Add Load test: {f.add_check('load')}. Or raise Maximum requests (--max-requests)."
              if not f.ran("load") else "Raise Maximum requests (--max-requests) or the load duration.")
    return Explanation("too_few_samples", f"This window has {f.d} dispatched request(s) spanning {span:g} ms; a rate needs a window longer than 0 s.", action)


FIXED_CONCURRENCY = "This Load test window holds a fixed concurrency, so requests have no scheduled arrival time."


def goodput(key, row, f):
    reason = row.get("reason") or "No scored and timing-qualified load-point evidence in this scope."
    if "not pooled" in reason:
        return Explanation("not_applicable", reason, "Open the Load test results.", elsewhere="stage")
    if "unscored" in reason or (f.good and not f.answer_scored):
        gap = scoring_gap(f, "load")
        if gap:
            if "No first-answer or completion latency limit" in reason and len(gap.action or "") + len(LATENCY_ACTION) + 1 <= LIMITS["action"]:
                gap = replace(gap, action=(gap.action or "") + " " + LATENCY_ACTION)
            return gap
    if "No first-answer or completion latency limit" in reason:
        return Explanation("not_configured", reason, LATENCY_ACTION)
    return Explanation("data_missing", reason, "Open the load-point results and resolve the recorded timing or observation-coverage gaps.")


def load_owned(key, row, f):
    if key in {"offered_rate", "drops", "highest_acceptable_rate"} and f.held_concurrency:
        return no_arrivals(key, FIXED_CONCURRENCY)
    if key == "highest_acceptable_rate" and (f.bursts_only or f.all_bursty):
        return no_arrivals(key, "Bursts were enabled, so this Load test tried no steady arrival rate without them.")
    if key == "offered_rate" and f.bursts_only:
        return no_arrivals(key, "Bursts do not define a single steady arrival rate for this Load test window.")
    if key == "latency_attainment":
        if not f.latency_limits:
            return Explanation("not_configured", "No first-answer or completion latency limit is configured for this Load test window.", LATENCY_ACTION)
        return Explanation("data_missing", "This Load test window has latency limits but no per-response attainment evidence.",
                           "Open the load-point results and check the response timing qualification.")
    if key in {"decode_interference", "response_interference"}:
        if f.interference_enabled:
            return Explanation("not_applicable", "This window has no matched short/long interference comparison; enabling interference alone does not create a comparison here.",
                               "Open the Load test results.")
        from .load_test import workload_title

        label = workload_title("interference", f.interference_mode)
        return Explanation("not_configured", "Interference is not enabled for this Load test window.",
                           f"Enable {label} (workloads.interference.enabled) in Load test settings.")
    if key == "sampled_concurrency":
        if f.arrival_pattern and "concurrent" not in f.patterns:
            return Explanation("not_applicable", "This Load test window schedules arrivals rather than holding sampled concurrency levels.",
                               "Enable Maintain concurrent requests (load_test.patterns.concurrent.enabled) to test held concurrency.")
        return Explanation("data_missing", "No intended-concurrency transitions were recorded for this Load test window.",
                           "Check the recorded concurrency schedule in the Load test results.")
    if key == "workload_occupancy":
        return Explanation("data_missing", "No reliable per-workload occupancy and share accounting is available for this Load test window.",
                           "Open the load-point results and check workload delivery and occupancy accounting.")
    if key == "highest_acceptable_rate":
        if not f.latency_limits:
            return Explanation("not_configured", "No latency limit is configured to qualify the tested arrival rates.", LATENCY_ACTION)
        if not f.answer_scored:
            gap = scoring_gap(f, "load")
            if gap:
                return gap
        return Explanation("data_missing", "The available evidence does not establish an accepted arrival rate in this window.",
                           "Check the arrival-rate results for delivery gaps and failed acceptance criteria.")
    if key == "drops":
        return Explanation("data_missing", "No reliable scheduled-arrival ledger is available for this Load test window. Local drops cannot be distinguished from unsent work.",
                           "Check the scheduled, dispatched and unsent request totals in the Load test results.")
    return Explanation("data_missing", "No intended arrival-rate transitions were recorded for this Load test window.",
                       "Check the recorded arrival schedule in the Load test results.")


def owner(check):
    def rule(key, row, f):
        from .models import CHECK_NAMES
        name = CHECK_NAMES[check]
        if check == "load":
            return goodput(key, row, f) if key == "goodput" else load_owned(key, row, f)
        if check == "knee":
            return Explanation("too_few_samples", row.get("reason") or "No knee was established within the tested range.",
                               "Review the measured curve and stop reason in Knee discovery.")
        if check in {"correctness", "json", "tools"}:
            gap = scoring_gap(f, check)
            if gap:
                return gap
        return Explanation("data_missing", f"{name} has no {row['label'].lower()} evidence for this window.", f"Open the {name} results, resolve missing evidence, and rerun this workload.")
    rule.owner_check = check
    return rule


def baseline(key, row, f):
    if f.report.baseline is None:
        return Explanation("not_configured", "No baseline attached.", "Compare against a saved report: giraffe run --baseline REPORT (UI: pick a baseline).", state="no_baseline")
    target = f.window.get("target") or (f.cohort[0].target if f.cohort else None)
    entries = [entry for entry in f.report.baseline.get("targets", []) if entry.get("target") == target]
    reasons = [reason for entry in entries for reason in entry.get("reasons", []) if isinstance(reason, str)]
    if reasons:
        return Explanation("data_missing", ("Baseline comparison: " + " ".join(reasons))[:LIMITS["reason"]],
                           "Open the baseline comparison and resolve its recorded compatibility or sample gaps.")
    return Explanation("data_missing", "The baseline has no like-for-like qualified measurement for this workload.", "Rerun the baseline with the same checks and workload.")


def event_loop(key, row, f):
    health = f.report.observations.get("client_timing_health")
    if not health:
        return Explanation("data_missing", "No client scheduling-health samples were recorded in this run.",
                           "Check whether the run completed and saved client timing observations.")
    threshold = health.get("delay_floor_ms")
    text = f"the {threshold:g} ms recording threshold" if isinstance(threshold, (int, float)) else "the recording threshold"
    return Explanation("not_observed", f"No client scheduling delay above {text} was recorded.")


def telemetry(key, row, f):
    # Telemetry owns its copy and normally supplies cause before this pass.
    from . import states
    cause = {"not_collected": "collector_unavailable", "not_supported": "endpoint_unsupported",
             "not_observed": "not_observed", "not_applicable": "not_applicable",
             "insufficient_evidence": "too_few_samples"}.get(row["state"], "data_missing")
    status = row.get("details", {}).get("collection_status") or row["state"]
    if status == states.TELEMETRY_RUN_STOPPED and f.stop_affected:
        return Explanation("collector_unavailable", f.run_stop[1], run_stop_action(f.run_stop[0]))
    actions = {states.TELEMETRY_AUTHENTICATION_DENIED: "Check the exporter credentials (metrics_api_key_env or metrics_headers_env).",
               states.TELEMETRY_ENDPOINT_ABSENT: "Set targets[].metrics_url to the existing exporter route.",
               states.TELEMETRY_RESPONSE_LIMIT: "Reduce the exporter's response size or expose a smaller metrics endpoint."}
    return Explanation(cause, row.get("reason") or f"The exporter returned no {row['label'].lower()} samples.",
                       row.get("action") or (None if cause in NO_ACTION_OK else actions.get(status,
                       "Check the recorded exporter collection status and required metric families.")))


def error_rate(key, row, f):
    reason = "No requests eligible for error accounting fell in this window."
    if f.stop_affected:
        return Explanation("too_few_samples", f"{f.run_stop[1]} {reason}", run_stop_action(f.run_stop[0]))
    return Explanation("too_few_samples", reason,
                       "See Outcomes for how these requests ended." if f.n else "Rerun with more requests.")


def unknown_rule(key, row, f):
    return Explanation("unknown", f"Giraffe recorded no {row['label']} values in this window ({row['sample_count']} of {row['eligible_count']} eligible).",
                       "Open the request evidence for this workload and check whether the endpoint returned the fields this measure reads.")


RULES = {
    "request_throughput": request_rate, "dispatch_rate": request_rate,
    "error_rate": error_rate,
    "peak_concurrency": request_rate, "average_concurrency": request_rate,
    "delayed_intervals": event_loop, "timing_quality": request_rate,
    **dict.fromkeys(REQUEST_FIELDS, request_measurement),
    "configured_ceiling": lambda k, r, f: Explanation("not_configured", "No Simultaneous limit is set; Giraffe applied no cap on in-flight requests.", "Set Simultaneous limit (config key concurrency) to cap parallel requests."),
    "max_event_loop_delay": event_loop,
    "knee": owner("knee"),
    "websocket_rtt": lambda k, r, f: Explanation("not_applicable", "Giraffe sends HTTP/SSE requests; there is no WebSocket round trip."),
    "persistent_user_delivery": lambda k, r, f: Explanation("data_missing", "Not every planned user has a known shared-window output rate.", "Raise Maximum requests so every planned user completes a request in the common window."),
}
for _check, _keys in {"load": ("drops", "offered_rate", "sampled_concurrency", "highest_acceptable_rate", "latency_attainment", "goodput", "workload_occupancy", "decode_interference", "response_interference"),
                      "sessions": ("turn_latency", "turn_generation", "conversation_completion", "user_fairness"),
                      "recovery": ("recovery_ratios",), "cancellation": ("cancel_followup",),
                      "json": ("structured_correctness",), "tools": ("tool_correctness",), "correctness": ("correctness",)}.items():
    for _key in _keys:
        RULES[_key] = owner(_check)
FAMILY_RULES = (("baseline_", baseline), ("spec_decode_", telemetry), ("mtplx_", telemetry),
                ("gpu_", telemetry), ("server_", telemetry), ("host_", telemetry))
for _key in ("kv_cache", "prefix_cache", "prefix_hit_rate", "preemptions", "throttling"):
    RULES[_key] = telemetry


def journal_gap(key, row, owner_check, f):
    missing = f.report.observations.get("missing_reasons") or {}
    if not missing:
        return None
    if key in {"max_event_loop_delay", "delayed_intervals"}:
        observation = "client_timing_health"
    elif row.get("scope") == "server-wide" and row.get("cause") == "collector_unavailable":
        observation = "serving_telemetry"
    elif owner_check == "sessions":
        observation = "session_performance"
    elif owner_check == "load":
        if key in {"offered_rate", "sampled_concurrency"}:
            observation = "schedule_transitions"
        else:
            observation = "load_test"
    else:
        return None
    if missing.get(observation) == "journal_not_retained":
        return REASONS["journal_not_retained"]
    return None


def explain_window(metrics, distributions, facts):
    """Apply shared preconditions, then specific causes; never alter measured rows."""
    common = no_replies(facts)
    availability = ({name: getattr(common, name) for name in ("cause", "reason", "action")}
                    if common else None)
    if common:
        availability.update({k: getattr(common, k) for k in ("full_reason", "full_action") if getattr(common, k)})

    def issued():
        return facts.__dict__.get("issued_commands", ())
    for key, row in metrics.items():
        if row["value"] is not None:
            continue
        rule = RULES.get(key)
        if rule is None:
            rule = next((rule for prefix, rule in FAMILY_RULES if key.startswith(prefix)), unknown_rule)
        check = getattr(rule, "owner_check", None)
        journal = journal_gap(key, row, check, facts)
        if row.get("cause") is None or (journal and row.get("cause") == "collector_unavailable"):
            explanation = applicability(check, facts)
            if not explanation:
                if check in {"correctness", "json", "tools"} and common:
                    explanation = common
                else:
                    explanation = rule(key, row, facts)
                if journal and explanation.cause not in {"not_applicable", "not_configured"}:
                    explanation = journal
            kind = explanation.elsewhere or ("full" if explanation.cause in ELSEWHERE else None)
            if kind and facts.measured_in and (other := facts.measured_in(key, check, kind)):
                explanation = replace(explanation, action=window_action(other["selection_label"]), full_action=None)
                row["action_window"] = other["id"]
                row.pop("full_action", None)
                row.pop("action_commands", None)
            state = explanation.state or {
                "not_applicable": "not_applicable", "endpoint_unsupported": "not_supported",
                "check_not_selected": "not_collected", "collector_unavailable": "not_collected",
                "not_configured": "not_collected", "data_missing": "insufficient_evidence",
                "too_few_samples": "insufficient_evidence", "not_observed": "not_observed",
            }.get(explanation.cause, row["state"])
            row.update(cause=explanation.cause, reason=explanation.reason, action=explanation.action,
                       detail=explanation.detail, state=state)
            for field in ("full_reason", "full_action"):
                if getattr(explanation, field):
                    row[field] = getattr(explanation, field)
            if key == "first_reasoning" and state == "not_applicable" and len(facts.good) < facts.n:
                row["partial"] = True
        action = row.get("full_action") or row.get("action")
        if "action_commands" not in row and (commands := action_commands(action, issued())):
            row["action_commands"] = commands
        if key in distributions and distributions[key]["value"] is None:
            distributions[key].update({field: row[field] for field in
                                       ("cause", "reason", "full_reason", "action", "full_action", "action_commands", "action_window", "detail", "state", "partial") if field in row})
    # Non-streamed rows can share a reason but have different measured alternatives.
    pace = metrics.get("generation_pace")
    if pace and pace["value"] is None and facts.good and all(
            r.missing_reasons.get("generation_pace") == "not_streamed" for r in facts.good):
        actions = Counter(row["action"] for row in metrics.values() if row["value"] is None
                          and all(row.get(field) == pace[field] for field in ("cause", "reason")))
        availability = dict(cause=pace["cause"], reason=pace["reason"], action=actions.most_common(1)[0][0])
    if availability and (commands := action_commands(availability.get("full_action") or availability["action"], issued())):
        availability["action_commands"] = commands

    return availability
