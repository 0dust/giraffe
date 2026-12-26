"""Bounded observations of explicitly declared LiteLLM admission policies."""
from __future__ import annotations

import asyncio
from bisect import bisect_left, bisect_right
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor, inf

from giraffe import clock
from . import reason_codes as rc, states
from .identities import gateway_identities_only, identity_headers, litellm_key_fingerprint
from .models import CheckResult, RequestSpec
from .probe_questions import probe_messages
from .request_outcome import dispatched_count, preparation_failure_reason, request_outcome


VERSION = 23


def deferred_for_shared_targets(config):
    return (len(config.targets) > 1 and "gateway_policy" in config.checks
            and config.gateway_policy is not None and config.gateway_policy.supported
            and not gateway_identities_only(config.checks))


def credential_issue(settings, target, labels=None):
    """The credential sentence, or None; ``labels`` (a list) receives its verdict reason."""
    # The default selects LiteLLM's native precedence, including its
    # X-LiteLLM-API-Key override. Custom deployments declare their key header.
    labels = [] if labels is None else labels
    try:
        fingerprints = [litellm_key_fingerprint(identity_headers(target, user.identity),
                                                auth_header=settings.custom_key_header)
                        for user in settings.users]
    except ValueError:
        fingerprints = []
    if not fingerprints or not all(fingerprints):
        labels.append(rc.reason("identity_credentials_unavailable"))
        return "Required policy identity credentials are unavailable."
    if len(set(fingerprints)) != len(fingerprints):
        labels.append(rc.reason("credentials_not_distinct"))
        return "Distinct authenticated test credentials could not be established locally."
    return None


async def execute(run, target, client):
    with run.inline_gateway_limit_phase():
        await _execute(run, target, client)


async def _execute(run, target, client):
    settings = run.config.gateway_policy
    if settings is None:
        return
    start = clock.monotonic()
    end = min(start + settings.duration_seconds, run.deadline)
    observation = {"version": VERSION, "settings": settings.model_dump(mode="json"),
        "start_ms": (start-run.start)*1000, "end_ms": (end-run.start)*1000,
        "complete": False, "stop_reason": None, "offered": {user.identity: 0 for user in settings.users}}
    observation["isolated_run"] = (set(run.config.checks) == {"gateway_policy"}
                                   and len(run.config.targets) == 1 and run.config.restart_target is None)
    run.observations[target.name]["gateway_policy"] = observation
    if not settings.supported:
        observation["stop_reason"] = "Selected gateway capability is unsupported."
        return
    run.plan_condition(target.name, "gateway_policy", {},
                       planned=sum(user.requests for user in settings.users))

    labels = []
    reason = credential_issue(settings, target, labels)
    if reason:
        observation.update(credential_issue=True, stop_reason=reason, end_ms=observation["start_ms"])
        run.gateway_policy_reasons[target.name] = labels
        run.finish_condition(target.name, "gateway_policy", reason=reason)
        return
    observation["identities_distinct"] = True
    if (not gateway_identities_only(run.config.checks) and run.remaining(target.name) == 0
            and run.stop_reason(target.name) in (None, states.STOP_REQUEST_BUDGET)):
        # A completed shared workload can legitimately use the entire quota.
        # An unsent optional probe does not interrupt that workload.
        run.mark_request_limit(gateway_probe=True)
        reason = "The request limit left no slots for the configured gateway policy probes."
        observation.update(budget_limited=True, stop_reason=reason, end_ms=observation["start_ms"])
        run.gateway_policy_reasons[target.name] = [rc.reason("budget_limited")]
        run.finish_condition(target.name, "gateway_policy", reason=reason)
        return

    async def user_loop(user):
        for sequence in range(user.requests):
            if clock.monotonic() >= end or not run.allowed(target.name, gateway_probe=True):
                return
            ready_ms = (clock.monotonic()-run.start)*1000
            spec = RequestSpec(fixture_id="gateway-policy-v1", scenario="gateway_policy",
                check_ids=["gateway_policy"], identity=user.identity,
                messages=probe_messages("gateway-policy-v1"), stream=False,
                max_tokens=settings.max_output_tokens,
                options={"temperature": 0, "cache": {"no-cache": True, "no-store": True}},
                workload={"user_id": user.identity, "request_sequence": sequence+1,
                          "ready_ms": ready_ms, "declared_priority": user.priority})

            def dispatched():
                observation["offered"][user.identity] += 1

            record = await run.request(target, client, spec, admission_deadline=end,
                                       prepared_admission=True, on_start=dispatched)
            if record is None:
                return
            if sequence+1 < user.requests:
                await asyncio.sleep(min(settings.interval_seconds, max(0, end-clock.monotonic())))

    tasks = [asyncio.create_task(user_loop(user)) for user in settings.users]
    try:
        async with asyncio.timeout_at(end):
            await asyncio.gather(*tasks)
        observation["complete"] = all(observation["offered"][u.identity] == u.requests for u in settings.users)
    except TimeoutError:
        observation["stop_reason"] = "Policy traffic duration reached."
    except BaseException:
        observation["stop_reason"] = "Policy traffic interrupted."
        raise
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        finished = clock.monotonic()
        if finished >= end:
            observation["complete"] = False
            observation["stop_reason"] = observation["stop_reason"] or "Policy traffic duration reached."
        observation["end_ms"] = min((finished-run.start)*1000, observation["end_ms"])
        if not observation["complete"]:
            reason = observation["stop_reason"] or run.stop_reason(target.name)
            if reason in (None, states.STOP_REQUEST_BUDGET) and run.remaining(target.name) == 0:
                observation["budget_limited"] = True
                run.gateway_policy_reasons[target.name] = [rc.reason("budget_limited")]
                reason = reason or "The target request limit interrupted the configured gateway policy probes."
            observation["stop_reason"] = reason
            run.mark_unfinished(target.name, ["gateway_policy"])
        run.finish_condition(target.name, "gateway_policy", reason=observation["stop_reason"])


def _completed_before_dispatch(admissions, record, *, after_ms=None):
    if record.dispatch_ms is None:
        return 0
    return sum(other is not record and other.completed_ms is not None and other.completed_ms < record.dispatch_ms
               and (after_ms is None or other.dispatch_ms is not None and after_ms < other.dispatch_ms)
               for other in admissions)


def _least_reported_count(reported, limit, minimum, maximum):
    # Match LiteLLM's float percent formatting without scanning a whole TPM cap.
    candidates = range(minimum, maximum + 1)
    for printed in reported:
        precision = f".{-printed.as_tuple().exponent}%"

        def rounded(count):
            return Decimal(format(count / limit, precision)[:-1])

        first = bisect_left(candidates, printed, key=rounded)
        last = bisect_right(candidates, printed, lo=first, key=rounded)
        candidates = candidates[first:last]
        if not candidates:
            return None
    return candidates[0] if candidates else None


def _scoped_limit_conflicts(record, expected):
    evidence = record.gateway_evidence
    return evidence is not None and any(
        scope in expected and (value is None or value != expected[scope])
        for scope, value in evidence._scoped_limits.items()
    )


def _proven_admission(record):
    return (request_outcome(record) == "ok"
            and record.http_status is not None and 200 <= record.http_status < 300)


def summarize(settings, observation, records, why=None, stop=(), stopped_by="none", restart=()):
    """The policy evidence summary. ``why`` (a list) receives the verdict reasons in sentence order;
    ``stop`` is the label of the stop sentence (credential issue or request limit), ``stopped_by`` the
    latched stop kind and ``restart`` the reasons of a failed restart, which skipped the traffic."""
    users = []
    for user in settings.users if settings else []:
        own = [record for record in records if record.identity == user.identity]
        completed = [record for record in own if request_outcome(record) == "ok"]
        # Cancellation is a lifecycle interruption count; 429s are policy evidence.
        users.append({"identity": user.identity, "declared_rpm": user.rpm, "priority": user.priority,
            "planned": user.requests, "dispatched": dispatched_count(own), "completed": len(completed),
            "admitted": sum(_proven_admission(record) for record in completed),
            "rejected": sum(record.http_status == 429 for record in own),
            "other_failures": sum(request_outcome(record) in states.REQUEST_OUTCOME_ERRORS and record.http_status != 429 for record in own),
            "cancelled": sum(record.status == "cancelled" for record in own),
            "input_tokens": [record.input_tokens for record in completed],
            "output_tokens": [record.output_tokens for record in completed],
            "completion_tokens": [record.completion_tokens for record in completed],
            "reasoning_tokens": [record.reasoning_tokens for record in completed],
            "request_ids": [record.id for record in own],
            "evidence": [{"request_id": record.id, "http_status": record.http_status,
                          "policy": record.gateway_evidence.model_dump(mode="json") if record.gateway_evidence else None}
                         for record in own]})
    summary = {"version": VERSION, "settings": settings.model_dump(mode="json") if settings else {}, "users": users,
        "start_ms": observation.get("start_ms"), "end_ms": observation.get("end_ms"),
        "complete": observation.get("complete", False), "stop_reason": observation.get("stop_reason"),
        "identities_distinct": observation.get("identities_distinct", False),
        "qualification": states.GATEWAY_POLICY_UNVERIFIED, "status": "inconclusive", "reasons": [],
        "peer_continuation": False, "overlap_observed": False, "comparable_actual_work": False,
        "response_cache_hit_reported": False,
        "interpretation": "Observed admission under declared policy and window assumptions; no queue-order, latency-causality or production-wide guarantee."}

    def outcome(qualification, reason, status="inconclusive", label=()):
        # ``label``: the branch's reasons, written with its sentence; the excluded sentences carry theirs.
        preparation_reason = preparation_failure_reason(records)
        budget_reason = ("Some responses exhausted Giraffe's output budget before an answer; policy evidence is incomplete."
                         if any(request_outcome(record) == "budget_exhausted" for record in records) else None)
        excluded_reasons = [text for text in (preparation_reason if status in {"pass", "inconclusive"} else None, budget_reason) if text]
        excluded_why = [item for text, item in (
            (preparation_reason if status in {"pass", "inconclusive"} else None, rc.reason("not_dispatched")),
            (budget_reason, rc.reason("reasoning_budget_exhausted"))) if text]
        if status == "pass" and excluded_reasons:
            qualification, status = states.GATEWAY_POLICY_UNVERIFIED, "inconclusive"
            reason = None
        states.check_gateway_policy_outcome(qualification, status)
        summary.update(qualification=qualification, status=status)
        labels = [] if why is None else why
        if status != "fail":
            summary["reasons"].extend(excluded_reasons)
            labels.extend(excluded_why)
        if reason:
            summary["reasons"].append(reason)
            labels.extend(label)
        if status == "fail":
            # A fail excludes only the budget sentence; its label follows the leading one, in sentence order.
            summary["reasons"].extend(excluded_reasons)
            labels.extend(excluded_why)
        return summary

    if settings is None:
        return outcome(states.GATEWAY_POLICY_UNAVAILABLE, "Gateway policy is not configured; declare identities, policy and offered work.",
                       label=[rc.reason("gateway_not_configured")])
    if not settings.supported:
        return outcome(states.GATEWAY_POLICY_UNAVAILABLE, "Selected gateway capability is unsupported.",
                       label=[rc.reason("gateway_capability_unsupported")])
    if observation.get("execution_error"):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, observation["execution_error"], label=[rc.reason("internal_error")])
    if observation.get("credential_issue") or (observation.get("budget_limited") and not records):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, observation["stop_reason"], label=stop)
    cached = {record.id for record in records
              if record.gateway_evidence and record.gateway_evidence._response_cache_hit_reported}
    summary["response_cache_hit_reported"] = bool(cached)
    if settings.capability == "priority_rpm" and any(user.priority == "default_pool" for user in settings.users):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "LiteLLM reserves default_pool for unreserved traffic. Use distinct named reservations.",
                       label=[rc.reason("priority_default_pool_declared"), *restart])
    if not records:
        return outcome(states.GATEWAY_POLICY_UNEXERCISED, "No policy traffic was dispatched.",
                       label=restart or [rc.reason("gateway_not_exercised", stopped_by=stopped_by)])
    start, end = summary["start_ms"], summary["end_ms"]
    # Completion bounds when the gateway might have admitted a request. A
    # client dispatch alone cannot place that admission inside this window.
    window_records = [record for record in records if start is not None and end is not None
                      and record.dispatch_ms is not None and record.completed_ms is not None
                      and start <= record.dispatch_ms <= record.completed_ms <= end]
    incomplete_window = len(window_records) != len(records)
    if incomplete_window:
        summary["complete"] = False
    if any(record.id in cached for record in window_records):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Gateway reported a cached completion, so this policy probe could not verify fresh work.",
                       label=[rc.reason("gateway_cache_hit_reported",
                                        cached_requests=sum(record.id in cached for record in window_records))])
    affected = [record for record in window_records if record.identity == settings.affected_identity]
    admissions = [record for record in window_records if _proven_admission(record)]
    affected_admissions = [record for record in admissions if record.identity == settings.affected_identity]
    peer_admissions = [record for record in admissions if record.identity != settings.affected_identity]
    declared = next(user for user in settings.users if user.identity == settings.affected_identity)
    rejection_kind = "key_rpm" if settings.capability == "key_rpm" else "priority_pool"
    affected_rejections = [record for record in affected if record.http_status == 429]
    recognized = [record for record in affected_rejections if record.gateway_evidence
                  and record.gateway_evidence.policy_rejection == rejection_kind
                  and record.gateway_evidence.rate_limit_unit == "requests"]
    for rejection in recognized:
        summary["peer_continuation"] = all(any(record.identity == user.identity
            and record.dispatch_ms > rejection.completed_ms
            for record in peer_admissions) for user in settings.users if user.identity != settings.affected_identity)
        if summary["peer_continuation"]:
            break
    summary["overlap_observed"] = any(max(a.dispatch_ms, b.dispatch_ms) < min(a.completed_ms, b.completed_ms)
        for a in affected_admissions for b in peer_admissions)
    inputs = [record.input_tokens for record in admissions]
    outputs = [record.completion_tokens for record in admissions]
    summary["comparable_actual_work"] = bool({record.identity for record in admissions} == {user.identity for user in settings.users}
        and all(value is not None and value > 0 for value in inputs+outputs)
        and all(record.reasoning_tokens is None or record.reasoning_tokens < record.completion_tokens for record in admissions)
        and len(set(inputs)) == 1 and max(outputs) <= 2*min(outputs))
    if not observation.get("isolated_run"):
        reason, label = ((summary["stop_reason"], stop) if observation.get("budget_limited") else
                         ("Policy qualification requires one target and only policy traffic, with no restart readiness probes.",
                          [rc.reason("policy_run_not_isolated")]))
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, reason, label=label)
    if settings.window_state == "unknown" or not settings.gateway_version:
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Gateway version or isolated fresh single-target policy window is unknown.",
                       label=[rc.reason("policy_window_not_established", window_state=settings.window_state,
                                        gateway_version_missing=not settings.gateway_version)])
    if settings.window_state != "isolated_fresh_single_counter":
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Policy qualification requires an operator-confirmed authoritative limiter counter.",
                       label=[rc.reason("operator_confirmation_missing", confirmation="limiter_counter")])
    if not observation.get("identities_distinct"):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Distinct authenticated test credentials could not be established locally.",
                       label=[rc.reason("credentials_not_distinct")])
    cutoff_reason = "Policy request timing could not be established within the observation window."
    if not recognized:
        if incomplete_window:
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, cutoff_reason, label=[rc.reason(
                "policy_timing_unavailable", records_outside_window=len(records) - len(window_records))])
        if affected_rejections:
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Rejection does not identify the declared gateway policy.",
                           label=[rc.reason("rejection_not_attributed_to_policy",
                                            unattributed=len(affected_rejections), some_attributed=False)])
        return outcome(states.GATEWAY_POLICY_UNEXERCISED, "No attributed policy rejection was observed within offered work.",
                       label=[rc.reason("no_policy_rejection_observed")])
    windows = [record.gateway_evidence.retry_after_seconds for record in recognized]
    # LiteLLM v3 reports the configured window and truncates bucket start
    # timestamps to whole seconds. A fresh bucket can reset almost 1s early.
    if (any(window is None or window <= 1 for window in windows) or len(set(windows)) != 1
            or start is None or end is None or end < start or end - start >= (windows[0] - 1)*1000):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Cannot establish a single policy window from Retry-After and the observation duration.",
                       label=[rc.reason("policy_window_not_established")])
    summary["effective_window_seconds"] = windows[0]
    allowance = declared.rpm
    if settings.capability == "priority_rpm":
        if not settings.named_reservations_confirmed:
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Operator confirmation of distinct configured named reservations is required.",
                           label=[rc.reason("operator_confirmation_missing", confirmation="named_reservations")])
        if settings.saturation_cache_seconds != 0:
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Cached saturation can differ between gateway nodes; this check requires zero cache delay.",
                           label=[rc.reason("saturation_cache_nonzero",
                                            saturation_cache_seconds=settings.saturation_cache_seconds)])
        evidence = [record.gateway_evidence for record in recognized]
        if any(item.model_rpm != settings.model_rpm or item.priority_matches is not True for item in evidence):
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Priority tier or model RPM evidence does not match the declaration.",
                           label=[rc.reason("declared_limits_contradicted", limit="priority_tier_rpm")])
        tpm_configs = {(item._model_tpm, item._model_tpm_unconfigured) for item in evidence}
        if len(tpm_configs) != 1:
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Model TPM configuration differs between rejections in the isolated window.",
                           label=[rc.reason("declared_limits_contradicted", limit="model_tpm")])
        model_tpm, rpm_only_saturation = tpm_configs.pop()
        model_limits = {"model_rpm": settings.model_rpm, "model_tpm": model_tpm}
        if any(_scoped_limit_conflicts(record, model_limits) for record in [*admissions, *recognized]):
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Scoped model RPM or TPM headers contradict the policy rejection evidence.",
                           label=[rc.reason("declared_limits_contradicted", limit="scoped_model_limits")])
        if any(_scoped_limit_conflicts(record, {"priority_rpm": declared.rpm}) for record in recognized):
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Scoped priority RPM headers contradict the declared reservation.",
                           label=[rc.reason("declared_limits_contradicted", limit="scoped_priority_rpm",
                                            declared_rpm=declared.rpm)])
        if not summary["overlap_observed"] or not summary["comparable_actual_work"]:
            # Both can be missing: the first operand of the condition names the param.
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Comparable actual token work and overlapping requests are required for priority observations.",
                           label=[rc.reason("priority_evidence_incomplete", missing="overlap"
                                            if not summary["overlap_observed"] else "comparable_work")])
        if any(record.gateway_evidence is None or record.gateway_evidence.priority_matches is not True for record in admissions):
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Successful responses do not confirm each declared priority tier.",
                           label=[rc.reason("priority_evidence_incomplete", missing="tier_confirmation")])
        groups = {record.gateway_evidence._priority_model_group if record.gateway_evidence else None
                  for record in [*recognized, *admissions]}
        if len(groups) != 1 or None in groups:
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "A common resolved model pool is not established by the priority evidence.",
                           label=[rc.reason("priority_evidence_incomplete", missing="model_pool")])
        reservations = {user.identity: user.rpm for user in settings.users}
        if any(record.gateway_evidence.limiter_version != "v3"
               or record.gateway_evidence.priority_request_limit != reservations[record.identity]
               for record in admissions):
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Scoped v3 priority RPM limits are missing or differ from the declared reservations.",
                           label=[rc.reason("declared_limits_contradicted", limit="priority_limits_v3")])
        # The last borrowed request crosses the same ratio threshold as LiteLLM.
        crossing = bisect_left(range(settings.model_rpm + 1), settings.saturation_threshold,
                               key=lambda count: count / settings.model_rpm)
        threshold_percent = Decimal(str(settings.saturation_threshold)) * 100
        strict_evidence_missing = "Strict-mode evidence does not establish the declared saturation threshold."
        rejected_ids = {record.id for record in recognized}
        earlier_readings = []
        ordered_rejections = sorted(recognized, key=lambda record: record.completed_ms if record.completed_ms is not None else inf)
        for rejection in ordered_rejections:
            bounds = rejection.gateway_evidence._saturation_bounds
            if bounds is None or bounds[1] < threshold_percent:
                return outcome(states.GATEWAY_POLICY_UNVERIFIED, strict_evidence_missing, label=[rc.reason(
                    "saturation_not_established", cause="strict_bounds",
                    saturation_threshold=settings.saturation_threshold)])
            completed = _completed_before_dispatch(admissions, rejection)
            if completed * 100 > bounds[1] * settings.model_rpm:
                return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Reported saturation contradicts completed admissions in the isolated window.",
                               label=[rc.reason("saturation_evidence_contradictory", contradiction="admissions")])
            # Both counters are nondecreasing in this window. Count only
            # admissions whose entire request fell between two known readings.
            preceding = [reading for reading in earlier_readings
                         if rejection.dispatch_ms is not None and reading[0] < rejection.dispatch_ms]
            prior_rpm_floor = max((count + _completed_before_dispatch(admissions, rejection, after_ms=finished)
                                   for finished, count, _ in preceding), default=0)
            minimum_rpm = max(completed, prior_rpm_floor)
            minimum_saturation = max(Fraction(bounds[0]), Fraction(minimum_rpm * 100, settings.model_rpm),
                                     max((saturation for _, _, saturation in preceding), default=0))
            if minimum_saturation > bounds[1]:
                return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Reported saturation contradicts earlier limiter evidence in the isolated window.",
                               label=[rc.reason("saturation_evidence_contradictory", contradiction="earlier_evidence")])
            reported = rejection.gateway_evidence._reported_saturation
            # A recognized priority rejection changes neither counter. Other
            # failures may have been charged before the gateway replied.
            possible = sum(request_outcome(record) != "not_dispatched" and record.id not in rejected_ids and (
                record.dispatch_ms is None or rejection.completed_ms is None
                or record.dispatch_ms <= rejection.completed_ms
            ) for record in records)
            minimum_count = ceil(minimum_saturation * settings.model_rpm / 100)
            maximum_count = min(possible, floor(bounds[1] * settings.model_rpm / 100))
            least_matching_rpm = _least_reported_count(reported, settings.model_rpm, minimum_count, maximum_count)
            if least_matching_rpm is None:
                return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Reported saturation cannot match any possible model RPM count in the isolated window.",
                               label=[rc.reason("saturation_evidence_contradictory", contradiction="infeasible_count")])
            # LiteLLM reports the larger of the RPM and TPM ratios. If TPM
            # could produce that number, the printed value cannot prove the
            # RPM counter crossed the threshold. Use observed admissions.
            rpm_reading = (rpm_only_saturation or model_tpm is not None
                           and _least_reported_count(reported, model_tpm, 0, model_tpm) is None)
            if rpm_reading:
                if least_matching_rpm < crossing:
                    return outcome(states.GATEWAY_POLICY_UNVERIFIED, strict_evidence_missing, label=[rc.reason(
                        "saturation_not_established", cause="below_crossing",
                        saturation_threshold=settings.saturation_threshold)])
                minimum_rpm = least_matching_rpm
                minimum_saturation = Fraction(least_matching_rpm * 100, settings.model_rpm)
            elif minimum_rpm < crossing:
                return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Reported saturation may reflect TPM, and observed RPM admissions do not establish strict mode.",
                               label=[rc.reason("model_tpm_confounds_rpm", context="saturation")])
            if rejection.completed_ms is not None:
                earlier_readings.append((rejection.completed_ms, minimum_rpm, minimum_saturation))
        if len(admissions) > settings.model_rpm:
            return outcome(states.GATEWAY_POLICY_OBSERVED_FAILURE, "Total admitted requests exceeded the declared model RPM in the isolated window.", "fail",
                           label=[rc.reason("policy_limit_exceeded", limit="model_rpm", admitted=len(admissions),
                                            allowance=settings.model_rpm)])
        allowance = max(allowance, crossing)
    elif (any(record.gateway_evidence.request_limit != declared.rpm or record.gateway_evidence.request_remaining != 0
              for record in recognized)
          or any(_scoped_limit_conflicts(record, {"api_key_rpm": declared.rpm})
                 for record in [*affected_admissions, *recognized])):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Gateway key limit differs from the declared RPM.",
                       label=[rc.reason("declared_limits_contradicted", limit="key_rpm", declared_rpm=declared.rpm)])
    admitted = len(affected_admissions)
    if admitted > allowance:
        return outcome(states.GATEWAY_POLICY_OBSERVED_FAILURE, "Admitted requests exceeded the declared RPM allowance in the isolated window.", "fail",
                       label=[rc.reason("policy_limit_exceeded", limit="rpm_allowance", admitted=admitted,
                                        allowance=allowance)])
    first_rejection = min((record.completed_ms for record in recognized if record.completed_ms is not None), default=None)
    if first_rejection is None:
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Attributed rejection timing is unavailable.",
                       label=[rc.reason("policy_timing_unavailable")])
    if settings.capability == "priority_rpm" and any(
        record.dispatch_ms is not None and record.dispatch_ms > first_rejection
        and record.completed_ms is not None and record.completed_ms <= observation.get("end_ms", 0)
        for record in affected_admissions
    ):
        return outcome(states.GATEWAY_POLICY_OBSERVED_FAILURE, "A request dispatched after strict priority pool exhaustion was admitted in the same window.", "fail",
                       label=[rc.reason("policy_limit_exceeded", limit="priority_pool")])
    borrowing_uncertain = False
    if settings.capability == "priority_rpm":
        # Each identity dispatches serially, so only admissions beyond its
        # reservation depend on whether the shared pool had reached saturation.
        for record in affected_admissions[declared.rpm:]:
            if _completed_before_dispatch(admissions, record) >= crossing:
                return outcome(states.GATEWAY_POLICY_OBSERVED_FAILURE, "A request exceeded its reserved RPM after completed admissions reached model saturation.", "fail",
                               label=[rc.reason("policy_limit_exceeded", limit="reserved_rpm")])
            if record.completed_ms is None or sum(
                other is not record and (other.dispatch_ms is None or other.dispatch_ms <= record.completed_ms)
                for other in admissions
            ) >= crossing:
                borrowing_uncertain = True
    prior_admissions = [record for record in affected_admissions
                        if record.completed_ms is not None and record.completed_ms < first_rejection]
    if len(prior_admissions) < declared.rpm:
        # RPM can be charged before a downstream failure; its admission is unknown.
        uncertain_prior = sum(record.identity == settings.affected_identity
                              and request_outcome(record) != "not_dispatched"
                              and record not in prior_admissions and record not in recognized
                              and (record.dispatch_ms is None or record.dispatch_ms < first_rejection)
                              for record in records)
        if len(prior_admissions) + uncertain_prior >= declared.rpm:
            return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Prior requests with unknown admission could have consumed the declared RPM allowance.",
                           label=[rc.reason("prior_admissions_uncertain", prior_admissions=len(prior_admissions),
                                            uncertain_prior=uncertain_prior)])
        return outcome(states.GATEWAY_POLICY_OBSERVED_FAILURE, "Attributed rejection occurred before the declared RPM allowance was served.", "fail",
                       label=[rc.reason("rejected_before_allowance", prior_admissions=len(prior_admissions),
                                        declared_rpm=declared.rpm)])
    if len(recognized) != len(affected_rejections):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Affected identity received 429 responses that do not identify the declared gateway policy.",
                       label=[rc.reason("rejection_not_attributed_to_policy",
                                        unattributed=len(affected_rejections) - len(recognized), some_attributed=True)])
    if incomplete_window:
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, cutoff_reason, label=[rc.reason(
            "policy_timing_unavailable", records_outside_window=len(records) - len(window_records))])
    if not summary["complete"] or any(user["cancelled"] or user["other_failures"] for user in users):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Traffic was interrupted or non-policy failures left incomplete evidence.",
                       label=[rc.reason("traffic_interrupted_or_failed", cancelled=sum(user["cancelled"] for user in users),
                                        other_failures=sum(user["other_failures"] for user in users),
                                        complete=summary["complete"])])
    if settings.capability == "priority_rpm" and admitted > declared.rpm and not rpm_only_saturation:
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Model TPM is configured or unknown, so request counts cannot establish borrowing below saturation.",
                       label=[rc.reason("model_tpm_confounds_rpm", context="borrowing")])
    if borrowing_uncertain:
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Overlapping admissions leave saturation uncertain when a request exceeded its reserved RPM.",
                       label=[rc.reason("saturation_not_established", cause="overlap",
                                        saturation_threshold=settings.saturation_threshold)])
    if not summary["peer_continuation"]:
        return outcome(states.GATEWAY_POLICY_UNEXERCISED, "Peer service after policy rejection was not observed within the same window.",
                       label=[rc.reason("peer_continuation_not_observed")])
    if any(user["rejected"] for user in users if user["identity"] != settings.affected_identity):
        return outcome(states.GATEWAY_POLICY_UNVERIFIED, "Peer rejections prevent establishing continued service within declared limits.",
                       label=[rc.reason("peer_rejected", count=sum(1 for user in users
                                                                   if user["identity"] != settings.affected_identity
                                                                   and user["rejected"]))])
    return outcome(states.GATEWAY_POLICY_OBSERVED, "Attributed policy rejection and continued peer service were observed.", "pass")


def result(run, target):
    observation = run.observations[target.name].get("gateway_policy", {})
    records = [record for record in run.records if record.target == target.name and "gateway_policy" in record.check_ids]
    why = []
    summary = summarize(run.config.gateway_policy, observation, records, why,
                        stop=run.gateway_policy_reasons.get(target.name, []),
                        stopped_by=run.halt_kind(target.name),
                        restart=run.failed_restart_reasons(target.name))
    return CheckResult(id="gateway_policy", title="Gateway quotas & priorities", target=target.name,
        status=summary["status"], summary=" ".join(summary["reasons"]), metrics={"gateway_policy": summary},
        required=summary["qualification"] != states.GATEWAY_POLICY_UNAVAILABLE or run.config.checks == ["gateway_policy"],
        evidence_ids=[record.id for record in records], reasons=why)
