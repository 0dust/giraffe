"""Bounded, read-only LiteLLM spend-log attribution for marked test traffic."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
import uuid

import httpx

from giraffe import clock
from . import reason_codes as rc, states
from .caps import MAX_GATEWAY_USAGE_TOKENS
from .gateway_json import parse_gateway_json
from .identities import (credential_headers, gateway_identities_only, identity_headers,
                         identity_scope, litellm_key_fingerprint)
from .models import CheckResult, RequestSpec
from .probe_questions import probe_messages


CHECK = "gateway_attribution"
COLLECTION_VERSION = 9
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_PAGES = 8
PAGE_SIZE = 128
POLL_FRACTIONS = (0, .425, .85)
_UNSUPPORTED_READER_STATUSES = {404, 405, 501}


def deferred_for_shared_targets(config):
    return (len(config.targets) > 1 and CHECK in config.checks
            and not gateway_identities_only(config.checks))


def reader_preflight_bound(config, *, deferred=False):
    if deferred or (config.max_requests is not None and len(config.checks) > 1):
        return min(config.gateway_attribution.settle_seconds, config.metrics_timeout_seconds)
    return 0


def configured_probe_count(config, target):
    settings, gateway = config.gateway_attribution, target.gateway
    if (CHECK in config.checks and settings and gateway and gateway.profile == "litellm"
            and all(alias in target.test_identities for alias in settings.identities)):
        return settings.samples * len(settings.identities)
    return 0


def _state(state, reason, **details):
    return {"state": state, "reason": reason, "matched_requests": 0,
            "mismatched_requests": 0, "unverified_requests": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "identities": [], **details}


def _number(value):
    return type(value) is int and 0 <= value <= MAX_GATEWAY_USAGE_TOKENS


def _normalize(rows, marker, expected):
    """Normalize transient row evidence; never include it in reports."""
    matched = defaultdict(dict)
    owners = {}
    unrelated = invalid = 0
    for row in rows:
        if not isinstance(row, dict):
            invalid += 1
            continue
        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = parse_gateway_json(metadata)
        tags = metadata.get("spend_logs_metadata") if isinstance(metadata, dict) else None
        same_session = row.get("session_id") == marker
        if not isinstance(tags, dict) or tags.get("giraffe_run") != marker:
            # LiteLLM can share a session ID across child calls. Without a
            # matching request marker, a row in this session is ambiguous.
            if same_session:
                invalid += 1
            else:
                unrelated += 1
            continue
        local_id = tags.get("giraffe_request")
        gateway_id = row.get("request_id")
        if (not isinstance(local_id, str) or local_id not in expected
                or not same_session
                or not isinstance(gateway_id, str) or not 0 < len(gateway_id) <= 256):
            invalid += 1
            continue
        prompt, completion, total = (row.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
        actual_key = row.get("api_key")
        key_valid = (isinstance(actual_key, str) and len(actual_key) == 64
                     and all(char in "0123456789abcdef" for char in actual_key))
        complete = (all(_number(n) for n in (prompt, completion, total))
                    and prompt + completion == total and row.get("status") == "success"
                    and key_valid)
        value = {"complete": complete,
                 "key_hash": actual_key if key_valid else None,
                 "identity_matches": bool(expected[local_id]._gateway_key_hash)
                    and actual_key == expected[local_id]._gateway_key_hash,
                 "prompt_tokens": prompt if _number(prompt) else None,
                 "completion_tokens": completion if _number(completion) else None}
        previous = matched[local_id].get(gateway_id)
        # Repeated pages/scrapes of one row are not additional requests. A row
        # that changes its final usage or owner is unstable evidence.
        if previous is not None and previous != value:
            value["complete"] = False
            invalid += 1
        owner = owners.setdefault(gateway_id, local_id)
        if owner != local_id:
            matched[owner][gateway_id]["complete"] = value["complete"] = False
            invalid += 1
        matched[local_id][gateway_id] = value
    return matched, unrelated, invalid


def _assess(records, matched, planned, *, complete, unstable=False, labels=None):
    """The attribution assessment; ``labels`` (a list) receives the reason of its sentence (none when verified)."""
    labels = [] if labels is None else labels
    identities = {}
    totals = _state(states.GATEWAY_ATTRIBUTION_UNVERIFIED, "Some marked requests lack complete attribution evidence.",
                    planned_requests=planned, observed_requests=len(records))
    for record in records:
        alias = record.identity
        row = identities.setdefault(alias, {"identity": alias, "observed_requests": 0,
            "matched_requests": 0, "mismatched_requests": 0, "unverified_requests": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "request_ids": []})
        row["observed_requests"] += 1
        row["request_ids"].append(record.id)
        observations = list(matched.get(record.id, {}).values())
        good = (complete and not unstable and record.status == "completed" and record.valid
                and (not record.stream or record._gateway_terminal_usage)
                and record._gateway_key_hash and _number(record.input_tokens) and _number(record.completion_tokens)
                and len(observations) == 1 and observations[0]["complete"])
        if not good:
            field = "unverified_requests"
        else:
            observation = observations[0]
            field = "matched_requests" if (observation["identity_matches"]
                and observation["prompt_tokens"] == record.input_tokens
                and observation["completion_tokens"] == record.completion_tokens) else "mismatched_requests"
            if field == "matched_requests":
                for metric in ("prompt_tokens", "completion_tokens"):
                    row[metric] += observation[metric]
                    totals[metric] += observation[metric]
        row[field] += 1
        totals[field] += 1
    totals["identities"] = list(identities.values())
    if totals["mismatched_requests"]:
        totals.update(state=states.GATEWAY_ATTRIBUTION_MISMATCH,
                      reason="Marked requests have different gateway identity or token attribution.")
        labels[:] = [rc.reason("attribution_mismatch", mismatched_requests=totals["mismatched_requests"])]
    elif records and len(records) == planned and totals["matched_requests"] == planned:
        totals.update(state=states.GATEWAY_ATTRIBUTION_VERIFIED,
                      reason="Every marked request matches its gateway identity and final token counts.")
        labels[:] = []
    else:
        labels[:] = [rc.reason("attribution_evidence_incomplete", unverified_requests=totals["unverified_requests"],
                               observed=len(records), planned=planned)]
    return totals


def _reader_interrupted(stop, deadline):
    return stop.is_set() or clock.monotonic() >= deadline


@asynccontextmanager
async def _reader(config, headers, timeout, *, verify, stop, deadline):
    if _reader_interrupted(stop, deadline):
        yield None
        return
    # Share loaded trust material only. The reader has its own auth and pool.
    async with httpx.AsyncClient(headers=headers, verify=verify, proxy=config.proxy,
                                 timeout=timeout, follow_redirects=False) as reader:
        yield reader


@asynccontextmanager
async def _spend_page(client, url, marker, start_date, end_date, page, page_size, *, stop, deadline):
    request = client.build_request("GET", url, headers={"Accept-Encoding": "identity"},
        params={"session_id": marker, "page": page, "page_size": page_size,
                "start_date": start_date, "end_date": end_date})
    # Building a request can cross a deadline before asyncio can deliver cancellation.
    if _reader_interrupted(stop, deadline):
        yield None
        return
    response = await client.send(request, stream=True)
    try:
        yield None if _reader_interrupted(stop, deadline) else response
    finally:
        await response.aclose()


async def _reader_preflight(run, target, headers, bound, verify):
    """Check the evidence endpoint without admitting an inference request."""
    gateway = target.gateway
    now = clock.monotonic()
    stop_reason = run.stop_reason(target.name)
    if stop_reason and stop_reason != states.STOP_REQUEST_BUDGET:
        return None
    timeout = min(bound, (run.deadline - now) / 2)
    if timeout <= 0:
        return None
    deadline = now + timeout
    try:
        marker = "giraffe-" + uuid.uuid4().hex
        current = datetime.now(timezone.utc)
        start_date = current.strftime("%Y-%m-%d %H:%M:%S")
        end_date = (current + timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
        with identity_scope(True):
            async with asyncio.timeout_at(deadline):
                async with _reader(run.config, headers, timeout, verify=verify, stop=run.stop, deadline=deadline) as reader:
                    if reader is None or run.stop_reason(target.name) not in {None, states.STOP_REQUEST_BUDGET}:
                        return None
                    async with _spend_page(reader, gateway.url, marker, start_date, end_date, 1, 1,
                                           stop=run.stop, deadline=deadline) as response:
                        status = response.status_code if response is not None else None
                return None if _reader_interrupted(run.stop, deadline) else status
    except httpx.InvalidURL:
        return "invalid_url"
    except (httpx.HTTPError, OSError, TimeoutError, ValueError):
        return None


async def _pages(client, url, marker, *, start_date, end_date, max_rows, stop, deadline=float("inf")):
    rows = []
    row_ids = set()
    expected_total = None
    page_size = min(PAGE_SIZE, max_rows)
    for page in range(1, MAX_PAGES + 1):
        if _reader_interrupted(stop, deadline):
            return rows, False
        async with _spend_page(client, url, marker, start_date, end_date, page, page_size,
                               stop=stop, deadline=deadline) as response:
            if response is None:
                return rows, False
            if response.status_code in _UNSUPPORTED_READER_STATUSES:
                return states.GATEWAY_ATTRIBUTION_UNSUPPORTED, False
            if response.status_code != 200:
                return states.GATEWAY_ATTRIBUTION_UNAVAILABLE, False
            # HTTPX decodes compressed chunks before the body size can be checked.
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                return rows, False
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if _reader_interrupted(stop, deadline) or len(body) + len(chunk) > MAX_BODY_BYTES:
                    return rows, False
                body.extend(chunk)
            if _reader_interrupted(stop, deadline):
                return rows, False
            payload = parse_gateway_json(body)
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                return rows, False
            data = payload["data"]
            total = payload.get("total")
            if (payload.get("total_is_capped", False) is not False
                    or type(total) is not int or not 0 <= total <= max_rows
                    or expected_total is not None and total != expected_total):
                return rows, False
            pages = (total + page_size - 1) // page_size
            if any(type(payload.get(key)) is not int or payload[key] != expected
                   for key, expected in (("page", page), ("page_size", page_size), ("total_pages", pages))):
                return rows, False
            if len(data) != min(page_size, total - len(rows)):
                return rows, False
            # Offset pages can overlap when the result changes between reads.
            for row in data:
                row_id = row.get("request_id") if isinstance(row, dict) else None
                if not isinstance(row_id, str) or not row_id or row_id in row_ids:
                    return rows, False
                row_ids.add(row_id)
            expected_total = total
            rows.extend(data)
            if len(rows) == total:
                return rows, True
    return rows, False


async def execute(run, target, client, *, deferred=False):
    with (nullcontext() if deferred else run.inline_gateway_limit_phase()):
        try:
            await _execute(run, target, client, deferred=deferred)
        finally:
            # Preflight can confirm an exact plan without admitting any probes.
            observation = run.observations[target.name][CHECK]
            if (target.name, CHECK) not in run.conditions and (planned := observation.get("planned_requests")):
                run.plan_condition(target.name, CHECK, planned=planned)
                run.finish_condition(target.name, CHECK, reason=observation["reason"])


async def _execute(run, target, client, *, deferred=False):
    settings, gateway = run.config.gateway_attribution, target.gateway
    # The reason of the sentence last written into the observation, by target (result() reads it).
    labels = run.gateway_attribution_reasons
    observation = _state(states.GATEWAY_ATTRIBUTION_UNAVAILABLE, "Gateway evidence endpoint and credentials are not configured.")
    labels[target.name] = [rc.reason("gateway_not_configured")]
    run.observations[target.name][CHECK] = observation
    if gateway is None or settings is None:
        return
    if gateway.profile != "litellm":
        observation.update(state=states.GATEWAY_ATTRIBUTION_UNSUPPORTED,
                           reason="No supported attribution adapter selected for this gateway profile.")
        labels[target.name] = [rc.reason("gateway_profile_unsupported")]
        return
    # The same credential-reference validation/resolution applies to the reader,
    # but its credential is never taken from an inference identity.
    try:
        headers = credential_headers(gateway)
        fingerprints = set()
        for alias in settings.identities:
            fingerprint = litellm_key_fingerprint(identity_headers(target, alias))
            if fingerprint is None:
                continue
            if fingerprint in fingerprints:
                observation.update(state=states.GATEWAY_ATTRIBUTION_UNVERIFIED,
                                   reason="Selected aliases must resolve to distinct LiteLLM keys.")
                labels[target.name] = [rc.reason("credentials_not_distinct")]
                return
            fingerprints.add(fingerprint)
    except ValueError:
        observation.update(reason="Gateway reader or selected identity credentials are unavailable.")
        labels[target.name] = [rc.reason("identity_credentials_unavailable")]
        return
    planned = settings.samples * len(settings.identities)
    row_limit = min(run.config.metrics_max_series, PAGE_SIZE * MAX_PAGES)
    if planned > row_limit:
        observation.update(state=states.GATEWAY_ATTRIBUTION_UNVERIFIED, reason_code="spend_log_row_limit",
                           planned_requests=planned, observed_requests=0, collection_attempts=0,
                           collection_complete=False,
                           reason=f"The configured attribution probes require at least {planned} spend-log rows. "
                                  f"The collector can read at most {row_limit}. "
                                  "Raise metrics_max_series within the pagination limit or reduce the probe count.")
        labels[target.name] = [rc.reason("spend_log_row_limit", planned=planned, row_limit=row_limit)]
        return
    verify = client.tls_context
    reader_status = None
    if preflight_bound := reader_preflight_bound(run.config, deferred=deferred):
        def report_preflight_stop(reason):
            observation.update(state=states.GATEWAY_ATTRIBUTION_UNVERIFIED, planned_requests=planned, observed_requests=0,
                               collection_attempts=0, collection_complete=False,
                               reason="Gateway spend-log reader preflight was interrupted.")
            labels[target.name] = _INTERRUPTED
            if reason == states.STOP_MAX_DURATION and not run.stop.is_set():
                observation.update(reason_code="time_limited",
                                   reason="The run deadline interrupted the gateway spend-log reader preflight.")
                labels[target.name] = [rc.reason("time_limited")]
            elif reason in states.STOP_REQUEST_REASONS:
                who = "The user" if reason == states.STOP_CANCELLED_BY_USER else "A shutdown"
                observation.update(reason=f"{who} stopped the run during the gateway spend-log reader preflight.")
                labels[target.name] = _INTERRUPTED

        try:
            reader_status = await _reader_preflight(run, target, headers, preflight_bound, verify)
        except asyncio.CancelledError:
            report_preflight_stop(run.stop_reason(target.name))
            raise
        preflight_stop = run.stop_reason(target.name)
        if preflight_stop not in {None, states.STOP_REQUEST_BUDGET}:
            report_preflight_stop(preflight_stop)
            return
        if reader_status == "invalid_url":
            observation.update(reason="Read-only gateway spend-log reader URL is invalid.",
                               planned_requests=planned, observed_requests=0,
                               collection_attempts=0, collection_complete=False)
            labels[target.name] = [rc.reason("reader_url_invalid")]
            return
        if reader_status in _UNSUPPORTED_READER_STATUSES:
            observation.update(state=states.GATEWAY_ATTRIBUTION_UNSUPPORTED, reason="Read-only gateway spend logs are unsupported.",
                               planned_requests=0, observed_requests=0)
            labels[target.name] = [rc.reason("spend_logs_unsupported", http_status=reader_status)]
            return
        if deferred and reader_status != 200:
            observation.update(reason="Read-only gateway spend logs were unavailable within the remaining run budget.",
                               planned_requests=planned, observed_requests=0,
                               collection_attempts=0, collection_complete=False)
            labels[target.name] = [_reader_unavailable(reader_status, run_budget=True)]
            return
    marker = "giraffe-" + uuid.uuid4().hex
    start_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    records = []

    def report_probe_stop(reason, *, cancelled=False):
        time_limited = not run.stop.is_set() and (
            reason == states.STOP_MAX_DURATION
            or any(record.termination_reason == "run_duration_limit" for record in records))
        stopped_during_probes = len(records) < planned and run.stop.is_set()
        if not time_limited and not cancelled and not stopped_during_probes:
            return False
        assessment = _assess(records, {}, planned, complete=False)
        assessment.update(collection_attempts=0, collection_complete=False)
        if time_limited:
            assessment.update(reason_code="time_limited",
                              reason="The run deadline interrupted the configured attribution probes.")
            labels[target.name] = [rc.reason("time_limited")]
        else:
            assessment.update(reason="Gateway identity probes were interrupted before attribution completed.")
            labels[target.name] = _INTERRUPTED
        run.observations[target.name][CHECK] = assessment
        for record in records:
            record._gateway_key_hash = None
        return True

    run.plan_condition(target.name, CHECK, planned=planned)
    try:
        for _ in range(settings.samples):
            for alias in settings.identities:
                if not run.allowed(target.name, gateway_probe=True):
                    break
                spec = RequestSpec(fixture_id="gateway_attribution.v1", scenario=CHECK, check_ids=[CHECK],
                    identity=alias, messages=probe_messages("connection"),
                    max_tokens=min(16, run.config.max_output_tokens),
                    options={"stream_options": {"include_usage": True}} if run.config.stream else {},
                    workload={"gateway_run": marker})
                record = await run.request(target, client, spec, admission_deadline=run.deadline,
                                           prepared_admission=True)
                if record is not None:
                    records.append(record)
    except asyncio.CancelledError:
        records = [record for record in run.records if record.target == target.name
                   and record.workload.get("gateway_run") == marker]
        report_probe_stop(run.reason, cancelled=True)
        raise
    finally:
        run.finish_condition(target.name, CHECK)
    probe_stop = run.stop_reason(target.name) if len(records) < planned else None
    if report_probe_stop(probe_stop):
        return
    budget_limited = (len(records) < planned and run.remaining(target.name) == 0
                      and probe_stop in {None, states.STOP_REQUEST_BUDGET})
    budget_reason = "The request limit left too few slots for the configured attribution probes."
    if not records:
        observation.update(planned_requests=planned, observed_requests=0)
        if budget_limited and reader_status not in {None, 200}:
            observation.update(state=states.GATEWAY_ATTRIBUTION_UNAVAILABLE,
                               reason="Read-only gateway spend logs were unavailable during preflight.")
            labels[target.name] = [_reader_unavailable(reader_status)]
            return
        observation.update(state=states.GATEWAY_ATTRIBUTION_UNVERIFIED,
                           reason="No identified requests were admitted within the run budget.")
        labels[target.name] = [_not_exercised(run, target, planned)]
        if budget_limited:
            observation.update(reason_code="budget_limited", reason=budget_reason)
            labels[target.name] = [rc.reason("budget_limited")]
        return
    collection_started = clock.monotonic()
    settle_deadline = collection_started + settings.settle_seconds
    deadline = min(run.deadline, settle_deadline)
    collection_window = max(0, deadline - collection_started)
    end_date = (datetime.now(timezone.utc) + timedelta(seconds=collection_window + 1)).strftime("%Y-%m-%d %H:%M:%S")
    attempts, previous, unstable = 0, {}, False
    cancelled = False
    assessed = []
    assessment = _assess(records, {}, planned, complete=False, labels=assessed)
    labels[target.name] = assessed
    run.observations[target.name][CHECK] = assessment
    expected = {record.id: record for record in records}
    try:
        with identity_scope(True):
            remaining = max(.001, min(run.config.metrics_timeout_seconds, deadline - clock.monotonic()))
            async with _reader(run.config, headers, remaining, verify=verify, stop=run.stop, deadline=deadline) as reader:
                for fraction in POLL_FRACTIONS:
                    if reader is None:
                        break
                    next_read = collection_started + collection_window * fraction
                    if (delay := next_read - clock.monotonic()) > 0:
                        try:
                            await asyncio.wait_for(run.stop.wait(), timeout=delay)
                        except TimeoutError:
                            pass
                    if _reader_interrupted(run.stop, deadline):
                        break
                    attempts += 1
                    async with asyncio.timeout_at(deadline):
                        rows, complete = await _pages(reader, gateway.url, marker,
                            start_date=start_date, end_date=end_date,
                            max_rows=row_limit, stop=run.stop, deadline=deadline)
                    if _reader_interrupted(run.stop, deadline):
                        break
                    if isinstance(rows, str):
                        assessment = _assess(records, {}, planned, complete=False)
                        assessment.update(state=rows, reason="Read-only gateway spend logs are unavailable or unsupported.")
                        labels[target.name] = [rc.mapped_reason(rc.ATTRIBUTION_READER_STATES, rows)]
                        break
                    matched, unrelated, invalid = _normalize(rows, marker, expected)
                    current = {(local_id, gateway_id): value for local_id, entries in matched.items()
                               for gateway_id, value in entries.items()}
                    changed = unstable or invalid > 0 or any(
                        key not in current or (value["complete"] and current[key] != value)
                        for key, value in previous.items())
                    # Early complete pages can predate conflicting rows from
                    # asynchronous writes. Qualify only after the final poll.
                    settled = attempts == len(POLL_FRACTIONS) and deadline == settle_deadline
                    assessed = []
                    candidate = _assess(records, matched, planned,
                        complete=settled and complete and invalid == 0, unstable=changed, labels=assessed)
                    if _reader_interrupted(run.stop, deadline):
                        break
                    assessment, unstable, previous = candidate, changed, current
                    labels[target.name] = assessed
                    assessment.update(unrelated_rows=unrelated, invalid_rows=invalid,
                                      collection_complete=settled and complete, evidence_changed=unstable)
                if run.stop.is_set():
                    run.stop_reason(target.name)
                    if assessment["state"] == states.GATEWAY_ATTRIBUTION_UNVERIFIED:
                        assessment.update(reason="Gateway evidence collection was interrupted.")
                        labels[target.name] = _INTERRUPTED
                elif (assessment["state"] == states.GATEWAY_ATTRIBUTION_UNVERIFIED
                      and (attempts < len(POLL_FRACTIONS) or deadline < settle_deadline
                           or (clock.monotonic() >= deadline and not assessment.get("collection_complete")))):
                    assessment.update(reason="The final spend-log read could not qualify within the run budget.")
                    labels[target.name] = [rc.reason("spend_log_collection_incomplete", attempts=attempts, run_budget=True)]
    except asyncio.CancelledError:
        cancelled = True
        if assessment["state"] == states.GATEWAY_ATTRIBUTION_UNVERIFIED:
            assessment.update(reason="Gateway evidence collection was interrupted.")
            labels[target.name] = _INTERRUPTED
        raise
    except httpx.InvalidURL:
        assessment.update(state=states.GATEWAY_ATTRIBUTION_UNAVAILABLE,
                          reason="Read-only gateway spend-log reader URL is invalid.")
        labels[target.name] = [rc.reason("reader_url_invalid")]
    except (httpx.HTTPError, OSError, TimeoutError, ValueError):
        if assessment["state"] == states.GATEWAY_ATTRIBUTION_UNVERIFIED:
            assessment.update(reason="Gateway evidence collection did not complete within its bounded window.",
                              collection_complete=False, evidence_changed=unstable)
            labels[target.name] = [rc.reason("spend_log_collection_incomplete", attempts=attempts)]
    finally:
        # Secret-derived fingerprints are transient and never included in reports.
        for record in records:
            record._gateway_key_hash = None
        if clock.monotonic() >= run.deadline:
            # The reader's own timeout can finish before the run monitor wakes.
            run.stop_reason(target.name)
        if (assessment["state"] == states.GATEWAY_ATTRIBUTION_UNVERIFIED and len(records) == planned
                and deadline < settle_deadline and not run.stop.is_set()
                and (not cancelled or run.reason == states.STOP_MAX_DURATION)):
            assessment.update(reason_code="time_limited",
                              reason="The run deadline did not leave the configured spend-log settle window after all identity probes.")
            labels[target.name] = [rc.reason("time_limited")]
        if budget_limited and assessment["state"] == states.GATEWAY_ATTRIBUTION_UNVERIFIED and not cancelled and not run.stop.is_set():
            assessment.update(reason_code="budget_limited", reason=budget_reason)
            labels[target.name] = [rc.reason("budget_limited")]
        assessment.setdefault("collection_complete", False)
        assessment.update(collection_attempts=attempts, collection_version=COLLECTION_VERSION,
            source="litellm_spend_logs_v2",
            evidence_scope="Exact generated request markers; aggregate counters and counter resets are not used.")
        run.observations[target.name][CHECK] = assessment


# The label of an interrupted sentence. A cancellation reaches this phase before the runner latches
# the run's stop cause, so result() reads the cause.
_INTERRUPTED = object()


def _run_stopped(run, target):
    return run.halt_reason(target.name) or rc.reason("run_stopped", stop_kind=run.halt_kind(target.name))


def _not_exercised(run, target, planned=None):
    stopped_by = run.halt_kind(target.name)
    if planned is None:
        return rc.reason("gateway_not_exercised", stopped_by=stopped_by)
    return rc.reason("gateway_not_exercised", stopped_by=stopped_by, planned=planned)


def _reader_unavailable(status, *, run_budget=False):
    """spend_logs_unavailable, with the reader's HTTP status when the preflight returned one."""
    if type(status) is int:
        return rc.reason("spend_logs_unavailable", http_status=status, run_budget=run_budget)
    return rc.reason("spend_logs_unavailable", run_budget=run_budget)


def result(run, target):
    selected = CHECK in run.config.checks
    data = run.observations[target.name].get(CHECK) if selected else None
    if not selected:
        data = _state(states.GATEWAY_ATTRIBUTION_NOT_SELECTED, "Not selected.")
        why = [rc.reason("not_selected")]
    elif not data:
        data = _state(states.GATEWAY_ATTRIBUTION_UNVERIFIED, "Gateway attribution was not exercised.")
        why = run.failed_restart_reasons(target.name) or [_not_exercised(run, target)]
    elif data["state"] == states.GATEWAY_ATTRIBUTION_VERIFIED:
        why = []
    else:
        # The label written with the observation's sentence; a missing one is a labelling bug (G1).
        carried = run.gateway_attribution_reasons.get(target.name) or [None]
        why = [_run_stopped(run, target)] if carried is _INTERRUPTED else rc.lead(carried[0], carried[1:])
    status = states.GATEWAY_ATTRIBUTION_CHECK_STATUS[data["state"]]
    configured = (run.config.gateway_attribution is not None and target.gateway is not None
                  and target.gateway.profile == "litellm")
    required = selected and (run.config.checks == [CHECK]
                            or (configured and data["state"] != states.GATEWAY_ATTRIBUTION_UNSUPPORTED))
    return CheckResult(id=CHECK, target=target.name, title="Gateway usage attribution", required=required,
                       status=status, summary=data["reason"], metrics=data, reasons=why,
                       evidence_ids=[r.id for r in run.records if r.target == target.name and CHECK in r.check_ids])
