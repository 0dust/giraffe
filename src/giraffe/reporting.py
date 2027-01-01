"""Compare like-for-like runs and write a portable, local results document."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import contextlib
from copy import deepcopy
from dataclasses import dataclass, field as dataclass_field
from decimal import Decimal, ROUND_HALF_UP
import errno
from fractions import Fraction
from functools import cache
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
from sys import float_info
import tempfile
from typing import Any
from urllib.parse import SplitResult

from pydantic import ValidationError

from . import reason_codes as rc, states
from .backend_cancellation import server_stop_blocker
from .cancellation_results import ANSWER_GRADING_VERSION, ORDER as CANCELLATION_SECTIONS
from .caps import (MAX_FAILURE_SUMMARY_TITLE_CHARS,
                   MAX_FAILURE_SUMMARY_CHARS, MAX_SANITIZE_STRING_CHARS)
from .deployment import REDACTED, deployment_diff, placement_comparison, safe_config, sanitize
from .display_format import number as _format_number
from .fixtures import _MIN_REPEATED_CHARS, _response_warnings, custom_fixture_checks_active, final_answer
from .load_observations import WINDOW_TOLERANCE_MS, arrival_clocks_consistent
from .resources import host_memory_comparison, public_host_memory_comparison
from .report_inputs import input_ref as _input_ref
from .request_measurements import (consistent_prompt_counts, prompt_work, qualified_first_output,
                                   qualified_prompt_timing, qualified_token_mark)
from .request_outcome import dispatched_count, request_outcome
from .multi_user_metrics import (_error as _user_error, _length_mix_differs, _total_generated_tokens,
                                 _uncached_input_tokens, _valid as _user_valid_completion,
                                 fairness_applies, truncated_conversation_turn, user_delivery_completions, user_latency)
from .models import (known_request_counts, unavailable_request_counts, CHECK_NAMES, SHAPES, SHARED_BASELINE_EXCLUDED_WORKLOADS, CheckResult, GatewayAccess,
                     GatewayAttribution, GatewayEvidence, GatewayPolicy, RequestRecord, RunReport, SavedConfig,
                     TestIdentity, overall_status, load_shape_label,
                     is_supported_schema, parse_target_url, CURRENT_SCHEMA)
from .prefill import saved_settings as _prefill_settings
from .stats import median, percentile
from .run_files import is_link, replace_run_file
from .storage import (DEFAULT_LIMITS, JournalInUseOrChanged, evidence_lock, evidence_version,
                      fsync_directory, is_baseline_path, journal_intact, open_run_file,
                      run_folder_lock, update_metadata, write_metadata)
from .workloads import WORKLOAD_CHECKS
from .timing import TIMING_METRICS, qualify, threshold as timing_threshold
from .token_comparison import UNKNOWN as TOKENS_UNKNOWN, compare_tokens, describe_token_comparison
from .traffic import load_rate_text
from .transport import inference_header_bindings

logger = logging.getLogger(__name__)


# Identities are deliberately absent: changing a runtime/image is a reason to run the suite.
_MATCH_CONFIG = (
    "request_timeout_seconds",
    "max_output_tokens", "context_limit", "samples", "sustained_seconds", "checks",
    "structured_json", "overlap_models", "stream", "request_options", "stop_after_errors",
    "unresponsive_after_failures", "unresponsive_for_seconds",
    "limits",
)


def _rate(record: RequestRecord) -> float | None:
    if record.output_tokens is None or record.output_tokens <= 0:
        return None
    return record.output_tokens * 1000 / record.elapsed_ms if record.elapsed_ms > 0 else None


def _groups(records: list[RequestRecord], target: str) -> dict[tuple[str, str], list[RequestRecord]]:
    groups: dict[tuple[str, str], list[RequestRecord]] = defaultdict(list)
    for record in records:
        # Adaptive runs can visit different levels. Pooling their requests
        # would compare different concurrency mixes as if they were identical.
        if record.identity is not None or "prefill" in record.check_ids or "knee" in record.check_ids:
            continue
        if (record.target == target and (record.traffic_rate_rps is None or "multi_user" in record.check_ids)
                and record.scenario not in {"client_cancel", "client_deadline", "sglang_cancel", "backend_cancel"}):
            for check in record.check_ids:
                if check == "load" and not (record.load_point or {}).get("point_id"):
                    continue  # Setup calibration is not a workload result group.
                scenario = record.scenario
                if check == "multi_user":
                    if (record.intentional or record.workload.get("phase") != "measurement"
                            or not record.workload.get("user_id")):
                        continue
                    scenario = " / ".join(str(record.workload.get(key, "unknown"))
                        for key in ("scenario", "population", "profile", "user_id"))
                    if record.workload.get("role"):
                        scenario += " / " + " / ".join(str(record.workload.get(key) or "")
                            for key in ("role", "trigger", "heavy_profile"))
                    if record.workload.get("cohort"):
                        scenario += " / " + record.workload["cohort"]
                if check == "load" and record.load_point:
                    # A mixed test has one sending window but distinct shape cohorts.
                    scenario += "." + str(record.load_point.get("shape", "unknown"))
                    if record.load_point.get("role") != "request":
                        scenario += "." + str(record.load_point.get("role", "unknown"))
                groups[(check, scenario)].append(record)
    return groups


def _uses_shared_request_options(config: dict, check: str) -> bool:
    if check in ("gateway_access", "gpu"):
        return False
    if check not in ("gateway_attribution", "gateway_policy"):
        return True
    settings = config.get(check)
    if settings is None:
        return False
    try:
        if check == "gateway_policy":
            return GatewayPolicy.model_validate(settings).supported
        GatewayAttribution.model_validate(settings)
        targets = config.get("targets")
        if not isinstance(targets, list) or not targets:
            return True
        return any(not isinstance(target, dict) or (target.get("gateway") is not None
                   and GatewayEvidence.model_validate(target["gateway"]).profile == "litellm") for target in targets)
    except ValidationError:
        return True


def _comparison_config(value: dict) -> dict:
    """Normalize saved config I/O without changing the recorded workload identity."""
    config = deepcopy(value)
    checks = config.get("checks")
    options = config.get("request_options")
    if (isinstance(checks, list) and "gateway_access" in checks
            and not config.get("restart_target") and isinstance(options, dict)
            and not any(_uses_shared_request_options(config, check) for check in checks)):
        # Access sends a fixed probe. Telemetry and unavailable probes send no inference.
        config["request_options"] = {}
    if isinstance(config.get("limits"), dict):
        config["limits"].pop("regression_percent", None)
        config["limits"].pop("regression_rate_points", None)
        for field in ("first_output_ms", "stream_gap_ms"):
            config["limits"].setdefault(field, None)
    config.setdefault("default_concurrency", 4)
    return config


def _config_field(error: dict) -> str | None:
    """Top-level field of a config error, including model-level errors that name fields."""
    fields = (error.get("ctx") or {}).get("fields") or [".".join(map(str, error["loc"]))]
    return str(fields[0]).split(".")[0] if fields and fields[0] else None


def _comparison_manifest(manifest: dict) -> dict:
    config = _comparison_config(manifest.get("config", {}))
    value = {**manifest, "config": config}
    try:
        resolved = SavedConfig.model_validate({**config, "max_requests": None, "max_duration_seconds": None})
    except ValidationError as error:
        # An unsupported version or malformed selection makes the recorded workload unknown.
        if any(_config_field(item) in {"config_version", "checks"}
               for item in error.errors(include_input=False, include_url=False)):
            raise
        return value  # Preserve unknown/missing evidence rather than invent executed work.
    for field, checks in WORKLOAD_CHECKS.items():
        if checks.intersection(resolved.checks):
            settings = getattr(resolved, field)
            config[field] = settings.model_dump(mode="json") if hasattr(settings, "model_dump") else settings
    if "cancellation" in resolved.checks:
        # The engines whose server-stop evidence this run read: the run's own per-target eligibility.
        value["server_stop_runtimes"] = sorted({runtime for target in resolved.targets
                                                for reason, runtime in [server_stop_blocker(resolved, target)]
                                                if reason is None})
    effective = {name: resolved.effective_check(name) for name in resolved.checks}
    if "effective_checks" not in value:
        value["effective_checks"] = effective
    elif isinstance(value.get("effective_checks"), dict):
        # Fill known historical omissions from the saved configuration. Retain
        # recorded effective values; missing earlier evidence stays unknown.
        added = {
            "serving": {"samples", "max_output_tokens", "request_timeout_seconds"},
            "first_output": {"max_output_tokens", "request_timeout_seconds"},
            "generation": {"request_timeout_seconds"},
            "context": {"max_output_tokens", "request_timeout_seconds"},
            "correctness": {"max_output_tokens", "request_timeout_seconds"},
            "json": {"max_output_tokens", "request_timeout_seconds"},
            "cancellation": {"max_output_tokens", "request_timeout_seconds",
                             "cancel_after_chunks", "cleanup_seconds"},
            "recovery": {"max_output_tokens", "request_timeout_seconds"},
            "prefix": {"context_limit", "max_output_tokens", "request_timeout_seconds"},
            "sessions": {"context_limit", "request_timeout_seconds"},
            "consistency": {"context_limit", "max_output_tokens", "request_timeout_seconds"},
            "tools": {"context_limit", "max_output_tokens", "request_timeout_seconds"},
        }
        value["effective_checks"] = {
            check: {**{field: effective.get(check, {}).get(field)
                        for field in added.get(check, set()) if field in effective.get(check, {})},
                    **settings} if isinstance(settings, dict) else settings
            for check, settings in value["effective_checks"].items()
        }
        load = value["effective_checks"].get("load")
        workloads = load.get("workloads") if isinstance(load, dict) else None
        if isinstance(workloads, dict) and isinstance(workloads.get("interference"), dict):
            load = deepcopy(load)
            load["workloads"]["interference"].setdefault("mode", "long_input_during_short")
            value["effective_checks"]["load"] = load
    for check, field in (("first_output", "first_output_ms"), ("generation", "stream_gap_ms")):
        settings = value.get("effective_checks", {}).get(check)
        if isinstance(settings, dict) and isinstance(settings.get("limits"), dict):
            supplied = (config.get("test_options", {}).get(check) or {}).get("limits") or {}
            threshold = supplied[field] if field in supplied else (config.get("limits") or {}).get(field)
            value["effective_checks"][check] = {**settings, "limits": {**settings["limits"], field: threshold}}
    return value


def _mixed_gateway_run(report: RunReport) -> bool:
    checks = report.manifest.get("config", {}).get("checks")
    if not isinstance(checks, list):
        return False
    selected = {check for check in checks if isinstance(check, str)}
    return (bool(selected & SHARED_BASELINE_EXCLUDED_WORKLOADS)
            and any(check in CHECK_NAMES for check in selected - SHARED_BASELINE_EXCLUDED_WORKLOADS - {"gpu"}))


def _shared_budget_cutoff(check: CheckResult) -> bool:
    if check.id in SHARED_BASELINE_EXCLUDED_WORKLOADS:
        return False
    metrics = check.metrics
    if metrics.get("reason_code") == "budget_limited":
        return True
    if check.id == "load":
        points = metrics.get("points")
        return isinstance(points, list) and any(isinstance(point, dict) and point.get("reason_code") == "budget_limited"
                                                for point in points)
    completion = metrics.get("sustained_completion")
    return (check.id == "recovery" and isinstance(completion, dict)
            and completion.get("reason") == "allowance consumed with sustained concurrency")


def _limits_reached(report: RunReport) -> set[str]:
    reached = set(report.limits_reached)
    if any("Global request budget exhausted" in warning for warning in report.warnings):
        reached.add("max_requests")
    if (report.observations.get("request_limit_scopes") == ["gateway"] and _mixed_gateway_run(report)
          and not any(_shared_budget_cutoff(check) for check in report.checks)):
        # Shared schedulers can also report a local reservation cutoff.
        reached.discard("max_requests")
    if _mixed_gateway_run(report):
        if report.observations.get("concurrency_limit_scopes") == ["gateway"]:
            reached.discard("concurrency")
        if report.observations.get("duration_limit_scope") == "gateway":
            reached.discard("max_duration_seconds")
    return reached


def _is_workload_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _comparison_reason(reasons, details, text, code, key=None, current=None, previous=None, *, side=None, index=None):
    states.check_reason_code(code, text=text)
    if index is None:
        reasons.append(text)
    else:
        reasons.insert(index, text)
    if details is not None:
        detail = {"code": code}
        if key is not None:
            detail["key"] = key
            if code == "target_differs":
                detail.update(baseline=previous, current=current)
            else:
                detail.update(current=current, baseline=previous)
        detail["text"] = text
        if side is not None:
            detail["side"] = side
        if isinstance(details, list):
            details.append(detail)
        else:
            details[text] = detail
    return text


def _missing_side(current_known, baseline_known):
    if bool(current_known) != bool(baseline_known):
        return "baseline" if current_known else "current"
    return None


# Work comparisons return None when the recorded work matches, _WORK_DIFFERS when
# both runs record different work, and (False, side) when evidence is missing.
# ``side`` names the run that lacks it, or is None when both do.
_WORK_DIFFERS = (True, None)


def _work_unrecorded(current_known, baseline_known):
    if current_known and baseline_known:
        return None
    return False, _missing_side(current_known, baseline_known)


def _combine_work(*results):
    """A recorded difference outweighs missing evidence, which outweighs a match."""
    found = [result for result in results if result]
    if not found:
        return None
    if _WORK_DIFFERS in found:
        return _WORK_DIFFERS
    sides = {side for _, side in found}
    return False, sides.pop() if len(sides) == 1 else None


def _user_delivery_code(difference):
    known, side = difference or (False, None)
    return "user_delivery_differs" if known else "user_delivery_incomplete", side


def _load_point_comparability(load_tests):
    """Point-level work changes have no reason prose; they still bound the target verdict."""
    return states.worst_baseline_comparability([
        row["comparability"] for row in (load_tests or {}).get("points", []) if "comparability" in row])


def _recorded_url(value: Any) -> SplitResult | None:
    if isinstance(value, str) and REDACTED not in value:
        try:
            return parse_target_url(value)
        except ValueError:
            pass
    return None


def _endpoint_targets(config, target):
    def origin(url):
        if url is None:
            return None
        try:
            return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)
        except ValueError:
            return None

    targets = {}
    for value in config.get("targets") or []:
        item = value if isinstance(value, dict) else {}
        targets[item.get("name")] = item
    endpoint = origin(_recorded_url(targets[target].get("url")))
    identities = {}
    for name, peer in targets.items():
        url = _recorded_url(peer.get("url"))
        peer_endpoint = origin(url)
        if endpoint is None or peer_endpoint is None:
            identities[name] = None
        elif peer_endpoint == endpoint:
            identities[name] = (name, peer_endpoint, url.path, url.query, peer.get("model"))

    return targets, identities


def _endpoint_preflights(report, targets, identities):
    # CLI probes run in configured target order before *any* workload, even for
    # targets measured later. Only the accounting snapshot retains these sends.
    counts = known_request_counts(report.observations.get("request_counts"))
    if not counts or not counts["complete"] or counts["targets"].keys() != targets.keys():
        raise ValueError("Incomplete request counts")
    key = states.REQUEST_BUDGET_EXEMPTION_PREFLIGHT
    by_target = {name: row["budget_exempt_by_reason"].get(key, 0) for name, row in counts["targets"].items()}
    if sum(by_target.values()) != counts["budget_exempt_by_reason"].get(key, 0):
        raise ValueError("Inconsistent preflight counts")
    sent = Counter(record.target for record in report.requests if record.sent)
    for name, identity in identities.items():
        if counts["targets"][name]["sent"] != sent[name] + by_target[name] or (by_target[name] and not identity):
            raise ValueError("Incomplete endpoint traffic")
    return [(name, by_target[name]) for name in identities if by_target[name]]


def _inference_headers(target):
    # Compare references only. Never resolve credentials while reading a saved run.
    headers = target["headers_env"]
    key = target.get("api_key_env")
    if not isinstance(headers, dict) or (key is not None and not isinstance(key, str)):
        raise ValueError("Invalid inference header bindings")
    bindings = {}
    for name, ref in headers.items():
        if not isinstance(name, str) or not name or name.lower() in bindings or not isinstance(ref, str) or not ref:
            raise ValueError("Ambiguous inference header bindings")
        bindings[name.lower()] = ref
    key, custom = inference_header_bindings(key, headers)
    if custom != headers:
        raise ValueError("Unverified default header overrides")
    return key, tuple(sorted(bindings.items()))


def _serial_order_conflicts(times, other, *, require_non_overlap=False):
    # A long in-flight request can sit beside a pair that ran in series.
    # Sweep completions so every strict precedence relation is checked.
    other_boundary = 1 if require_non_overlap else 0
    tolerance = WINDOW_TOLERANCE_MS if require_non_overlap else 0
    finished = sorted((end, start, other[key][other_boundary]) for key, (start, end) in times.items() if key in other)
    latest = -math.inf
    next_finished = 0
    for key, (start, end) in times.items():
        if key not in other:
            continue
        while (next_finished < len(finished) and finished[next_finished][0] <= start
               and finished[next_finished][1] < start):
            latest = max(latest, finished[next_finished][2])
            next_finished += 1
        if latest > other[key][0] + tolerance:
            yield end


def _target_url_reason(current: SplitResult | None, baseline: SplitResult | None) -> str:
    if current is None or baseline is None:
        if current is None and baseline is None:
            return "Neither report recorded a usable target URL."
        side = "current" if current is None else "baseline"
        return f"The {side} report did not record a usable target URL."

    # Only the validated API-version query can be quoted. Describe other URL
    # components without copying arbitrary endpoint paths into the headline.
    components = [label for label, before, after in (
        ("scheme", baseline.scheme, current.scheme), ("host or port", baseline.netloc, current.netloc),
        ("path", baseline.path, current.path)) if before != after]
    if components:
        if baseline.query != current.query:
            components.append("query")
        return "The target URL changed (" + ", ".join(components) + ")."
    reason = "The target URL changed."
    if current.query != baseline.query:
        if not baseline.query:
            return f"{reason} The current run added ?{current.query}."
        if not current.query:
            return f"{reason} The current run removed ?{baseline.query}."
        return f"{reason} The current run changed ?{baseline.query} to ?{current.query}."
    return reason


def _comparison_reason_details(reasons, details, ordered_details=()):
    occurrences = defaultdict(list)
    for detail in ordered_details:
        occurrences[detail["text"]].append(detail)
    pending = {text: iter(entries) for text, entries in occurrences.items()}
    result = []
    for text in reasons:
        # Dictionary-backed reasons with identical prose can borrow a coded
        # detail and mask an uncoded occurrence from the strict fallback guard.
        detail = next(pending[text], None) if text in pending else details.get(text)
        if detail is None:
            states.check_reason_code(None, text=text)
            detail = {"code": "comparison_unavailable", "text": text}
        result.append(detail)
    return result


def _settings_reasons(report: RunReport, baseline: RunReport, *, details: dict[str, dict[str, Any]] | None = None) -> list[str]:
    reasons = []

    def setting_reason(text, code, key=None, current=None, previous=None, *, side=None):
        _comparison_reason(reasons, details, text, code, key, current, previous, side=side)
    if not is_supported_schema(report.schema_version) or not is_supported_schema(baseline.schema_version):
        setting_reason("Report schema versions differ.", "schema_differs", side=_missing_side(
            is_supported_schema(report.schema_version), is_supported_schema(baseline.schema_version)))
    if report.manifest.get("timing_measurement_version", 1) != baseline.manifest.get("timing_measurement_version", 1):
        setting_reason("Client timing measurement methods differ; rerun the baseline.", "timing_method_differs")
    outdated = [side for side, run in (("current", report), ("baseline", baseline))
                if run.manifest.get("outcome_counting_version", 1) != states.OUTCOME_COUNTING_VERSION]
    if len(outdated) == 2:
        # Same old rule on both sides is still not evidence: older counts depend on
        # retained response bodies, so identical results can count differently.
        setting_reason("Both reports use older request outcome counting rules; rerun both runs.",
                       "outcome_counting_outdated")
    elif outdated == ["baseline"]:
        setting_reason("Request outcome counting rules differ; rerun the baseline.", "outcome_counting_differs", side="baseline")
    elif outdated == ["current"]:
        setting_reason("Request outcome counting rules differ; rerun the current run.", "outcome_counting_differs", side="current")
    current_limits, baseline_limits = _limits_reached(report), _limits_reached(baseline)

    def shared_abort(run, limits):
        gateway_budget = (run.abort_reason == states.STOP_REQUEST_BUDGET
                          and run.observations.get("request_limit_scopes") == ["gateway"]
                          and _mixed_gateway_run(run)
                          and "max_requests" not in limits)
        gateway_deadline = (run.abort_reason == states.STOP_MAX_DURATION
                            and "max_duration_seconds" in run.limits_reached
                            and "max_duration_seconds" not in limits)
        gateway_user_stop = (run.abort_reason in states.STOP_REQUEST_REASONS
                             and run.observations.get("user_stop_scope") == "gateway"
                             and _mixed_gateway_run(run))
        return run.observations.get("target_abort_reasons") or (
            run.abort_reason and not (gateway_budget or gateway_deadline or gateway_user_stop))

    if shared_abort(report, current_limits):
        setting_reason("Current run was aborted; incomplete traffic cannot establish a regression.", "run_aborted", side="current")
    if shared_abort(baseline, baseline_limits):
        setting_reason("Baseline run was aborted; it cannot establish a complete reference.", "run_aborted", side="baseline")
    for label, run in (("Current", report), ("Baseline", baseline)):
        if any(record.evaluation_error for record in run.requests):
            setting_reason(f"{label} answer evaluation failed; correctness and capacity cannot be compared.", "evaluation_failed", side=label.lower())
    manifests = []
    for label, run in (("Current", report), ("Baseline", baseline)):
        try:
            manifests.append(_comparison_manifest(run.manifest))
        except ValidationError as error:
            # Older saved reports may contain inputs that current migrations reject.
            # Their unknown workload must not discard a completed current run.
            if any(_config_field(item) == "config_version"
                   for item in error.errors(include_input=False, include_url=False)):
                setting_reason(f"{label} recorded configuration has an unsupported config_version; comparison requires "
                               "config_version 2. "
                               f"Rerun the {label.lower()} run with a supported configuration.", "config_unsupported", side=label.lower())
            else:
                setting_reason(f"{label} recorded configuration is invalid; comparability is unknown. "
                               f"Rerun the {label.lower()} run with a valid configuration.", "config_invalid", side=label.lower())
    if len(manifests) != 2:
        return reasons
    current_manifest, old_manifest = manifests
    current_config = current_manifest["config"]
    old_config = old_manifest["config"]
    excluded_checks = [SHARED_BASELINE_EXCLUDED_WORKLOADS.intersection(config.get("checks", []))
                       for config in (current_config, old_config)]
    shared_selection_changed = excluded_checks[0] != excluded_checks[1]
    prefill_settings = [config.get("prefill") if "prefill" in config.get("checks", []) else None
                        for config in (current_config, old_config)]
    current_prefill, old_prefill = prefill_settings
    prefill_omissions = _prefill_window_omissions(report, baseline)
    projected_prefill_compatible = (
        prefill_omissions is not None or current_prefill is old_prefill is None
        or (isinstance(current_prefill, dict) and isinstance(old_prefill, dict)
            and current_prefill.get("input_tokens") == old_prefill.get("input_tokens"))
    )
    reached = current_limits | baseline_limits
    for key in ("concurrency", "max_requests", "max_duration_seconds"):
        if key in reached and current_config.get(key) != old_config.get(key):
            setting_reason(f"Run setting {key} differs and its limit stopped work or constrained concurrency.",
                           "limit_constrained", key, current_config.get(key), old_config.get(key))
    pack_modes = [config.get("request_source") == "request_pack"
                  and bool({"load", "correctness"}.intersection(config.get("checks", [])))
                  for config in (current_config, old_config)]
    if any(pack_modes):
        identities = [run.manifest.get("request_pack") for run in (report, baseline)]
        if not all(pack_modes):
            setting_reason("The effective request source differs.", "request_source_differs")
        elif not all(isinstance(value, dict) and value.get("sha256") for value in identities):
            setting_reason("Request pack identity is missing; comparability is unknown.", "request_pack_unknown", side=_missing_side(*[isinstance(value, dict) and value.get("sha256") for value in identities]))
        elif identities[0] != identities[1]:
            setting_reason("Request pack identity differs.", "request_pack_differs")
        for label, run, config, active in zip(
            ("Current", "Baseline"), (report, baseline), (current_config, old_config), pack_modes
        ):
            if not active:
                continue
            judged_ids = {f"pack:{case['fixture_id']}"
                          for case in (config.get("request_pack") or {}).get("cases", [])
                          if case.get("scorer") == "judge"}
            if any(record.fixture_id in judged_ids and request_outcome(record) == "ok" and record.score is None for record in run.requests):
                setting_reason(f"{label} AI judge results are incomplete; "
                               "correctness and capacity cannot be compared.", "judge_incomplete", side=label.lower())

    def comparison_limits(limits):
        core = {"access", "serving", "correctness", "json", "first_output", "generation"}
        if isinstance(limits, dict) and selected and selected <= core:
            grading = {"first_output_ms", "latency_ms", "stream_gap_ms", "min_output_tokens_per_second",
                       "max_error_rate", "min_correctness", "recovery_max_ratio",
                       "gpu_max_temperature_c", "regression_percent", "regression_rate_points"}
            return {name: value for name, value in limits.items() if name not in grading}
        return limits

    def effective_value(manifest, key):
        value = manifest.get(key)
        if key == "effective_checks" and isinstance(value, dict):
            value = {check: {**settings, **({"limits": comparison_limits({
                name: limit for name, limit in settings["limits"].items()
                if name not in {"regression_percent", "regression_rate_points"}
            })} if isinstance(settings.get("limits"), dict) else {})}
                            if isinstance(settings, dict) else settings
                     for check, settings in value.items()
                     if not shared_selection_changed or check not in SHARED_BASELINE_EXCLUDED_WORKLOADS}
        if key == "effective_checks" and isinstance(value, dict):
            cancellation = value.get("cancellation")
            if isinstance(cancellation, dict):
                # The runner schedules every client disconnect by useful chunks;
                # the legacy millisecond option never reaches an executed request.
                inactive = {"cancel_after_ms"}
                # An evidence setting counts only where some probed target reads it: trace_file for
                # SGLang/vLLM, server_log for Ollama, the wait and cleanup limits for any probed target.
                runtimes = manifest.get("server_stop_runtimes")
                if runtimes is not None and not {"sglang", "vllm"} & set(runtimes):
                    inactive.add("trace_file")
                if runtimes is not None and "ollama" not in runtimes:
                    inactive.add("server_log")
                if runtimes == []:
                    inactive.add("trace_wait_seconds")
                    if "recovery" not in manifest.get("config", {}).get("checks", []):
                        inactive.add("cleanup_seconds")
                    elif isinstance(cancellation.get("cleanup_seconds"), (int, float)):
                        # Recovery waits at most five seconds. Server-stop probes, when a
                        # target is probed, also use the unbounded value as a verdict limit.
                        cancellation = {**cancellation, "cleanup_seconds": min(5, cancellation["cleanup_seconds"])}
                value = {**value, "cancellation": {
                    name: setting for name, setting in cancellation.items() if name not in inactive
                }}
        if key == "effective_checks" and all(pack_modes) and isinstance(value, dict):
            correctness = value.get("correctness")
            if isinstance(correctness, dict):
                # A pack always uses one serial quiet pass. Load, when
                # selected, also owns the payload used by that shared pass.
                shared = "load" in manifest.get("config", {}).get("checks", [])
                inactive = {"samples", "concurrency"}
                if shared:
                    inactive.update({"max_output_tokens", "request_timeout_seconds",
                                     "stream", "request_options"})
                correctness = {name: setting for name, setting in correctness.items()
                               if name not in inactive}
                return {**value, "correctness": correctness}
        return value

    selected = set(current_config.get("checks", [])) | set(old_config.get("checks", []))
    if shared_selection_changed:
        selected -= SHARED_BASELINE_EXCLUDED_WORKLOADS
    if "multi_user" in selected:
        policies = [{check.target: (check.metrics.get("multi_user", {}).get("version"),
                                   check.metrics.get("multi_user", {}).get("window_policy"))
                     for check in run.checks if check.id == "multi_user"}
                    for run in (report, baseline)]
        if (policies[0] != policies[1] or not policies[0]
                or any(None in policy for policies_by_target in policies for policy in policies_by_target.values())):
            known = [bool(values) and all(None not in policy for policy in values.values()) for values in policies]
            setting_reason("Multi-user summary or window policy differs or is missing; rerun a matching baseline.",
                           "multi_user_policy_differs" if all(known) else "multi_user_policy_unknown",
                           side=_missing_side(*known))
    pack_only = all(pack_modes) and selected <= {"load", "correctness"}
    inactive_pack_globals = {"context_limit", "samples", "sustained_seconds"} if pack_only else set()
    workload_fields = [key for key, checks in WORKLOAD_CHECKS.items()
                       if checks & selected and key not in SHARED_BASELINE_EXCLUDED_WORKLOADS]
    for key in (*_MATCH_CONFIG, *workload_fields):
        if key in inactive_pack_globals:
            continue
        if key not in old_config or key not in current_config:
            setting_reason(f"Recorded {key} is missing; comparability is unknown.",
                           "setting_missing", key, side=_missing_side(key in current_config, key in old_config))
            continue
        current, old = current_config[key], old_config[key]
        if key == "limits":
            current, old = comparison_limits(current), comparison_limits(old)
        if key == "prefill" and prefill_omissions is not None:
            current, old = ({**settings, "input_tokens": [length for length in settings["input_tokens"]
                                                         if length not in omitted]}
                            for settings, omitted in zip((current, old), prefill_omissions))
        if key == "checks" and shared_selection_changed:
            current, old = ([check for check in checks if check not in SHARED_BASELINE_EXCLUDED_WORKLOADS]
                            for checks in (current, old))
        if current != old:
            setting_reason(f"Run setting {key} differs.", "setting_differs", key,
                           current, old)
    key = "test_options"
    # Saved drafts and explicit defaults do not change executed work.
    if not ("effective_checks" in current_manifest and "effective_checks" in old_manifest) and (
            key in current_config or key in old_config):
        if key not in current_config or key not in old_config:
            setting_reason(f"Recorded {key} is missing; comparability is unknown.",
                           "setting_missing", key, side=_missing_side(key in current_config, key in old_config))
        elif current_config[key] != old_config[key]:
            setting_reason(f"Run setting {key} differs.", "setting_differs", key,
                           current_config[key], old_config[key])
    key = "effective_checks"
    if key in current_manifest or key in old_manifest:
        missing = baseline.manifest if key in report.manifest else report.manifest
        if (key in report.manifest) != (key in baseline.manifest) and "config_version" in missing.get("config", {}):
            setting_reason(f"Recorded {key} differs or is missing.", "setting_unknown", key, side=_missing_side(key in report.manifest, key in baseline.manifest))
        else:
            current, old = effective_value(current_manifest, key), effective_value(old_manifest, key)
            if current != old:
                if current is None or old is None:
                    setting_reason(f"Recorded {key} is missing; comparability is unknown.", "setting_unknown", key, side=_missing_side(
                        current is not None and key in report.manifest, old is not None and key in baseline.manifest))
                else:
                    setting_reason(f"Recorded {key} differs.", "setting_differs", key, current, old)
    # Fixture-set identity is independent of the installed package version.
    current_pack = report.manifest.get("fixture_pack")
    old_pack = baseline.manifest.get("fixture_pack")
    if not isinstance(current_pack, dict) or not isinstance(old_pack, dict) or not current_pack or not old_pack:
        setting_reason("Fixture pack identity is missing or unknown.", "fixture_pack_unknown", side=_missing_side(isinstance(current_pack, dict) and current_pack, isinstance(old_pack, dict) and old_pack))
    else:
        shared_key = "shared_workload_fixture_sha256"
        inactive = {"custom", shared_key}
        if shared_selection_changed and pack_only:
            inactive.add("builtin_sha256")  # Both runs used only the recorded request pack for shared work.
        fingerprint_key = "workload_fixture_sha256"
        if shared_selection_changed and projected_prefill_compatible:
            # Use the full digest for a run that has no work omitted by the projection.
            current_pack, old_pack = (
                pack if excluded or prefill is not None else {**pack, shared_key: pack.get(fingerprint_key)}
                for pack, excluded, prefill in zip((current_pack, old_pack), excluded_checks, prefill_settings))
            shared_digests = [pack.get(shared_key) for pack in (current_pack, old_pack)]
            identity_sides = [_is_workload_digest(digest) for digest in shared_digests]
            has_identity = all(identity_sides)
            current_pack, old_pack = ({**pack, fingerprint_key: pack.get(shared_key)}
                                      for pack in (current_pack, old_pack))
        else:
            identity_sides = [_is_workload_digest(pack.get(fingerprint_key)) for pack in (current_pack, old_pack)]
            has_identity = all(identity_sides)
            full_match = has_identity and current_pack[fingerprint_key] == old_pack[fingerprint_key]
            use_projection = projected_prefill_compatible and (
                prefill_omissions is not None or any(excluded_checks) or current_prefill is old_prefill is None
            )
            if has_identity and not full_match and use_projection and all(
                _is_workload_digest(pack.get(shared_key))
                for pack in (current_pack, old_pack)
            ):
                has_identity = True
                current_pack, old_pack = ({**pack, fingerprint_key: pack[shared_key]}
                                          for pack in (current_pack, old_pack))
        fingerprint_match = has_identity and current_pack.get(fingerprint_key) == old_pack.get(fingerprint_key)
        if fingerprint_match and all(set(config.get("checks", [])) == {"load"} and not config.get("restart_target")
                                     for config in (current_config, old_config)):
            # Generated Load owns its prompts and caps. Its attested identity
            # covers those requests; without restart readiness, built-ins were
            # never sent. Do not infer absence from retention-filtered records.
            inactive.add("builtin_sha256")
        fields = [{key for key in pack if key not in inactive and key != fingerprint_key}
                  for pack in (current_pack, old_pack)]
        confirmed = (has_identity and current_pack[fingerprint_key] != old_pack[fingerprint_key]) or any(
            current_pack[key] != old_pack[key] for key in fields[0] & fields[1])
        one_sided = fields[0] ^ fields[1]
        if confirmed:
            setting_reason("Fixture pack identity differs.", "fixture_pack_differs")
        elif not has_identity or one_sided:
            # A missing or invalid digest, or a field recorded by only one run,
            # leaves identity unknown rather than establishing a change.
            side = _missing_side(*identity_sides) if not has_identity else _missing_side(
                not one_sided - fields[0], not one_sided - fields[1])
            setting_reason("Fixture pack identity differs.", "fixture_pack_unknown", side=side)
    for label, config, pack in (("Current", current_config, current_pack),
                                ("Baseline", old_config, old_pack)):
        multi_user = config.get("multi_user")
        conversations = isinstance(multi_user, dict) and multi_user.get("conversations") is not None
        if config.get("custom_fixtures") and custom_fixture_checks_active(
            config.get("checks", []), conversations=conversations,
        ):
            if not isinstance(pack, dict) or not any(
                pack.get(key) for key in ("sha256", "custom_sha256", "hash", "content_hash")
            ):
                setting_reason(f"{label} custom fixtures have no recorded content hash.", "custom_fixtures_unhashed", side=label.lower())
    for key in ("run_location", "load_shape"):
        if key not in report.manifest or key not in baseline.manifest:
            setting_reason(f"Recorded {key} is missing; comparability is unknown.", "setting_missing", key, side=_missing_side(key in report.manifest, key in baseline.manifest))
        else:
            current, old = report.manifest[key], baseline.manifest[key]
            if key == "load_shape" and "max_requests" not in reached:
                current, old = ({name: setting for name, setting in shape.items()
                                 if name != "target_request_quotas"} if isinstance(shape, dict) else shape
                                for shape in (current, old))
            if current != old:
                setting_reason(f"{key} differs.", "setting_differs", key, current, old)
    return reasons


def _generator_saturated(report: RunReport, target: str) -> bool:
    records = [r for r in report.requests if r.target == target]
    return _timing_quality(report, target, records, TIMING_METRICS)["status"] == "client_delayed"


def _timing_quality(report, target, records, metrics):
    records = [record.model_copy(update={"scheduled_ms": record.workload.get("ready_ms")})
               if "multi_user" in record.check_ids else record for record in records]
    return qualify(records, report.observations.get("client_timing_health"),
                   timing_threshold([r for r in report.requests if r.target == target]), metrics,
                   legacy_max_lag_ms=report.observations.get("generator_max_lag_ms", 0))


def _valid_completion(record: RequestRecord, check: str | None) -> bool:
    if check == "multi_user":
        return _user_valid_completion(record)
    return request_outcome(record) == "ok"


_P95_MINIMUM_SAMPLES = 20
_TAIL_TIMING_METRICS = {f"{name.removesuffix('_ms')}_p95_ms": name
                        for name in ("latency_ms", "first_output_ms", "max_stream_gap_ms")}
# First-answer time split at half the prompt reused from cache; each is a cohort of first_output_ms.
_CACHE_SPLIT_METRICS = {"first_output_uncached_ms": "first_output_ms",
                        "first_output_cached_ms": "first_output_ms"}


def _split_prompt_work(record: RequestRecord) -> tuple[int, int] | None:
    """Resolve the processed and cached counts used to classify and qualify split rows."""
    processed = _uncached_input_tokens(record)
    cached = record.cached_prompt_tokens
    if _ordinary_timing_request(record) and (timing := qualified_prompt_timing(record)) is not None:
        if record.input_tokens == 0:
            # Zero usage is sufficient to qualify a directly reported zero cache count.
            if timing.processed_tokens not in (None, 0) or timing.cached_tokens not in (None, 0):
                return None
        else:
            counts = consistent_prompt_counts(record)
            if counts is None:
                return None
            if processed is None and timing.cached_tokens is not None and None not in counts:
                return counts
    return (processed, cached) if processed is not None else None


def _mostly_cached(work: tuple[int, int]) -> bool:
    """Whether at least half of the prompt was reused; templates alone often reuse a few tokens."""
    processed, cached = work
    return cached > 0 and cached >= processed


def _uses_arrival_clock(record: RequestRecord) -> bool:
    return (record.load_point or {}).get("pattern") in {"constant", "poisson", "bursts"}


def _request_clock(record: RequestRecord, *, first: bool) -> float | None:
    if "multi_user" in record.check_ids:
        return user_latency(record, first=first)
    if _uses_arrival_clock(record):
        return record.arrival_first_output_ms if first else record.arrival_elapsed_ms
    return record.first_output_ms if first else record.elapsed_ms


def _split_first_output(record: RequestRecord) -> float | None:
    if "multi_user" in record.check_ids:
        ready = record.workload.get("ready_ms")
        dispatch = record.dispatch_ms
        start = record.timing_start_ms if record.timing_start_ms is not None else dispatch
        if (type(ready) not in (int, float) or not math.isfinite(ready) or start is None
                or ready < 0 or not math.isfinite(start) or start < ready - WINDOW_TOLERANCE_MS
                or not qualified_first_output(record)):
            return None
        if dispatch is not None and (not math.isfinite(dispatch)
                or not ready - WINDOW_TOLERANCE_MS <= dispatch <= start + WINDOW_TOLERANCE_MS):
            return None
    elif _uses_arrival_clock(record):
        if (not arrival_clocks_consistent(record)
                or (record.first_output_ms is not None and not qualified_first_output(record))):
            return None
        # Missing clocks still leave lower bounds on the arrival durations.
        for arrival, transport in ((record.arrival_elapsed_ms, record.elapsed_ms),
                                   (record.arrival_first_output_ms, record.first_output_ms)):
            for minimum in (transport, record.dispatch_lag_ms):
                if arrival is not None and minimum is not None and (
                        not math.isfinite(minimum) or not 0 <= minimum <= arrival + WINDOW_TOLERANCE_MS):
                    return None
    first, total = (_request_clock(record, first=first) for first in (True, False))
    return first if total is not None and qualified_token_mark(first, total) else None


@dataclass
class _CacheSplitCohort:
    samples: dict[str, list[tuple[RequestRecord, float]]] = dataclass_field(default_factory=lambda: {
        metric: [] for metric in _CACHE_SPLIT_METRICS})
    reported: Counter[bool] = dataclass_field(default_factory=Counter)
    completions: int = 0
    measured: int = 0
    unknown: int = 0
    ambiguous_ids: Counter[str] = dataclass_field(default_factory=Counter)


def _cache_split_cohort(records, check, request_id_counts=None):
    cohort = _CacheSplitCohort()
    if request_id_counts is None:
        request_id_counts = Counter(record.id for record in records)
    # Grouping by check can repeat a record whose check membership is repeated.
    for record in {id(record): record for record in records}.values():
        if not _valid_completion(record, check):
            continue
        work = _split_prompt_work(record)
        first = _split_first_output(record)
        reuse = "cached" if work is not None and _mostly_cached(work) else "uncached"
        metric = f"first_output_{reuse}_ms"
        if not record.id.strip() or request_id_counts[record.id] != 1:
            if work is not None and first is not None:
                cohort.ambiguous_ids[metric] += 1
            continue
        cohort.completions += 1
        if work is not None:
            cohort.reported[_mostly_cached(work)] += 1
        if first is None:
            continue
        cohort.measured += 1
        if work is None:
            cohort.unknown += 1
            continue
        if record.input_tokens is None or record.cached_prompt_tokens is None:
            record = record.model_copy(update={"input_tokens": sum(work), "cached_prompt_tokens": work[1]})
        cohort.samples[metric].append((record, first))
    return cohort


def _cache_share_warning(current, old):
    """Compare the timed subset and valid completions with reported cache evidence."""
    measured = [Counter({
        True: len(cohort.samples["first_output_cached_ms"]),
        False: len(cohort.samples["first_output_uncached_ms"]),
    }) for cohort in (current, old)]
    reported = [cohort.reported for cohort in (current, old)]
    for population, counts in (("measured first answers", measured), ("valid completions", reported)):
        shares = [Fraction(mix[True], sum(mix.values())) for mix in counts if sum(mix.values())]
        if len(shares) == 2 and abs(shares[0] - shares[1]) > Fraction(1, 10):
            warning = (f"The share of mostly cached requests among {population} with known cache evidence changed from "
                       f"{float(shares[1]):.0%} to {float(shares[0]):.0%}. "
                       "Mostly cached and mostly uncached requests represent different populations across runs.")
            return warning
    return None


def _metric_values(records: list[RequestRecord], *, check: str | None = None,
                   timing_records: dict[str, list[RequestRecord]] | None = None,
                   cache_cohort: _CacheSplitCohort | None = None) -> dict[str, list[float]]:
    valid = [_valid_completion(record, check) for record in records]
    completed = [record for record, success in zip(records, valid) if success]

    def stream_gap(record):
        if check == "multi_user" and (record.output_tokens == 0 or record.completion_tokens == 0):
            return None
        return record.max_stream_gap_ms

    def timing_values(name, measure):
        values = []
        cohort = []
        for record in completed:
            if (value := measure(record)) is not None:
                values.append(value)
                if timing_records is not None:
                    cohort.append(record)
        if timing_records is not None:
            timing_records[name] = cohort
        return values

    timing = {
        "latency_ms": lambda r: _request_clock(r, first=False),
        "first_output_ms": lambda r: _request_clock(r, first=True),
        "max_stream_gap_ms": stream_gap,
        "output_tokens_per_second": lambda r: _rate(r) if "multi_user" not in r.check_ids else None,
        "generation_tokens_per_second": lambda r: r.generation_tokens_per_second,
    }
    values = {}
    for name, measure in timing.items():
        values[name] = timing_values(name, measure)
        if name == "first_output_ms":
            split = cache_cohort if cache_cohort is not None else _cache_split_cohort(records, check)
            for metric, samples in split.samples.items():
                values[metric] = [value for _, value in samples]
                if timing_records is not None:
                    timing_records[metric] = [record for record, _ in samples]
    return {
        "valid_completion_rate": [float(success) for success in valid],
        "error_rate": [float(_user_error(r) if check == "multi_user" else outcome in states.REQUEST_OUTCOME_ERRORS)
                       for r in records if (outcome := request_outcome(r)) == "ok"
                       or outcome in states.REQUEST_OUTCOME_ERRORS],
        "correctness_rate": [float(r.score) for r in records if r.score is not None],
        **values,
        **{tail: values[base] for tail, base in _TAIL_TIMING_METRICS.items()},
    }


def _stream_options_difference(current: list[RequestRecord], old: list[RequestRecord]) -> tuple[bool, str | None] | None:
    if not current or not old:
        return None

    def signature(record):
        if record.requested_stream_logprobs is not None and record.requested_stream_usage is not None:
            return record.requested_stream_logprobs, record.requested_stream_usage
        evidence = record.workload.get("token_evidence")
        if isinstance(evidence, dict):
            options = evidence.get("requested_logprobs"), evidence.get("requested_usage")
            if all(type(option) is bool for option in options):
                return options
        return None

    # Earlier reports could omit flags when the compatibility probe did not run.
    # Their exact outbound payload hash can attest matching options.
    known = {record.request_hash: options for cohort in (current, old) for record in cohort
             if record.stream and record.request_hash and (options := signature(record)) is not None}
    mixes = []
    for cohort in (current, old):
        counts = defaultdict(Counter)
        for record in cohort:
            if record.stream:
                shape = (record.fixture_id, (record.load_point or {}).get("shape"))
                counts[shape][signature(record) or known.get(record.request_hash)] += 1
        mixes.append(counts)
    results = []
    for shape in mixes[0].keys() & mixes[1].keys():
        cohorts = [mix[shape] for mix in mixes]
        sizes = [counts.total() for counts in cohorts]
        options = cohorts[0].keys() | cohorts[1].keys()
        if all(cohorts[0][option]*sizes[1] == cohorts[1][option]*sizes[0] for option in options):
            continue
        # Runs with equal mixes split into the same number of equal blocks per option.
        # Unrecorded options could be anything, so the mixes differ for certain only
        # when the recorded requests alone need more blocks than there are.
        blocks = math.gcd(*sizes)
        needed = sum(max(math.ceil(Fraction(counts[option]*blocks, size)) for counts, size in zip(cohorts, sizes))
                     for option in options - {None})
        results.append(_WORK_DIFFERS if needed > blocks else
                       _work_unrecorded(*[None not in counts for counts in cohorts]))
    return _combine_work(*results)


def _stream_options_reason(current: list[RequestRecord], old: list[RequestRecord]) -> str | None:
    if _stream_options_difference(current, old):
        return "Requested stream logprobs or usage options differ or lack matching evidence."
    return None


def _output_work(records: list[RequestRecord], *, check: str | None = None) -> dict[str, Any]:
    completed = [r for r in records if _valid_completion(r, check)]
    tokens = [r.output_tokens for r in completed if r.output_tokens is not None]
    return {
        "valid_completions": len(completed),
        "output_chars_p50": median([r.output_chars for r in completed]) if completed else None,
        "reported_output_tokens_p50": median(tokens) if tokens else None,
        "output_chars_p95": percentile([r.output_chars for r in completed], .95),
        "reported_output_tokens_p95": percentile(tokens, .95),
        "reported_token_samples": len(tokens),
    }


def _output_observations(check, scenario, current_work, old_work):
    observations = []
    for metric, value_key, sample_key in (
        ("output_tokens", "reported_output_tokens_p50", "reported_token_samples"),
        ("output_chars", "output_chars_p50", "valid_completions"),
    ):
        current_value, old_value = current_work.get(value_key), old_work.get(value_key)
        observations.append({"metric": metric, "check": check, "scenario": scenario,
            "current": current_value, "baseline": old_value, "aggregation": "median",
            "current_samples": current_work.get(sample_key), "baseline_samples": old_work.get(sample_key),
            "descriptive": True, "change_unit": "percent",
            "observed_delta": current_value - old_value if current_value is not None and old_value is not None else None,
            "observed_change": (current_value - old_value) * 100 / old_value
            if current_value is not None and old_value is not None and old_value > 0 else None})
    return observations


def _different_output_work(current: dict[str, Any], old: dict[str, Any], threshold: float) -> bool:
    for key in ("output_chars_p50", "reported_output_tokens_p50"):
        c, b = current[key], old[key]
        if c is not None and b is not None and c != b:
            if b == 0 or abs(c - b) * 100 / b > threshold:
                return True
    return False


def _output_tail_shifted(current: list[RequestRecord], old: list[RequestRecord], threshold: float,
                         *, check: str | None = None) -> bool:
    """Whether answer-length p95 moved by more than the threshold beyond sampling noise.

    A sample p95 of answer length is noisy at 20-60 samples, so a shift only counts when
    the bootstrap interval of the relative change also excludes zero.
    """
    for field in ("output_tokens", "output_chars"):
        values = [[getattr(r, field) for r in records if _valid_completion(r, check)
                   and getattr(r, field) is not None] for records in (current, old)]
        if min(map(len, values)) < _P95_MINIMUM_SAMPLES:
            continue
        c, b = (percentile(v, .95) for v in values)
        if c == b or b == 0 or abs(c - b) * 100 / b <= threshold:
            continue
        rng = random.Random(0)
        changes = []
        for _ in range(400):
            bc, bb = (percentile(rng.choices(v, k=len(v)), .95) for v in values)
            changes.append((bc - bb) * 100 / bb if bb else None)
        changes = [x for x in changes if x is not None]
        if changes and (percentile(changes, .025) > 0 or percentile(changes, .975) < 0):
            return True
    return False


_HIGHER_IS_BETTER = {"correctness_rate", "valid_completion_rate", "output_tokens_per_second",
                     "generation_tokens_per_second"}


def _aggregate(name: str, data: list[float]) -> float:
    if name.endswith("_rate"):
        return sum(data) / len(data)
    return percentile(data, .95) if name in _TAIL_TIMING_METRICS else median(data)


def _worsening_interval(name: str, current: list[float], old: list[float], scale: float,
                        assumed: tuple[list[float], list[float]]) -> list[float]:
    """Bootstrap the measured values; the assumed ones are not samples, so they stay fixed."""
    # Fixed seed makes re-rendering/repeating the same comparison reproducible.
    rng = random.Random(0)
    direction = -1 if name in _HIGHER_IS_BETTER else 1
    bootstrap = []
    for _ in range(400):
        c = _aggregate(name, rng.choices(current, k=len(current)) + assumed[0])
        b = _aggregate(name, rng.choices(old, k=len(old)) + assumed[1])
        bootstrap.append((c - b) * direction * scale)
    return [percentile(bootstrap, 0.025), percentile(bootstrap, 0.975)]


def _compare_metric(
    name: str, current: list[float], old: list[float], minimum: int, threshold: float,
    *, rate_threshold: float | None = None, assumed: tuple[list[float], list[float]] = ([], []),
) -> dict[str, Any]:
    """``assumed`` values stand in for unmeasured requests: they count in every result but the sample minimum."""
    result: dict[str, Any] = {
        "metric": name, "current_samples": len(current), "baseline_samples": len(old),
        "status": "inconclusive",
    }
    is_rate = name.endswith("_rate")
    is_tail = name in _TAIL_TIMING_METRICS
    if is_tail:
        minimum = max(minimum, _P95_MINIMUM_SAMPLES)
    current_value = _aggregate(name, current + assumed[0]) if current else None
    old_value = _aggregate(name, old + assumed[1]) if old else None
    result.update(current=current_value, baseline=old_value,
                  aggregation="mean" if is_rate else "p95" if is_tail else "median",
                  change_unit="percentage_points" if is_rate else "percent")
    if current_value is not None and old_value is not None:
        result["observed_delta"] = current_value - old_value
        result["observed_change"] = ((current_value - old_value) * 100 if is_rate else
                                     (current_value - old_value) * 100 / old_value if old_value > 0 else None)
    if min(len(current), len(old)) < minimum:
        result["reason"] = f"Needs at least {minimum} measured samples in each run."
        return result
    direction = -1 if name in _HIGHER_IS_BETTER else 1
    threshold = rate_threshold if is_rate and rate_threshold is not None else threshold
    # Rates use percentage points, avoiding undefined percentages for a zero baseline error rate.
    scale = 100 if is_rate else (100 / old_value if old_value > 0 else None)
    if scale is None:
        if current_value == old_value:
            result.update(status="pass", worsening=0, reason="Both measurements are zero.")
        else:
            result["reason"] = "A zero baseline does not support a relative timing comparison."
        return result
    worsening = (current_value - old_value) * direction * scale or 0.0
    low, high = _worsening_interval(name, current, old, scale, assumed)
    result.update(worsening=worsening, worsening_interval_95=[low, high], threshold=threshold)
    if worsening > 0 and low is not None and low >= threshold:
        result.update(status="fail", reason="Material worsening exceeds observed sample uncertainty.")
    elif high is not None and high <= threshold:
        result.update(status="pass", reason="No material worsening detected in these samples.")
    else:
        result["reason"] = "Sample variation crosses the material-regression threshold."
    return result


_GAIN_NOT_ESTABLISHED = (" The gain is not established: too few requests were measured, "
                         "or it depends on requests that were not.")


def _better_beyond_threshold(row: dict[str, Any]) -> bool:
    """Whether the whole interval is better than the baseline, by at least the regression threshold."""
    interval = row.get("worsening_interval_95")
    return bool(interval and row["worsening"] < 0 and interval[1] < 0 and interval[1] <= -row["threshold"])


def _gain_established(metric: str, current: tuple, old: tuple, minimum: int, threshold: float,
                      rate_threshold: float) -> bool:
    """Whether a better metric is an improvement, not a result of which requests were measured.

    Repeats the comparison on the work both runs set out to do, with every unmeasured request counted against
    the gain: the best result in the baseline, the worst in the current run. A run whose requests were all
    slower or equal can then never show a better timing. ``current`` and ``old`` come from ``_measured_for``."""
    # A question that neither run measured, such as one without an answer check, favors neither run.
    known = {record.fixture_id for _, measured, _, _ in (current, old) for record in measured}
    # Finite, so percentiles can interpolate, but beyond any real measurement.
    high = 1.0 if metric.endswith("_rate") else 1e15
    worst, best = (0.0, high) if metric in _HIGHER_IS_BETTER else (high, 0.0)
    assumed = tuple(
        [value] * (missing + sum(record.fixture_id in known for record in records) - len(measured))
        for value, (records, measured, _, missing) in ((worst, current), (best, old)))
    return _better_beyond_threshold(_compare_metric(
        metric, current[2], old[2], minimum, threshold, rate_threshold=rate_threshold, assumed=assumed))


def _shared_work(runs: tuple[RunReport, RunReport], target: str, check: str,
                 cohorts: tuple[list[RequestRecord], list[RequestRecord]]) -> list[tuple[list[RequestRecord], int]]:
    """Each run's requests within the work both runs set out to do, and how many of those it never sent.

    A planned request counts whatever stopped it. Traffic that repeats until its time is up has no plan, and
    a slower server reaches less of it, so only as many requests as both runs sent are compared."""
    first = cohorts[0][0]
    metrics = [next((item.metrics for item in run.checks if item.id == check and item.target == target), {})
               for run in runs]
    planned, repeats = [0, 0], False
    if check in {"sessions", "multi_user"}:
        users = [next((user for window in (values.get("multi_user") or {}).get("windows", [])
                       if window["id"] == cohort[0].workload.get("window_id")
                       for user in window["users"] if user["user_id"] == cohort[0].workload.get("user_id")), {})
                 for values, cohort in zip(metrics, cohorts)]
        if check == "sessions" or first.workload.get("session_id"):
            conversations = [user.get("conversations") or (values.get("sessions") or {}).get("sessions", [])
                             for user, values in zip(users, metrics)]
            # Starting a conversation plans all of its turns.
            started = [{(item["id"], turn) for item in items for turn in range(item["planned_turns"])}
                       for items in conversations]
            sent = [{(record.workload.get("session_id"), record.workload.get("turn_id")): record for record in cohort}
                    for cohort in cohorts]
            turns = started[0] & started[1] & (sent[0].keys() | sent[1].keys())
            return [([records[turn] for turn in records if turn in turns], len(turns - records.keys()))
                    for records in sent]
        planned = [(user.get("offer_accounting") or {}).get("planned") or 0 for user in users]
        repeats = not any(planned)
    else:
        # Load requests sent on a schedule are not compared here, so the rest repeat. Every other check sends a
        # fixed list in order, so a request is missing if only the other run sent it.
        repeats = check == "load" or first.scenario == "sustained"
    sizes = [len(cohort) for cohort in cohorts]
    count = min(sizes) if repeats else max(*planned, *sizes)
    return [(sorted(cohort, key=lambda record: (record.dispatch_ms is None, record.dispatch_ms or 0))[:count],
             max(0, count - len(cohort))) for cohort in cohorts]


def _measured_for(metric: str, work: tuple[list[RequestRecord], int], values: list[float],
                  timed: dict[str, list[RequestRecord]], *, check: str) -> tuple:
    """(requests, measured requests, measured values, requests never sent) behind one metric.

    ``work`` comes from ``_shared_work``; ``values`` and ``timed`` cover the whole result group."""
    records, missing = work
    if metric == "correctness_rate":
        measured = [record for record in records if record.score is not None]
        return records, measured, [float(record.score) for record in measured], missing
    if metric.endswith("_rate"):
        # An exhausted output budget is a measured invalid response, but is left out of the error rate.
        unmeasured = states.REQUEST_OUTCOME_EXCLUDED - (
            {"budget_exhausted"} if metric == "valid_completion_rate" else set())
        measured = [record for record in records if request_outcome(record) not in unmeasured]
        return records, measured, _metric_values(measured, check=check)[metric], missing
    shared = {id(record) for record in records}
    measured = [(record, value) for record, value in zip(timed[_TAIL_TIMING_METRICS.get(metric, metric)], values)
                if id(record) in shared]
    return records, [record for record, _ in measured], [value for _, value in measured], missing


_LOAD_POINT_FIELDS = ("type", "workload", "shape", "pattern", "level", "rate", "bursts")


def _load_work_comparison(current, old, *, compare_stream_options=True):
    if not current or not old:
        return "Request samples are absent from one run.", False
    modes = [{point.get("interference_mode") or "long_input_during_short"
              for record in records if (point := record.load_point or {}).get("pattern") == "interference"
              or point.get("type") == "interference" or point.get("interference_mode") is not None}
             for records in (current, old)]
    if modes[0] != modes[1]:
        return "Interference modes differ.", False
    cohorts = []
    for records in (current, old):
        groups = defaultdict(list)
        for record in records:
            groups[(record.load_point or {}).get("shape")].append(record)
        cohorts.append(groups)
    if set(cohorts[0]) != set(cohorts[1]):
        return "Result-group shapes differ.", False
    mix_changed = any(abs(Fraction(len(cohorts[0][shape]), len(current))
                          - Fraction(len(cohorts[1][shape]), len(old))) > Fraction(1, 10)
                      for shape in cohorts[0])
    for shape in cohorts[0]:
        paired = [groups[shape] for groups in cohorts]
        calibrated = all(r.workload.get("input_preparation", {}).get("target_tokens") is not None
                         for records in paired for r in records)
        counts = []
        for records in paired:
            identities = []
            for record in records:
                preparation = record.workload.get("input_preparation", {})
                input_identity = (("target_tokens", preparation["target_tokens"], tuple(
                                   (name, name in preparation, json.dumps(preparation.get(name), sort_keys=True))
                                   for name in ("method", "tokenizer", "chat_template", "count_scope", "token_count_scope", "encoding")))
                                  if calibrated else ("input_chars", record.input_chars))
                identities.append((record.fixture_id, record.requested_max_tokens, record.stream, input_identity))
            counts.append(Counter(identities))
        if set(counts[0]) != set(counts[1]):
            fields = [name for index, name in enumerate(("fixtures", "requested output caps", "streaming", "input identities"))
                      if {key[index] for key in counts[0]} != {key[index] for key in counts[1]}]
            return "Requested work differs: " + (", ".join(fields) or "work identity combinations") + ".", False
        mix_changed |= any(abs(Fraction(counts[0][key], len(paired[0]))
                               - Fraction(counts[1][key], len(paired[1]))) > Fraction(1, 10)
                           for key in counts[0])
    return _stream_options_reason(current, old) if compare_stream_options else None, mix_changed


def _load_work_difference(current, old):
    if not current or not old:
        return _work_unrecorded(bool(current), bool(old))
    if any(_load_work_comparison(current, old, compare_stream_options=False)):
        return _WORK_DIFFERS
    return _stream_options_difference(current, old)


def _input_work_changed(current, old, threshold, *, include_tail=False, compare_zero_baseline=False):
    cohorts = [[r.input_tokens for r in records if request_outcome(r) == "ok" and r.input_tokens is not None]
               for records in (current, old)]
    quantiles = (.5, .95) if include_tail else (.5,)
    for quantile in quantiles:
        current_input, old_input = (percentile(values, quantile) for values in cohorts)
        if compare_zero_baseline and old_input == 0 and current_input is not None and current_input > 0:
            return True
        if (current_input is not None and old_input is not None and old_input > 0
                and abs(current_input - old_input)*100/old_input > threshold):
            return True
    return False


def _work_samples_changed(lengths, threshold):
    if not all(lengths):
        return _work_unrecorded(*map(bool, lengths))
    # A missing count could be anything from zero up. The medians differ for certain
    # only when they stay apart for every value it could have.
    lowest, highest = ([median([missing if value is None else value for value in values]) for values in lengths]
                       for missing in (0, float_info.max))
    if max(lowest) > min(highest) * (1 + threshold / 100):
        return _WORK_DIFFERS
    return (_work_unrecorded(*[None not in values for values in lengths])
            or (_WORK_DIFFERS if _length_mix_differs(lengths, threshold) else None))


def _measured_token_work_changed(current, old, threshold, measure):
    return _work_samples_changed([[measure(record) for record in cohort] for cohort in (current, old)], threshold)


def _uncached_input_work_changed(current, old, threshold):
    if not any((r.cached_prompt_tokens or 0) > 0 for cohort in (current, old) for r in cohort):
        return None
    return _measured_token_work_changed(current, old, threshold, _uncached_input_tokens)


def _split_histories_unmatched(current, old, check):
    """Standalone sessions compare actual histories. Multi-user matching uses logical turns."""
    histories = [r for records in (current, old) for r in records
                 if check == "sessions" or r.workload.get("mode") == "live"]
    if any(not (r.request_hash or "").strip() for r in histories):
        return True
    return bool(histories) and check != "multi_user" and (
        Counter(r.request_hash for r in current) != Counter(r.request_hash for r in old))


def _live_position(record):
    """A live turn's logical position, or None when it is not recorded validly."""
    sequence, turn = (record.workload.get(key) for key in ("conversation_sequence", "turn_id"))
    if type(sequence) is not int or sequence < 1 or type(turn) is not int or turn < 0:
        return None
    return sequence, turn


def _live_input_work_changed(current, old, threshold, *, compare_output=False):
    """Match generated history at each repeated conversation's logical turn."""
    def output_work(record):
        return record.output_tokens, _total_generated_tokens(record), record.output_chars

    def differs(latest, previous):
        return (latest is not None and previous is not None
                and abs(latest - previous)*100 > previous*threshold)

    live = [[record for record in records if not record.intentional and record.workload.get("mode") == "live"]
            for records in (current, old)]
    if not any(live):
        return None
    histories = []
    for turns in live:
        repeats = Counter(map(_live_position, turns))
        histories.append({position: record for record in turns
                          if (position := _live_position(record)) is not None and repeats[position] == 1})
    shared = histories[0].keys() & histories[1].keys()
    for position in shared:
        latest, previous = (history[position] for history in histories)
        if (latest.request_hash and previous.request_hash and latest.request_hash != previous.request_hash
                or differs(latest.input_tokens, previous.input_tokens)
                or compare_output and any(map(differs, output_work(latest), output_work(previous)))):
            return _WORK_DIFFERS
    unrecorded = _work_unrecorded(*[
        all(record.request_hash and record.input_tokens is not None for record in turns)
        and not (compare_output and any(None in output_work(history[position]) for position in shared))
        for turns, history in zip(live, histories)])
    # Turns can only be matched further when both runs record every position.
    if unpositioned := _work_unrecorded(*[bool(records) and len(history) == len(turns)
                                          for records, turns, history in zip((current, old), live, histories)]):
        return _combine_work(unpositioned, unrecorded)

    positions = [sorted(history) for history in histories]
    common = min(map(len, positions))
    if not common or positions[0][:common] != positions[1][:common]:
        return _WORK_DIFFERS
    if len(positions[0]) == len(positions[1]):
        return unrecorded

    # An extra exact-recall repetition has a fresh marker. Other extra turns
    # need a witnessed repetition of the same history and actual work.
    def observed_turn(turn, record):
        return turn, record.fixture_id, record.request_hash or None, record.input_tokens, *output_work(record)

    def fields(turn):
        return tuple(index for index, value in enumerate(turn) if value is not None)

    results = [unrecorded]
    shorter, longer = sorted(histories, key=len)
    # Witnesses that record the same fields can be looked up together by those fields.
    witnesses = defaultdict(set)
    for (_, turn), record in shorter.items():
        if _user_valid_completion(record):
            witness = observed_turn(turn, record)
            witnesses[fields(witness)].add(witness)

    @cache
    def witnessed(recorded, compared):
        return {tuple(witness[index] for index in compared) for witness in witnesses[recorded]}

    for (sequence, turn), record in longer.items():
        if (sequence, turn) in shorter:
            continue
        extra = observed_turn(turn, record)
        completed = _user_valid_completion(record)
        recall = completed and record.workload.get("task_type") == "exact_repeat" and record.score is True
        candidates = []  # whether each kind of witness this turn could repeat is fully recorded
        for recorded in witnesses if completed and not recall else ():
            compared = tuple(index for index in recorded if extra[index] is not None)
            if tuple(extra[index] for index in compared) in witnessed(recorded, compared):
                candidates.append(len(recorded) == len(extra))
        if None not in extra and (recall or True in candidates):
            continue
        if completed and not recall and not candidates:
            return _WORK_DIFFERS
        # Only this turn and the turns it could still match decide which run lacks evidence.
        results.append(_work_unrecorded(*[None not in extra if history is longer else all(candidates)
                                          for history in histories]) or _WORK_DIFFERS)

    cohorts = []
    for history in histories:
        turns = defaultdict(list)
        for (_, turn), record in history.items():
            turns[turn].append(record)
        cohorts.append(turns)
    if cohorts[0].keys() != cohorts[1].keys():
        return _WORK_DIFFERS
    measures = (lambda r: r.input_tokens, lambda r: r.output_tokens, _total_generated_tokens)
    if compare_output:
        measures += (lambda r: r.output_chars,)
    for turn in cohorts[0]:
        for measure in measures:
            lengths = [[measure(record) for record in turns[turn]] for turns in cohorts]
            results.append(_work_unrecorded(*[None not in values for values in lengths])
                           or (_WORK_DIFFERS if _length_mix_differs(lengths, threshold) else None))
    return _combine_work(*results)


def _fixed_generation_work_changed(current, old, threshold):
    # Fixed fixtures identify logical turns across repetitions. Compare known
    # totals for each turn so heavier and lighter turns cannot cancel out.
    cohorts = []
    for records in (current, old):
        turns = defaultdict(list)
        for record in records:
            if record.workload.get("session_id") and record.workload.get("mode") == "fixed":
                turns[record.fixture_id].append(_total_generated_tokens(record))
        cohorts.append(turns)
    latest, previous = cohorts
    return any(_length_mix_differs([latest[turn], previous[turn]], threshold)
               for turn in latest.keys() & previous.keys())


def _comparable_user_timing_miss(current, old, user, failed_criteria, threshold, obstacles):
    """Qualify a deadline miss against the same turn in the accepted run.

    ``obstacles`` collects the work comparison that disqualified each miss.
    """
    def comparable_attempts():
        difference = _combine_work(_load_work_difference(current, old),
                                   _live_input_work_changed(current, old, threshold, compare_output=True))
        obstacles.append(difference)
        return not difference

    def turn_key(record):
        mode = record.workload.get("mode")
        sequence = record.workload.get("conversation_sequence")
        turn = record.workload.get("turn_id")
        if type(sequence) is int and sequence > 0:
            if mode == "fixed":
                # The fixed fixture identifies the turn even in older records.
                return mode, sequence, record.fixture_id
            if mode == "live" and type(turn) is int and turn >= 0:
                return mode, sequence, record.fixture_id, turn
        return None

    quality = user.get("timing_quality")
    affected_metrics = quality.get("affected_metrics") if isinstance(quality, dict) else None
    if not isinstance(affected_metrics, dict):
        return comparable_attempts()

    previous_turns = defaultdict(list)
    for record in old:
        if key := turn_key(record):
            previous_turns[key].append(record)

    checked_miss = False
    fallback_miss = False
    for name, first, metric in (("max_first_answer_ms", True, "first_output_ms"),
                                ("max_completion_ms", False, "latency_ms")):
        if name not in failed_criteria:
            continue
        criterion = user["criteria"][name]
        limit = criterion.get("limit")
        fallback_miss |= bool(criterion.get("pending_breach"))
        affected_ids = affected_metrics.get(metric)
        if (type(limit) not in {int, float} or not 0 < limit < math.inf
                or not isinstance(affected_ids, list) or not all(isinstance(item, str) for item in affected_ids)):
            fallback_miss = True
            continue
        affected = set(affected_ids)
        for record in current:
            error = _user_error(record)
            if not error:
                # Cancelled attempts cannot establish a completed-turn timing violation.
                if record.status == "cancelled" or record.id in affected:
                    continue
                value = user_latency(record, first)
                if value is None or value <= limit:
                    continue
            checked_miss = True
            key = turn_key(record)
            if key is None:
                if error or not _fixed_generation_work_changed([record], old, threshold):
                    fallback_miss = True
                else:
                    obstacles.append(_WORK_DIFFERS)
                continue
            previous = previous_turns.get(key, [])
            if len(previous) != 1:
                obstacles.append(_work_unrecorded(True, False))
                continue
            if key[0] == "fixed":
                turn_difference = _WORK_DIFFERS if (
                    _input_work_changed([record], previous, threshold)
                    or not error and _fixed_generation_work_changed([record], previous, threshold)) else None
            elif error and record.input_tokens is None:
                # An unsuccessful turn can miss the criterion without producing usage.
                hashes = [record.request_hash, previous[0].request_hash]
                turn_difference = (_WORK_DIFFERS if all(hashes) and hashes[0] != hashes[1] else
                                   _work_unrecorded(bool(hashes[0]), hashes[1] and previous[0].input_tokens is not None))
            else:
                turn_difference = _live_input_work_changed([record], previous, threshold, compare_output=not error)
            difference = _combine_work(_load_work_difference([record], previous), turn_difference)
            if not difference:
                return True
            obstacles.append(difference)
    # Pending admission and legacy summaries can lack an observed turn to match.
    return (fallback_miss or not checked_miss) and comparable_attempts()


def _load_not_delivered(point):
    # A higher-priority failure can own reason_code despite missing concurrency.
    # The flag applies only to concurrent points; older reports may omit it.
    return bool(point and (point.get("reason_code") == "load_not_delivered"
                          or (point.get("pattern") == "concurrent"
                              and point.get("load_qualified") is False)))


def _server_limited_text(point):
    # Same wording as the load verdict; a saved report cannot name the engine.
    from .check_verdicts import delivery_phrase
    return (f"{delivery_phrase(point.get('delivery_cause'), point.get('server_evidenced_concurrency'))} "
            f"at {point['level']} requested concurrent requests")


def _server_limited_load(point):
    # Same evidence rule as the load verdict (load_test.delivery_cause).
    from .load_test import SERVER_LIMITED
    return bool(_load_not_delivered(point) and point.get("delivery_cause") in SERVER_LIMITED
                and not point.get("concurrency_reason"))


_GRADING_DIFFERS = "Answer grading rules differ between the runs."


def _changed_grading(report: RunReport, baseline: RunReport) -> tuple[set[str], str]:
    """Scorers whose grading revision differs, and the run with the older one. Unrecorded revisions are 1."""
    current, old = (run.manifest.get("grading_versions", {}) for run in (report, baseline))
    changed = {scorer for scorer in current.keys() | old.keys() if current.get(scorer, 1) != old.get(scorer, 1)}
    older = "current" if any(current.get(scorer, 1) < old.get(scorer, 1) for scorer in changed) else "baseline"
    return changed, older


def _grades_differ(changed: set[str], records: list[RequestRecord]) -> bool:
    """Whether any of these grades came from a scorer whose revision differs between the runs."""
    return any(record.score is not None and (evaluation := record.evaluation) is not None
               and (evaluation.scorer in changed
                    or evaluation.must_not_contain is not None and "none" in changed)
               for record in records)


def _compare_load_tests(
    report: RunReport, baseline: RunReport, target: str, reasons: list[str],
) -> dict[str, Any] | None:
    """Compare established acceptance separately from statistical metric sampling."""
    def metrics(run):
        return next((check.metrics for check in run.checks
                     if check.id == "load" and check.target == target
                     and check.metrics.get("points")), None)

    current, old = metrics(report), metrics(baseline)
    if current is None and old is None:
        return None
    result = {
        "status": "inconclusive", "reason": "", "points": [], "summary_counts": {}, "unmatched_levels": 0,
        "current_highest_accepted": (current or {}).get("highest_accepted", []),
        "baseline_highest_accepted": (old or {}).get("highest_accepted", []),
        "method": "Matched workload, source, traffic pattern, overlays and tested level/rate; "
                  "qualification outcomes are distinct from statistical metric comparisons.",
    }
    if reasons:
        result["reason"] = "Load test comparison is unavailable: " + " ".join(reasons)
        return result
    if report.manifest.get("timing_measurement_version", 1) != baseline.manifest.get("timing_measurement_version", 1):
        result["reason"] = "Client timing measurement boundaries differ; rerun the baseline."
        return result
    if all(value.get("points") and all(point.get("pattern") == "interference" for point in value["points"])
           for value in (current or {}, old or {})):
        return None

    def points(value):
        indexed = {}
        for point in (value or {}).get("points", []):
            if point.get("pattern") == "interference":
                continue
            bursts = point.get("bursts")
            burst_key = frozenset(bursts.items()) if isinstance(bursts, dict) else bursts
            key = (*[point.get(name) for name in _LOAD_POINT_FIELDS if name != "bursts"], burst_key)
            indexed[key] = point
        return indexed

    def incomplete(point):
        for field, message in (("not_run", "test was not run"), ("cut_short", "test was cut short"),
                               ("schedule_overflow", "planned schedule overflowed"),
                               ("not_sent", "scheduled requests were not sent"), ("cancelled", "requests were cancelled")):
            if point.get(field):
                return message
        if point.get("scheduled") is not None and point["scheduled"] != point.get("dispatched"):
            return "dispatched requests do not cover the schedule"
        if not point.get("dispatched"):
            return "no requests were dispatched"
        return None

    def acceptance(point):
        if not point:
            return states.LOAD_ACCEPTANCE_NOT_ESTABLISHED
        if point.get("status") == "fail":
            return "fail"
        if incomplete(point):
            return states.LOAD_ACCEPTANCE_NOT_ESTABLISHED
        if _server_limited_load(point):
            return "fail"
        if (point.get("status") == "pass" and point.get("groups")
                and all(group.get("status") in {"pass", "fail"} for group in point["groups"])):
            return "pass"
        return states.LOAD_ACCEPTANCE_NOT_ESTABLISHED

    def records_for(run, point):
        # Local preparation failures still identify requested work, but were never dispatched.
        references = point.get("request_ids", [])
        ids = set(references)
        records = [r for r in run.requests if r.target == target and r.id in ids]
        if len(ids) != len(references) or len(records) != len(ids) or {r.id for r in records} != ids:
            return None
        if dispatched_count(records) != point.get("dispatched", 0):
            return None
        # Rounded point IDs in older reports could pool requests from distinct
        # rates. Filtering out those requests cannot repair the saved verdict.
        rate = point.get("rate")
        if rate is not None and any((r.load_point or {}).get("rate") not in (None, rate) for r in records):
            return None
        return records

    def snapshot(run, point):
        if point is None:
            return None
        records = records_for(run, point)
        groups = point.get("groups", [])
        settings = run.manifest.get("effective_checks", {}).get("load", {})
        required = point.get("required")
        if required is None:
            required = next((g["required"] for g in groups if g.get("required") is not None),
                            settings.get("pass_criteria", {}).get("min_valid_responses"))
        if required is None:
            required = run.manifest.get("config", {}).get("load_test", {}).get("pass_criteria", {}).get("min_valid_responses")
        valid = point.get("valid")
        if valid is None and records is not None:
            valid = sum(request_outcome(r) == "ok" for r in records)
        return {**{name: point.get(name) for name in (
            "id", "type", "workload", "shape", "pattern", "level", "rate", "bursts",
            "status", "reason", "reason_code", "dispatched", "scheduled", "not_sent", "cancelled",
            "cut_short", "not_run", "server_evidenced_concurrency", "client_mean_inflight", "concurrency_reason")},
            "valid": valid, "required": required,
            "groups": [{name: group.get(name) for name in ("shape", "status", "reason_code", "reason")}
                       for group in groups]}

    def explanation(point, evidence):
        structural = incomplete(point)
        detail = structural if point.get("status") == "pass" and structural else point.get("reason")
        code = point.get("reason_code")
        if not detail or (point.get("status") == "pass" and code == "criteria_met"):
            if structural:
                detail = structural
            elif code and code != "criteria_met":
                detail = code.replace("_", " ")
            else:
                detail = "point reported failure" if point.get("status") == "fail" else "result-group evidence is incomplete"
        text = detail.rstrip(".") + (f" ({code})" if code and code != "criteria_met" else "")
        if code == "insufficient_responses" and evidence.get("valid") is not None and evidence.get("required") is not None:
            text += f"; {evidence['valid']} valid responses; {evidence['required']} required"
        return text

    def server_reason(point):
        return _server_limited_text(point)

    def without_grades(run, point, shapes):
        """The point's verdict once groups in these shapes lose results that rest on their grades."""
        settings = run.manifest.get("effective_checks", {}).get("load") or run.manifest["config"].get("load_test") or {}
        graded_pass = settings.get("pass_criteria", {}).get("min_correct_percent", 100) > 0
        groups = point.get("groups", [])
        kept = [group for group in groups if group["shape"] not in shapes or not (
            group["status"] == "pass" and graded_pass or group.get("reason_code") == "correctness")]
        if len(kept) == len(groups) or point.get("status") not in {"pass", "fail"}:
            return point
        failure = next((group for group in kept if group["status"] == "fail"), None)
        if failure:
            return {**point, "reason": failure.get("reason"), "reason_code": failure.get("reason_code")}
        return {**point, "status": "inconclusive", "reason": _GRADING_DIFFERS, "reason_code": "grading_differs"}

    changed_grading, _ = _changed_grading(report, baseline)
    current_points, old_points = points(current), points(old)
    for cohort in dict.fromkeys([*old_points, *current_points]):
        point, previous = current_points.get(cohort), old_points.get(cohort)
        before, after = acceptance(previous), acceptance(point)
        row = {
            "current": snapshot(report, point), "baseline": snapshot(baseline, previous),
            "status": "inconclusive", "acceptance_change": states.LOAD_ACCEPTANCE_NOT_ESTABLISHED, "reason": "",
            "baseline_acceptance": before, "current_acceptance": after,
            "evidence_ids": (point or {}).get("request_ids", []),
        }
        if point is None or previous is None:
            side = "current" if point is None else "baseline"
            row.update(acceptance_change=(states.LOAD_ACCEPTANCE_NOT_TESTED_IN_CURRENT if side == "current"
                                          else states.LOAD_ACCEPTANCE_NOT_TESTED_IN_BASELINE), reason=f"This level was not tested in the {side}.",
                       unmatched=f"Not tested in the {side} run.")
        else:
            current_work, old_work = records_for(report, point), records_for(baseline, previous)
            work_reason, mix_changed, work_difference = None, False, None
            if current_work is None or old_work is None:
                work_reason = "Dispatched request metadata is incomplete."
                work_difference = _work_unrecorded(current_work is not None, old_work is not None)
            elif current_work and old_work:
                work_reason, mix_changed = _load_work_comparison(current_work, old_work)
                work_difference = _load_work_difference(current_work, old_work)
            current_shapes = {g["shape"] for g in point.get("groups", [])}
            old_shapes = {g["shape"] for g in previous.get("groups", [])}
            if current_shapes and old_shapes and current_shapes != old_shapes:
                work_reason, work_difference = "Result-group shapes differ.", _WORK_DIFFERS
            if not work_reason and changed_grading:
                shapes = {shape for shape in current_shapes | old_shapes if _grades_differ(
                    changed_grading, [r for r in current_work + old_work if (r.load_point or {}).get("shape") == shape])}
                recorded = before, after
                previous, point = without_grades(baseline, previous, shapes), without_grades(report, point, shapes)
                before, after = acceptance(previous), acceptance(point)
                row.update(baseline_acceptance=before, current_acceptance=after)
                if (before, after) != recorded:
                    row.update(reason_code="grading_differs", unmatched=_GRADING_DIFFERS)
            if work_reason:
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_WORK_CHANGED, reason=work_reason,
                           comparability=states.BASELINE_NOT_COMPARABLE if work_difference == _WORK_DIFFERS
                           else states.BASELINE_UNKNOWN)
            elif before == "pass" and after == "pass":
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_UNCHANGED_ACCEPTED, status="pass", reason="This tested load remains accepted.")
            elif before == "fail" and after == "fail":
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_UNCHANGED_NOT_ACCEPTED, reason="Still not accepted; baseline: " + explanation(previous, row["baseline"]) + "; current: " + explanation(point, row["current"]) + ".")
            elif before == "pass" and after == "fail":
                reason = ("No longer accepted: " + server_reason(point) + "." if point.get("status") != "fail" and _server_limited_load(point)
                          else "This previously acceptable tested load now fails; current: " + explanation(point, row["current"]) + ".")
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_LOST, status="fail", reason=reason)
            elif before == "fail" and after == "pass":
                reason = ("Newly accepted: baseline " + server_reason(previous) + "."
                          if previous.get("status") != "fail" and _server_limited_load(previous) else "Newly accepted; baseline: " + explanation(previous, row["baseline"]) + ".")
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_GAINED, status="pass", reason=reason)
            elif after == "pass":
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_ACCEPTED_BASELINE_NOT_ESTABLISHED, reason="Accepted now; not established in baseline; baseline: " + explanation(previous, row["baseline"]) + ".")
            elif before == "pass":
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_CURRENT, reason="Preservation is unverified; current: " + explanation(point, row["current"]) + ".")
            elif before == states.LOAD_ACCEPTANCE_NOT_ESTABLISHED and after == "fail":
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_BASELINE, reason="No loss is established; baseline: " + explanation(previous, row["baseline"]) + "; current: " + explanation(point, row["current"]) + ".")
            else:
                row["reason"] = "Acceptance is not established; baseline: " + explanation(previous, row["baseline"]) + "; current: " + explanation(point, row["current"]) + "."
            if mix_changed and row["acceptance_change"] in {states.LOAD_ACCEPTANCE_GAINED, states.LOAD_ACCEPTANCE_LOST}:
                row.update(acceptance_change=states.LOAD_ACCEPTANCE_WORK_CHANGED, status="inconclusive",
                           comparability=states.BASELINE_NOT_COMPARABLE,
                           reason="Request mix shifted by more than 10 percentage points; acceptance change is not attributable.")
            if work_reason:
                row["unmatched"] = work_reason
            elif bool(point.get("dispatched")) != bool(previous.get("dispatched")):
                row["unmatched"] = f"No requests were sent in the {'baseline' if point.get('dispatched') else 'current'} run."
            elif mix_changed and not before == after == "pass":
                row["unmatched"] = "Request mix shifted by more than 10 percentage points."
        # A gain or loss is already decided. Only a baseline whose records confirm it sent nothing leaves no level to verify.
        # Different grading rules are a target reason, with their own advice.
        if (row.get("unmatched") not in {None, _GRADING_DIFFERS} and row["status"] == "inconclusive" and previous
                and (previous.get("dispatched") or records_for(baseline, previous) is None)):
            result["unmatched_levels"] += 1
        result["points"].append(row)
    counts = Counter(row["acceptance_change"] for row in result["points"])
    result["summary_counts"] = {states.LOAD_ACCEPTANCE_GAINED: counts[states.LOAD_ACCEPTANCE_GAINED], states.LOAD_ACCEPTANCE_LOST: counts[states.LOAD_ACCEPTANCE_LOST], **counts}
    unverified = any(row["baseline_acceptance"] == "pass" and row["acceptance_change"] in {
        states.LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_CURRENT, states.LOAD_ACCEPTANCE_NOT_TESTED_IN_CURRENT, states.LOAD_ACCEPTANCE_WORK_CHANGED} for row in result["points"])
    if counts[states.LOAD_ACCEPTANCE_LOST]:
        result["status"] = "fail"
    elif unverified or result["unmatched_levels"]:
        result["status"] = "inconclusive"
    elif counts[states.LOAD_ACCEPTANCE_UNCHANGED_ACCEPTED] or counts[states.LOAD_ACCEPTANCE_GAINED]:
        result["status"] = "pass"
    else:
        result["reason_code"] = "no_accepted_baseline"
    labels = {states.LOAD_ACCEPTANCE_GAINED: "tested load(s) newly accepted", states.LOAD_ACCEPTANCE_LOST: "lost",
              states.LOAD_ACCEPTANCE_UNCHANGED_ACCEPTED: "still accepted", states.LOAD_ACCEPTANCE_UNCHANGED_NOT_ACCEPTED: "still not accepted",
              states.LOAD_ACCEPTANCE_ACCEPTED_BASELINE_NOT_ESTABLISHED: "accepted now (baseline not established)",
              states.LOAD_ACCEPTANCE_NOT_ESTABLISHED: "not established", states.LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_BASELINE: "not established in baseline",
              states.LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_CURRENT: "not established in current", states.LOAD_ACCEPTANCE_NOT_TESTED_IN_BASELINE: "not tested in baseline",
              states.LOAD_ACCEPTANCE_NOT_TESTED_IN_CURRENT: "not tested in current", states.LOAD_ACCEPTANCE_WORK_CHANGED: "work changed"}
    summary = []
    for change, label in labels.items():
        if change in {states.LOAD_ACCEPTANCE_GAINED, states.LOAD_ACCEPTANCE_LOST} or counts[change]:
            text = f"{counts[change]} {label}"
            if change in {states.LOAD_ACCEPTANCE_GAINED, states.LOAD_ACCEPTANCE_LOST} and counts[change]:
                text += " (" + ", ".join(_comparison_load_label(row["current"] or row["baseline"])
                                         for row in result["points"] if row["acceptance_change"] == change) + ")"
            summary.append(text)
    result["reason"] = "; ".join(summary) + "."
    if unverified:
        result["reason"] += " Preservation of previously accepted load is unverified."
    if result["unmatched_levels"]:
        result["reason"] += (f" {result['unmatched_levels']} load level(s) could not be matched between the runs. Rerun both with matching "
                             "requests to compare them; longer load windows help saved prompts match.")
    if result.get("reason_code") == "no_accepted_baseline":
        result["reason"] += " No accepted baseline level can be assessed."
    return result



def _user_measurements(report: RunReport, target: str) -> dict[tuple, tuple[dict, dict]]:
    summary = next((check.metrics.get("multi_user", {}) for check in report.checks
                    if check.id == "multi_user" and check.target == target), {})
    return {(window["scenario"], window["population"], user["profile"], user["user_id"],
             window.get("role") or "", window.get("trigger") or "", window.get("heavy_profile") or "",
             user.get("cohort") or ""): (window, user)
            for window in summary.get("windows", []) if window.get("phase") == "measurement"
            for user in window.get("users", [])}


def _scheduled_user_slot_changes(report, baseline, target):
    def scheduled_windows(run):
        config = run.manifest.get("config", {})
        fallback = config.get("concurrency") or config.get("default_concurrency", 4)
        return {window["id"]: (window, window.get("max_in_flight") or fallback)
                for check in run.checks if check.id == "multi_user" and check.target == target and check.required
                for window in check.metrics.get("multi_user", {}).get("windows", [])
                if window.get("phase") == "measurement" and window.get("scenario") in {"arrivals", "recovery"}}

    current, old = scheduled_windows(report), scheduled_windows(baseline)
    changes = {}
    for window_id in sorted(current.keys() & old.keys()):
        window, bound = current[window_id]
        previous, old_bound = old[window_id]
        if bound == old_bound or not any(item.get("slot_limit_reached")
                or item.get("offer_accounting", {}).get("dropped_local") for item in (window, previous)):
            continue
        reason = (f"Multi-user window {window_id} used {bound} available slots versus {old_bound} in the baseline. "
                  "At least one run dropped scheduled offers at its slot limit.")
        changes.setdefault(window_id, reason)
        if window["scenario"] == "recovery":
            for phase, _ in current.values():
                if phase["scenario"] == "recovery" and phase["population"] == window["population"]:
                    changes.setdefault(phase["id"], reason)
    return changes


def _user_scenario_evidence(window: dict, user_id: str) -> dict:
    if window.get("scenario") == "recovery" and window.get("role") == "lighter":
        evidence = window.get("recovery") or {"status": "inconclusive", "qualified": False}
        return next((user for user in evidence.get("users", []) if user.get("user_id") == user_id), evidence)
    if window.get("scenario") == "noisy_neighbors" and window.get("role") == "probe":
        evidence = window.get("interference") or {"status": "inconclusive", "qualified": False}
        return next((user for user in evidence.get("users", []) if user.get("user_id") == user_id), evidence)
    if window.get("scenario") == "cancellation":
        evidence = window.get("cancellation") or {}
        if user_id != (evidence.get("selected_user_id") or window.get("selected_user_id")):
            return {}
        qualified = (evidence.get("status") in {"pass", "fail"}
                     and not (window.get("cut_short") or window.get("drain_reason"))
                     and all(evidence.get(name, {}).get("status") == "pass"
                             for name in ("cancellation", "peer_continuation"))
                     and evidence.get("followup", {}).get("status") in {"pass", "fail"})
        return {**evidence, "status": evidence.get("status", "inconclusive"), "qualified": qualified}
    return {}


def _cancellation_evidence_ids(evidence: dict, records: dict[str, RequestRecord]) -> list[str]:
    return list(dict.fromkeys(rid for name in ("cancellation", "peer_continuation", "followup")
                              for rid in evidence.get(name, {}).get("request_ids", []) if rid in records))


def _reports_cache_reuse(*runs):
    return any(record.cached_prompt_tokens for records in runs for record in records.values()
               if record.workload.get("scenario") == "noisy_neighbors")


def _unestablished_interference_work(evidence, records, cache_reported):
    """Logical short work whose matched pairs or overlaps lack evidence. None stands for any work."""
    unresolved = evidence.get("unresolved_probe_request_ids")
    controls, probes = (evidence.get(f"{role}_request_ids", []) for role in ("control", "probe"))
    exposure = _interference_exposure(evidence) if probes else []
    if (not isinstance(unresolved, list) or any(not isinstance(rid, str) for rid in unresolved)
            or exposure is None or len(controls) != len(probes)):
        return {None}  # Incomplete saved evidence cannot say which work it covers.
    unresolved = [*unresolved, *(probe for control, probe, heavy in zip(controls, probes, exposure)
                                 if any((record := records.get(rid)) is None
                                        or None in (record.input_tokens, record.output_tokens)
                                        # A pair kept without cache usage might have been left out with it.
                                        or cache_reported and record.cached_prompt_tokens is None
                                        for rid in (control, probe, *heavy)))]
    return {records[rid].workload.get("matched_work_sha256") if rid in records else None for rid in unresolved}


def _established_in_both(work, unestablished):
    return all(run.isdisjoint({work, None}) for run in unestablished)


def _compare_interference_work(current, old, user_id, current_records, old_records, tolerance, *,
                               cache_reported=False, details=None):
    if current.get("user_id") != user_id or old.get("user_id") != user_id:
        text = _comparison_reason([], details, "Matched short-user interference evidence is missing.",
                                  "user_delivery_incomplete", side=_missing_side(
                                      current.get("user_id") == user_id, old.get("user_id") == user_id))
        return [], text

    unestablished = [_unestablished_interference_work(evidence, records, cache_reported)
                     for evidence, records in ((current, current_records), (old, old_records))]
    # Work left out for missing evidence could explain a difference across all pairs.
    unrecorded = _work_unrecorded(*[not work for work in unestablished])
    retained_ids, reasons, retained = [], [], []
    for role in ("control", "probe", "heavy"):
        field = f"{role}_request_ids"
        cohorts = []
        complete_sides = []
        for evidence, records in ((current, current_records), (old, old_records)):
            ids = evidence.get(field, [])
            cohort = [records[rid] for rid in ids if rid in records]
            complete = bool(ids) and len(cohort) == len(ids) == len(set(ids)) and all(
                request_outcome(record) == "ok" for record in cohort)
            if role != "heavy" and len(ids) != evidence.get("matched_samples"):
                complete = False
            complete_sides.append(complete)
            cohorts.append(cohort)
        retained_ids.extend(record.id for record in cohorts[0])
        retained.append(all(complete_sides))
        if not retained[-1]:
            _comparison_reason(reasons, details, f"Matched {role} request evidence is incomplete.",
                               "user_delivery_incomplete", side=_missing_side(*complete_sides))
        elif difference := _interference_role_work_changed(*cohorts, tolerance):
            code, side = _user_delivery_code(unrecorded or difference)
            _comparison_reason(reasons, details, f"Matched {role} work differs or lacks observed token evidence.",
                               code, side=side)
    if all(retained):
        # Missing token counts do not hide a recorded difference in exposure.
        exposure_reasons = []
        links = [_interference_exposure(evidence) for evidence in (current, old)]
        if any(groups is None for groups in links):
            _comparison_reason(exposure_reasons, details, "Matched heavy exposure per probe is missing or incomplete.",
                               "user_delivery_incomplete", side=_missing_side(*[groups is not None for groups in links]))
        else:
            exposure = [[[records[rid] for rid in group] for group in groups]
                        for groups, records in zip(links, (current_records, old_records))]
            difference = _heavy_work_per_probe_changed(exposure, tolerance)
            if difference:
                code, side = _user_delivery_code(unrecorded or difference)
                _comparison_reason(exposure_reasons, details, "Matched heavy exposure per matched probe differs between runs.",
                                   code, side=side)
            if (unrecorded or difference != _WORK_DIFFERS) and (reason := _compare_interference_groups(
                    (current, current_records, exposure[0]), (old, old_records, exposure[1]), tolerance,
                    unestablished, details=details)) and not difference:
                exposure_reasons.append(reason)
        reasons = reasons or exposure_reasons
    return list(dict.fromkeys(retained_ids)), " ".join(reasons) or None


def _interference_role_work_changed(current, old, tolerance):
    return _combine_work(_load_work_difference(current, old), _user_token_work_changed(current, old, tolerance))


def _interference_groups(evidence, records, exposure):
    groups = defaultdict(list)
    for control_id, probe_id, heavy in zip(evidence["control_request_ids"], evidence["probe_request_ids"], exposure):
        control, probe = records[control_id], records[probe_id]
        identity = probe.workload.get("matched_work_sha256")
        if not isinstance(identity, str) or not identity or control.workload.get("matched_work_sha256") != identity:
            return None
        groups[identity].append((control, probe, heavy))
    return groups


def _compare_interference_groups(current, old, tolerance, unestablished, *, details=None):
    latest, previous = _interference_groups(*current), _interference_groups(*old)
    if latest is None or previous is None:
        return _comparison_reason([], details, "Matched logical short work evidence is missing or inconsistent.",
                                  "user_delivery_incomplete", side=_missing_side(latest is not None, previous is not None))
    current_count = sum(len(pairs) for pairs in latest.values())
    old_count = sum(len(pairs) for pairs in previous.values())
    reason, unrecorded = None, _work_unrecorded(*[not work for work in unestablished])
    if latest.keys() != previous.keys() or any(
            abs(Fraction(len(pairs), current_count) - Fraction(len(previous[identity]), old_count)) > tolerance / 100
            for identity, pairs in latest.items()):
        text = "Matched logical short work or its proportions differ between runs."
        # Work seen in only one run is a difference on its own. The other work can still change its share.
        if not unrecorded or any(_established_in_both(identity, unestablished) for identity in latest.keys() ^ previous.keys()):
            return _comparison_reason([], details, text, "user_delivery_differs")
        reason = _comparison_reason([], details, text, "user_delivery_incomplete", side=unrecorded[1])
    elif len(latest) == 1 and not unrecorded:
        return None  # The aggregate checks covered the only logical work group.

    for identity in (identity for identity in latest if identity in previous):
        unrecorded = _work_unrecorded(*[work.isdisjoint({identity, None}) for work in unestablished])
        current_controls, current_probes, current_heavy = zip(*latest[identity])
        old_controls, old_probes, old_heavy = zip(*previous[identity])
        for role, cohorts in (("control", (current_controls, old_controls)), ("probe", (current_probes, old_probes))):
            if difference := _interference_role_work_changed(*cohorts, tolerance):
                code, side = _user_delivery_code(unrecorded or difference)
                text = _comparison_reason([], details, f"Matched {role} work differs for the same logical short work.",
                                          code, side=side)
                reason = reason or text
        heavy_cohorts = [[record for group in run for record in group] for run in (current_heavy, old_heavy)]
        if difference := _combine_work(_interference_role_work_changed(*heavy_cohorts, tolerance),
                                       _heavy_work_per_probe_changed((current_heavy, old_heavy), tolerance)):
            code, side = _user_delivery_code(unrecorded or difference)
            text = _comparison_reason([], details, "Matched heavy exposure per matched probe differs for the same logical short work.",
                                      code, side=side)
            reason = reason or text
    return reason


def _interference_exposure(evidence):
    probes, heavy_ids = evidence.get("probe_request_ids", []), set(evidence.get("heavy_request_ids", []))
    if not probes or not heavy_ids or len(probes) != len(set(probes)):
        return None
    links = evidence.get("probe_heavy_request_ids")
    if links is None and (len(probes) == 1 or len(heavy_ids) == 1):
        # Older reports only retain the union. In either case it determines every group.
        links = {probe: sorted(heavy_ids) for probe in probes}
    if not isinstance(links, dict) or set(links) != set(probes):
        return None
    represented = set()
    for ids in links.values():
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(rid, str) or rid not in heavy_ids for rid in ids)
                or len(ids) != len(set(ids))):
            return None
        represented.update(ids)
    if represented != heavy_ids:
        return None
    return [links[probe] for probe in probes]


def _heavy_work_per_probe_changed(exposure, tolerance):
    def total(counts):
        return None if None in counts else sum(counts)

    measures = _token_work_measures(record for run in exposure for group in run for record in group)
    return _combine_work(
        _work_samples_changed([[len(group) for group in run] for run in exposure], tolerance),
        *(_work_samples_changed([[total([measure(record) for record in group]) for group in run] for run in exposure], tolerance)
          for measure in measures))


def _heavy_interference_peers(evidence, request_ids):
    """Keep only the short pairs whose recorded competitor was this heavy user."""
    peers = {}
    request_ids = set(request_ids)
    for short in evidence.get("users", []):
        heavy = request_ids.intersection(short.get("heavy_request_ids", []))
        unresolved, peer_id = short.get("unresolved_probe_request_ids"), short.get("user_id")
        if not heavy:
            if unresolved is None or unresolved:  # Missing evidence leaves open whether this peer was exposed.
                peers[peer_id] = {"heavy_request_ids": [], "unresolved_probe_request_ids": unresolved}
            continue
        peers[peer_id] = {}
        if not peer_id or not short.get("qualified") or short.get("status") == "inconclusive":
            continue
        control, probe = (short.get(f"{role}_request_ids", []) for role in ("control", "probe"))
        links = _interference_exposure(short)
        if links is None or len(control) != len(probe) or len(probe) != short.get("matched_samples"):
            continue
        matched = {pid: [rid for rid in competitors if rid in heavy]
                   for pid, competitors in zip(probe, links)}
        matched = {pid: ids for pid, ids in matched.items() if ids}
        peers[peer_id] = {"user_id": peer_id, "matched_samples": len(matched),
                          "control_request_ids": [cid for cid, pid in zip(control, probe) if pid in matched],
                          "probe_request_ids": list(matched), "heavy_request_ids": sorted(heavy),
                          "probe_heavy_request_ids": matched, "unresolved_probe_request_ids": unresolved}
    return peers


def _compare_heavy_interference_work(current, old, current_records, old_records, tolerance, *,
                                     cache_reported=False, details=None):
    runs = (current, current_records), (old, old_records)
    exposed = [{peer_id for peer_id, peer in peers.items() if peer.get("heavy_request_ids") != []} for peers, _ in runs]
    first_reason = None
    if not exposed[0] or exposed[0] != exposed[1]:
        # Exposure to a peer in only one run is a difference when both runs have complete evidence about some of that work.
        differences = []
        for peer_id in exposed[0] ^ exposed[1]:
            unestablished = [_unestablished_interference_work(peers[peer_id], records, cache_reported)
                             if peer_id in peers else set() for peers, records in runs]
            work = {records[rid].workload.get("matched_work_sha256") for peers, records in runs
                    for rid in peers.get(peer_id, {}).get("probe_request_ids", []) if rid in records}
            differences.append(_WORK_DIFFERS if any(_established_in_both(identity, unestablished) for identity in work)
                               else _work_unrecorded(*[not run for run in unestablished]))
        difference = _work_unrecorded(*exposed) or _combine_work(*differences)
        code, side = _user_delivery_code(difference)
        first_reason = _comparison_reason([], details, "Matched short-peer exposure for this heavy user is missing or differs between runs.",
                                          code, side=side)
        if difference == _WORK_DIFFERS:
            return (), first_reason
    linked = [Counter(), Counter()]
    for peer_id in (peer_id for peer_id in current if peer_id in exposed[0] & exposed[1]):
        latest, previous = current[peer_id], old[peer_id]
        if not latest or not previous:
            reason = _comparison_reason([], details, "Matched short-peer exposure for this heavy user is incomplete.",
                                        "user_delivery_incomplete", side=_missing_side(bool(latest), bool(previous)))
        else:
            _, reason = _compare_interference_work(latest, previous, peer_id, current_records, old_records, tolerance,
                                                   cache_reported=cache_reported, details=details)
        if reason:
            # Another peer can still confirm a difference.
            first_reason = first_reason or reason
            continue
        for counts, peer in zip(linked, (latest, previous)):
            counts.update(rid for ids in peer["probe_heavy_request_ids"].values() for rid in ids)
    if first_reason:
        return (), first_reason
    if _work_samples_changed([list(counts.values()) for counts in linked], tolerance):
        code, side = _user_delivery_code(_work_unrecorded(*[
            not any(_unestablished_interference_work(peer, records, cache_reported) for peer in peers.values() if peer)
            for peers, records in runs]) or _WORK_DIFFERS)
        return (), _comparison_reason([], details, "Matched short-probe exposure per heavy request differs between runs.",
                                      code, side=side)
    return tuple({"probe_request_ids": counts.keys()} for counts in linked), None


def _probe_has_overlap(evidence: dict, records: list[RequestRecord]) -> bool:
    exposed = set(evidence.get("probe_request_ids", []))
    return bool(records) and all(record.id in exposed for record in records)


_RECOVERY_WORK_PHASES = ("control", "sustained", "lighter")


def _recovery_evidence_ids(evidence, records):
    return list(dict.fromkeys(rid for phase in _RECOVERY_WORK_PHASES
                             for rid in evidence.get(f"{phase}_request_ids", []) if rid in records))


def _matched_recovery_work_changed(current, old, threshold, *, compare_visible=True):
    if bool(current) != bool(old):
        return _work_unrecorded(bool(current), bool(old))
    matched, unidentified = [], []
    for cohort in (current, old):
        by_work = defaultdict(list)
        for record in cohort:
            sequence = record.workload.get("matched_work_sequence")
            digest = record.workload.get("matched_work_sha256")
            if sequence is not None and digest and request_outcome(record) == "ok":
                by_work[sequence, digest].append(record)
        matched.append(by_work)
        unidentified.append(len(cohort) - sum(map(len, by_work.values())))
    counts = [Counter({identity: len(records) for identity, records in by_work.items()}) for by_work in matched]
    latest_work, old_work = matched
    # Requests without an identity can only account for as many unmatched ones in the other run.
    unmatched = (counts[0] - counts[1]).total() > unidentified[1] or (counts[1] - counts[0]).total() > unidentified[0]
    return _combine_work(
        _work_unrecorded(*[not count for count in unidentified]),
        _WORK_DIFFERS if unmatched else None,
        *(_user_token_work_changed(records, old_work[identity], threshold, compare_visible=compare_visible)
          for identity, records in latest_work.items() if len(records) == counts[1].get(identity)))


def _recovery_work_difference(current, old, current_records, old_records, threshold):
    results = []
    for phase in _RECOVERY_WORK_PHASES:
        field = f"{phase}_request_ids"
        cohorts, retained = [], []
        for evidence, records in ((current, current_records), (old, old_records)):
            ids = evidence.get(field, [])
            retained.append(bool(ids) and all(rid in records for rid in ids))
            cohorts.append([records[rid] for rid in ids if rid in records])
        if all(retained):
            results += (_user_token_work_changed(*cohorts, threshold), _matched_recovery_work_changed(*cohorts, threshold))
        else:
            results.append(_work_unrecorded(*retained))
    return _combine_work(*results)


def _token_work_measures(records, *, compare_visible=True):
    measures = (lambda r: r.input_tokens, _total_generated_tokens)
    if compare_visible:
        measures += (lambda r: r.output_tokens,)
    if any((record.cached_prompt_tokens or 0) > 0 for record in records):
        measures += (_uncached_input_tokens,)
    return measures


def _user_token_work_changed(current, previous, tolerance, *, compare_visible=True):
    measures = _token_work_measures((record for cohort in (current, previous) for record in cohort),
                                   compare_visible=compare_visible)
    return _combine_work(*(_measured_token_work_changed(current, previous, tolerance, measure) for measure in measures))


def _recovery_timing_work_changed(current, previous, threshold, *, first_answer):
    samples = [[record for record in cohort if user_latency(record, first_answer) is not None]
               for cohort in (current, previous)]

    def difference(cohorts):
        # Match the relative first-answer metric: use total generated work for
        # either criterion and visible output work for completion.
        return _combine_work(_user_token_work_changed(*cohorts, threshold, compare_visible=not first_answer),
                             _matched_recovery_work_changed(*cohorts, threshold, compare_visible=not first_answer))

    timed = [bool(sample) and len(sample) == len(cohort) for sample, cohort in zip(samples, (current, previous))]
    changed = difference(samples)
    if not changed or all(timed):
        return changed
    # Requests without a clock left the samples, so only the full cohorts can confirm a difference.
    return _combine_work(_work_unrecorded(*timed), difference((current, previous)))


def _compare_user_fairness(current, previous, current_records, old_records, *, details=None):
    """Compare a previously accepted fairness limit on the same observed work."""
    latest, old = current.get("fairness", {}), previous.get("fairness", {})
    limit = old.get("threshold")
    latest_status = latest.get("status")
    recovery = current.get("scenario") == "recovery"
    scheduled = recovery or current.get("scenario") == "arrivals"
    if (not all(fairness_applies(window) for window in (current, previous))
            or (recovery and not all(item.get("acceptance_applies") is True for item in (latest, old)))
            or limit is None or latest.get("threshold") != limit
            or old.get("status") != "pass" or old.get("qualified") is not True
            or latest_status not in {"pass", "fail", "inconclusive"}):
        return None

    tolerance = old.get("tolerance_percent", 10)
    compared = set(old.get("compared_user_ids", []))
    comparable = (latest_status in {"pass", "fail"} and latest.get("qualified") is True
                  and latest.get("tolerance_percent", 10) == tolerance
                  and old.get("ratio") is not None and latest.get("ratio") is not None
                  and len(compared) >= 2 and all(set(fairness.get(field, [])) == compared
                      for fairness in (latest, old) for field in ("compared_user_ids", "eligible_user_ids")))
    code, side = "user_fairness_differs", None
    known = [item.get("ratio") is not None and item.get("qualified") is True
             and item.get("status") in {"pass", "fail"}
             and all(field in item for field in ("compared_user_ids", "eligible_user_ids"))
             for item in (latest, old)]
    if not all(known) or len(compared) < 2:
        code, side = "user_fairness_unknown", _missing_side(*known)
    evidence = []
    differences = []
    if comparable:
        latest_users, old_users = ({user["user_id"]: user for user in window["users"]}
                                   for window in (current, previous))
        latest_samples, old_samples = ({sample["user_id"]: sample for sample in fairness["users"]}
                                       for fairness in (latest, old))
        for user_id in sorted(compared):
            latest_sample, old_sample = latest_samples.get(user_id, {}), old_samples.get(user_id, {})
            latest_exposure, old_exposure = (sample.get("active_exposure_ms") for sample in (latest_sample, old_sample))
            exposure = _work_unrecorded(latest_exposure, old_exposure) or (
                _WORK_DIFFERS if abs(latest_exposure - old_exposure)*100 > min(latest_exposure, old_exposure)*tolerance else None)
            profiles = [users.get(user_id, {}).get("profile") for users in (latest_users, old_users)]
            cohorts, delivery_cohorts, coverage = [], [], []
            for window, user, records, sample in (
                    (current, latest_users.get(user_id, {}), current_records, latest_sample),
                    (previous, old_users.get(user_id, {}), old_records, old_sample)):
                requests = [records[rid] for rid in user.get("request_ids", []) if rid in records]
                delivery = user_delivery_completions(requests, window, user_id)
                if not delivery or len(delivery) != sample.get("valid_samples"):
                    coverage.append(False)
                    continue
                cohort = user_delivery_completions(requests, window, user_id, include_drain=True) if scheduled else delivery
                if scheduled and len(cohort) != sample.get("work_samples"):
                    coverage.append(False)
                    continue
                coverage.append(True)
                cohorts.append(cohort)
                delivery_cohorts.append(delivery)
            difference = _combine_work(
                exposure, _work_unrecorded(*coverage), _WORK_DIFFERS if all(profiles) and profiles[0] != profiles[1] else None,
                *((_load_work_difference(*cohorts), _live_input_work_changed(*cohorts, tolerance),
                   _user_token_work_changed(*cohorts, tolerance)) if all(coverage) else ()))
            if not difference:
                evidence.extend(record.id for record in delivery_cohorts[0])
                continue
            comparable = False
            differences.append(difference)
            if difference == _WORK_DIFFERS:
                break
        if differences:
            known, side = _combine_work(*differences)
            code = "user_fairness_differs" if known else "user_fairness_unknown"

    scenario, population = current["scenario"], current["population"]
    role = {"role": current["role"]} if recovery else {}
    label = f"{scenario} / {population}"
    if recovery:
        label += f" / {current['role']}"
    status = latest_status if comparable else "inconclusive"
    reasons = {"pass": "Observed delivery fairness stayed within the previously accepted threshold.",
               "fail": "Observed delivery fairness exceeded the previously accepted threshold.",
               "inconclusive": "Observed fairness work or overlap differs or lacks evidence."}
    text = f"Multi-user fairness at {population} users: {reasons[status]}"
    if status == "inconclusive":
        _comparison_reason([], details, text, code, side=side)
    return {"check": "multi_user", "scenario": label, "population": population, **role,
            "window_id": current["id"], "metric": "fairness_acceptance", "aggregation": "selected_criteria",
            "current": latest.get("ratio"), "baseline": old.get("ratio"), "threshold": limit,
            "current_samples": sum(item.get("valid_samples", 0) for item in latest.get("users", [])),
            "baseline_samples": sum(item.get("valid_samples", 0) for item in old.get("users", [])),
            "status": status, "worsening": {"pass": 0, "fail": 100}.get(status),
            "reason": text, "evidence_ids": evidence}


def _compare_user_delivery(report, baseline, target, reasons, threshold, slot_changes, *, details=None):
    current, previous = _user_measurements(report, target), _user_measurements(baseline, target)
    rows, incomplete = [], []
    if reasons or not (current or previous):
        return rows, incomplete
    current_records = {record.id: record for record in report.requests if record.target == target}
    old_records = {record.id: record for record in baseline.requests if record.target == target}
    cache_reported = _reports_cache_reuse(current_records, old_records)
    tolerance = (report.manifest.get("config", {}).get("multi_user") or {}).get("fairness_tolerance_percent", 10)
    window_pairs = {}
    for key in sorted(current.keys() | previous.keys()):
        scenario, population, profile, user_id, role, trigger, heavy_profile, cohort = key
        c_window, c = current.get(key, ({}, {}))
        b_window, b = previous.get(key, ({}, {}))
        if c_window.get("id") in slot_changes or b_window.get("id") in slot_changes:
            continue
        if c_window and b_window:
            window_pairs[c_window["id"], b_window["id"]] = c_window, b_window
        c_rate, b_rate = c.get("output_tokens_per_second"), b.get("output_tokens_per_second")
        current_work = [current_records[rid] for rid in c.get("request_ids", []) if rid in current_records]
        old_work = [old_records[rid] for rid in b.get("request_ids", []) if rid in old_records]
        c_scenario, b_scenario = (_user_scenario_evidence(window, user_id) for window in (c_window, b_window))
        scenario_known = [not item or item.get("qualified") and item.get("status") != "inconclusive"
                          for item in (c_scenario, b_scenario)]
        scenario_reason = ("Scenario evidence is missing or unqualified in the current run or baseline."
                           if not all(scenario_known) else None)
        scenario_side = _missing_side(*scenario_known)
        current_delivery = user_delivery_completions(current_work, c_window, user_id)
        old_delivery = user_delivery_completions(old_work, b_window, user_id)
        comparable_work = current_delivery, old_delivery
        complete = all(user.get("coverage", {}).get("status") == "complete" for user in (c, b))
        scheduled = scenario in {"arrivals", "recovery"}
        measured_zero = (c_rate == 0 and not current_delivery) or (b_rate == 0 and not old_delivery)
        drain_comparison = missing_drain_work = False
        drain_complete = [True, True]
        if complete and c_rate is not None and b_rate is not None and (scheduled or measured_zero):
            drained = tuple(user_delivery_completions(work, window, user_id, include_drain=True)
                            for work, window in ((current_work, c_window), (old_work, b_window)))
            scheduled_drain = scheduled and any(
                user.get("late_completed") or len(work) > len(delivery)
                or (user.get("outcomes", {}).get("valid_completed") or 0) > len(delivery)
                for user, work, delivery in zip((c, b), drained, comparable_work))
            if scheduled_drain or measured_zero:
                # Match admitted work when drain changes the population that
                # contributes to delivery. The rates and samples stay in-window.
                drain_complete = [bool(cohort) and len(cohort) == user.get("outcomes", {}).get("attempted")
                                  for cohort, user in zip(drained, (c, b))]
                drain_comparison = all(drain_complete)
                if drain_comparison:
                    comparable_work = drained
                elif scheduled_drain:
                    missing_drain_work = True
        work_reason, mix_changed = _load_work_comparison(*comparable_work)
        live_work_difference = _live_input_work_changed(*comparable_work, threshold, compare_output=True)
        live_work_reason = ("Observed work or live generated histories differ or lack evidence."
                            if live_work_difference else None)
        work_difference = _combine_work(_load_work_difference(*comparable_work), live_work_difference)
        if missing_drain_work:
            work_reason = "Complete admitted work including drained requests is missing."
            # In-window completions are not matched populations, so they cannot confirm a difference.
            work_difference = _work_unrecorded(*drain_complete)
        elif drain_comparison:
            token_difference = _user_token_work_changed(*comparable_work, threshold)
            if scheduled:
                token_difference = _combine_work(token_difference, _work_unrecorded(*[
                    all(record.cached_prompt_tokens is None or _uncached_input_tokens(record) is not None
                        for record in cohort) for cohort in comparable_work]))
            recovery_work = (_matched_recovery_work_changed(*comparable_work, threshold)
                             if scenario == "recovery" else None)
            if token_difference:
                work_reason = "Observed work including drained requests differs or lacks token evidence."
            elif recovery_work:
                work_reason = "Matched recovery work including drained requests differs or lacks token evidence."
            work_difference = _combine_work(work_difference, token_difference, recovery_work)
        noisy_probe = scenario == "noisy_neighbors" and role == "probe"
        short_probe = noisy_probe and any(evidence.get("user_id") == user_id
                                          for evidence in (c_scenario, b_scenario))
        interference_ids, interference_reason = ([], None)
        interference_details = []
        if short_probe:
            interference_ids, interference_reason = _compare_interference_work(
                c_scenario, b_scenario, user_id, current_records, old_records, tolerance,
                cache_reported=cache_reported, details=interference_details)
        elif noisy_probe:
            peers = [_heavy_interference_peers(evidence, user.get("request_ids", []))
                     for evidence, user in ((c_scenario, c), (b_scenario, b))]
            overlap, interference_reason = _compare_heavy_interference_work(
                *peers, current_records, old_records, tolerance,
                cache_reported=cache_reported, details=interference_details)
            # The window-level status combines every short user's evidence. This
            # heavy user's rows depend only on the qualified peers it overlapped.
            c_scenario, b_scenario = overlap or ({}, {})
            scenario_reason = None
        interference_difference = _combine_work(*(
            (detail["code"] == "user_delivery_differs", detail.get("side")) for detail in interference_details))
        delivery_reason = ("Shared-window delivery includes samples without qualified heavy overlap."
                           if noisy_probe and not (scenario_reason or interference_reason) and not all(
                               _probe_has_overlap(evidence, records)
                               for evidence, records in zip((c_scenario, b_scenario), comparable_work))
                           else None)
        delivery_scenario_reason = scenario_reason
        if scenario == "recovery" and scenario_reason:
            # Recovery compares work across three phases. A single window's
            # completed visible delivery has its own coverage and work checks.
            _comparison_reason(incomplete, details, f"Multi-user {user_id} at {population} users: Recovery evidence is missing or unqualified.",
                               "user_delivery_incomplete", side=scenario_side)
            delivery_scenario_reason = None
        missing = (not complete
                   or c_rate is None or b_rate is None or work_reason or mix_changed
                   or live_work_reason or delivery_scenario_reason or interference_reason or delivery_reason)
        label = key[:7] if role else key[:4]
        if cohort:
            label += (cohort,)
        identity = {"check": "multi_user", "scenario": " / ".join(map(str, label)),
                    "user_id": user_id, "population": population, "profile": profile,
                    "role": role, "trigger": trigger, "heavy_profile": heavy_profile, "cohort": cohort,
                    "window_id": c_window.get("id", b_window.get("id"))}
        row = {**identity, "metric": "shared_window_output_tokens_per_second", "aggregation": "common_window",
               "current": c_rate, "baseline": b_rate, "status": "inconclusive",
               "current_samples": len(current_delivery), "baseline_samples": len(old_delivery),
               "threshold": threshold, "change_unit": "percent",
               "evidence_ids": [record.id for record in (current_delivery or comparable_work[0])],
               "method": "Observed completed-output delivery over matching common windows; no cross-run confidence interval."}
        if noisy_probe:
            row["timing_exposure_qualified"] = not (scenario_reason or interference_reason) and all(
                _probe_has_overlap(evidence, [r for r in records if request_outcome(r) == "ok"])
                for evidence, records in ((c_scenario, current_work), (b_scenario, old_work)))
        if missing:
            detail = (work_reason or "Requested work proportions differ." if mix_changed or work_reason else
                      live_work_reason or delivery_scenario_reason or interference_reason or delivery_reason
                      or "Missing or incomplete shared-window coverage.")
            message = f"Multi-user {user_id} at {population} users: {detail}"
            row["reason"] = message
            code, side = _user_delivery_code(
                _combine_work(work_difference, interference_difference,
                              _work_unrecorded(*scenario_known) if delivery_scenario_reason else None)
                or _work_unrecorded(c_rate is not None and c.get("coverage", {}).get("status") == "complete",
                                    b_rate is not None and b.get("coverage", {}).get("status") == "complete"))
            delivery_difference = code == "user_delivery_differs", side
            _comparison_reason(incomplete, details, message, code, side=side)
        elif b_rate == 0 and c_rate != 0:
            row["reason"] = "Zero baseline delivery does not support a relative rate comparison."
            _comparison_reason(incomplete, details, f"Multi-user {user_id} has zero baseline delivery.",
                               "user_delivery_zero_baseline", side="baseline")
        else:
            worsening = (b_rate-c_rate)*100/b_rate if b_rate else 0
            row.update(worsening=worsening, observed_delta=c_rate-b_rate,
                       observed_change=-worsening,
                       status="fail" if worsening > threshold else "pass",
                       reason="Observed shared-window delivery decreased beyond the selected threshold."
                              if worsening > threshold else "No material shared-window delivery decrease observed.")
        rows.append(row)
        if short_probe and b_scenario.get("status") == "pass":
            reason = scenario_reason or interference_reason
            observed = c_scenario.get("status", "inconclusive")
            if reason or observed not in {"pass", "fail"}:
                status = "inconclusive"
                reason = f"Multi-user {user_id} at {population} users: {reason or 'Interference evidence is unavailable.'}"
                code, side = _user_delivery_code(_combine_work(_work_unrecorded(*scenario_known), interference_difference))
                _comparison_reason(incomplete, details, reason, code, side=side)
            else:
                status = observed
                reason = ("This user's previously accepted interference scenario now fails its selected criterion."
                          if status == "fail" else "The observed slowdown remains within the selected limit.")
            rows.append({**row, "metric": "scenario_acceptance", "status": status,
                         "current": observed, "baseline": "pass", "aggregation": "selected_scenario_criteria",
                         "worsening": {"fail": 100, "pass": 0}.get(status), "reason": reason,
                         "current_samples": c_scenario.get("matched_samples", 0),
                         "baseline_samples": b_scenario.get("matched_samples", 0), "evidence_ids": interference_ids,
                         "observed_change": None, "observed_delta": None})
        elif short_probe and b_scenario.get("status") == "measured" and interference_reason:
            reason = f"Multi-user {user_id} at {population} users: {interference_reason}"
            code, side = _user_delivery_code(interference_difference)
            _comparison_reason(incomplete, details, reason, code, side=side)
            rows.append({**identity,
                "metric": "matched_interference_slowdown", "status": "inconclusive", "threshold": None,
                "current": c_scenario.get("slowdown"), "baseline": b_scenario.get("slowdown"),
                "current_samples": c_scenario.get("matched_samples", 0),
                "baseline_samples": b_scenario.get("matched_samples", 0),
                "reason": reason, "evidence_ids": interference_ids,
            })
        recovery_reason = None
        if (scenario == "recovery" and role == "lighter" and not scenario_reason
                and b_scenario.get("status") in {"pass", "measured"}
                and c_scenario.get("status") in {"pass", "fail", "measured"}
                and (recovery_difference := _recovery_work_difference(
                    c_scenario, b_scenario, current_records, old_records, threshold)) is not None):
            recovery_reason = f"Multi-user {user_id} at {population} users: Matched work differs or lacks evidence across recovery runs."
            recovery_code, recovery_side = _user_delivery_code(recovery_difference)
            _comparison_reason(incomplete, details, recovery_reason, recovery_code, side=recovery_side)
        if (not noisy_probe and c_scenario.get("status") == "fail" and b_scenario.get("status") == "pass"
                and not scenario_reason and not any(_load_work_comparison(current_work, old_work))):
            acceptance = {**row, "metric": "scenario_acceptance", "status": "fail",
                          "current": "fail", "baseline": "pass", "aggregation": "selected_scenario_criteria",
                          "worsening": 100, "reason": "This user's previously accepted scenario now fails its selected criteria.",
                          "observed_change": None, "observed_delta": None}
            if scenario == "cancellation":
                current_evidence = _cancellation_evidence_ids(c_scenario, current_records)
                old_evidence = _cancellation_evidence_ids(b_scenario, old_records)
                acceptance.update(evidence_ids=current_evidence, current_samples=len(current_evidence),
                                  baseline_samples=len(old_evidence))
            elif scenario == "recovery":
                acceptance.update(evidence_ids=_recovery_evidence_ids(c_scenario, current_records),
                                  current_samples=c_scenario.get("matched_samples", 0),
                                  baseline_samples=b_scenario.get("matched_samples", 0))
                if recovery_reason:
                    acceptance.update(status="inconclusive", worsening=None, reason=recovery_reason)
            rows.append(acceptance)
        elif recovery_reason:
            rows.append({**identity,
                "metric": "matched_recovery_slowdown", "status": "inconclusive", "threshold": None,
                "current": c_scenario.get("slowdown"), "baseline": b_scenario.get("slowdown"),
                "current_samples": c_scenario.get("matched_samples", 0),
                "baseline_samples": b_scenario.get("matched_samples", 0),
                "reason": recovery_reason, "evidence_ids": _recovery_evidence_ids(c_scenario, current_records),
            })
        if c.get("status") == "fail" and b.get("status") == "pass":
            # Acceptance also includes attempts that drain after delivery closes.
            current_attempts = [record for record in current_work if not record.intentional]
            old_attempts = [record for record in old_work if not record.intentional]
            failed_criteria = {name for name, criterion in c.get("criteria", {}).items()
                               if criterion.get("status") == "fail"}
            if scenario == "recovery" and c_scenario.get("status") == "fail" and not failed_criteria:
                continue  # The window user status also includes the recovery scenario result.
            delivery_failure = "min_output_tokens_per_second" in failed_criteria and not missing
            failed_timing = failed_criteria & {"max_first_answer_ms", "max_completion_ms"}
            # A pending admission has no request and cannot establish heavy overlap.
            observed_timing_failures = [name for name in failed_timing if not noisy_probe
                or not c["criteria"][name].get("pending_breach") or c["criteria"][name].get("missed")]
            timing_work_changed = None
            if observed_timing_failures and scenario in {"arrivals", "recovery"}:
                completions = [[r for r in cohort if request_outcome(r) == "ok"]
                               for cohort in (current_attempts, old_attempts)]
                if scenario == "recovery":
                    changes = [_recovery_timing_work_changed(
                        *completions, threshold, first_answer=name == "max_first_answer_ms")
                        for name in observed_timing_failures]
                    timing_work_changed = _combine_work(*changes) if all(changes) else None
                else:
                    timing_work_changed = _user_token_work_changed(*completions, threshold)
            timing_exposed = not noisy_probe or (not (scenario_reason or interference_reason)
                and _probe_has_overlap(c_scenario, current_attempts)
                and _probe_has_overlap(b_scenario, old_attempts))
            attempts_apply = "max_error_percent" in failed_criteria or timing_exposed and not failed_criteria
            attempt_difference = _combine_work(_load_work_difference(current_attempts, old_attempts),
                                               _live_input_work_changed(current_attempts, old_attempts, threshold))
            attempt_failure = attempts_apply and not attempt_difference
            timing_obstacles = []
            timing_miss = timing_exposed and observed_timing_failures and _comparable_user_timing_miss(
                current_attempts, old_attempts, c, observed_timing_failures, threshold, timing_obstacles)
            timing_failure = timing_miss and not timing_work_changed
            acceptance = {**row, "metric": "user_acceptance", "current": "fail", "baseline": "pass",
                          "aggregation": "selected_criteria", "observed_change": None, "observed_delta": None,
                          "current_samples": len(current_attempts), "baseline_samples": len(old_attempts),
                          "evidence_ids": [record.id for record in current_attempts]}
            if not (delivery_failure or attempt_failure or timing_failure):
                unexposed = noisy_probe and failed_timing and (not timing_exposed or not observed_timing_failures)
                detail = (interference_reason or "Timing acceptance lacks qualified heavy overlap." if unexposed
                          else "Observed work behind timing acceptance differs or lacks evidence."
                          if timing_work_changed
                          else "Work behind the selected acceptance criteria differs or lacks evidence.")
                reason = f"Multi-user {user_id} at {population} users: {detail}"
                # One comparable miss is enough, so other missed turns are then no obstacle.
                code, side = _user_delivery_code(_combine_work(
                    delivery_difference if "min_output_tokens_per_second" in failed_criteria else None,
                    attempt_difference if attempts_apply else None, timing_work_changed,
                    *(() if timing_miss else timing_obstacles),
                    interference_difference or (False, None) if unexposed else None))
                _comparison_reason(incomplete, details, reason, code, side=side)
                acceptance.update(status="inconclusive", worsening=None, reason=reason)
            else:
                acceptance.update(status="fail", worsening=100,
                                  reason="This previously accepted user now fails its selected criteria.")
            rows.append(acceptance)
    for c_window, b_window in window_pairs.values():
        if row := _compare_user_fairness(c_window, b_window, current_records, old_records, details=details):
            rows.append(row)
            if row["status"] == "inconclusive":
                incomplete.append(row["reason"])
    return rows, incomplete


def _acceptance_status(report: RunReport) -> str:
    checks = [check for check in report.checks if check.id != "baseline"]
    interrupted = {(item["target"], item["id"]) for item in
                   report.observations.get("resources", {}).get("memory_interrupted_checks", [])}
    return overall_status(checks, report.abort_reason,
        memory_limit_interrupted=any(check.required and (check.target, check.id) in interrupted for check in checks))


def _compare_gateway_attribution(report, baseline, target, compatible, current_target, old_target):
    from .gateway_attribution import CHECK, COLLECTION_VERSION

    config = report.manifest.get("config", {})
    if CHECK not in config.get("checks", []):
        return []
    try:
        settings = GatewayAttribution.model_validate(config.get(CHECK))
    except ValidationError:
        return []

    def check_for(run):
        return next((check for check in run.checks if check.id == CHECK and check.target == target
                     and check.required), None)

    def outcome(metrics, alias):
        matching = [row for row in metrics.get("identities", []) if row.get("identity") == alias]
        row = matching[0] if len(matching) == 1 else {}
        if (metrics.get("collection_version") != COLLECTION_VERSION
                or metrics.get("collection_complete") is not True or metrics.get("evidence_changed") is not False):
            return states.GATEWAY_ATTRIBUTION_UNVERIFIED, 0, row
        matched, mismatched, unverified = (row.get(key) for key in
            ("matched_requests", "mismatched_requests", "unverified_requests"))
        counts = (matched, mismatched, unverified)
        if (not all(type(count) is int and 0 <= count <= settings.samples for count in counts)
                or sum(counts) != row.get("observed_requests") or sum(counts) > settings.samples):
            return states.GATEWAY_ATTRIBUTION_UNVERIFIED, 0, row
        if mismatched:
            return states.GATEWAY_ATTRIBUTION_MISMATCH, matched + mismatched, row
        return (states.GATEWAY_ATTRIBUTION_VERIFIED if matched == settings.samples else states.GATEWAY_ATTRIBUTION_UNVERIFIED), matched, row

    current_check, baseline_check = check_for(report), check_for(baseline)
    if current_check is None:
        return []
    previous = baseline_check.metrics if baseline_check else {}
    try:
        previous_settings = GatewayAttribution.model_validate(baseline.manifest.get("config", {}).get(CHECK))
    except ValidationError:
        previous_settings = None
    current_refs = current_target.get("test_identities") or {}
    previous_refs = old_target.get("test_identities") or {}
    rows = []
    for alias in settings.identities:
        current, current_samples, evidence = outcome(current_check.metrics, alias)
        old, baseline_samples, _ = outcome(previous, alias)
        status = "inconclusive"
        if not compatible:
            reason = "Run settings or target identity differ."
        elif settings != previous_settings or current_target.get("gateway") != old_target.get("gateway"):
            reason = "Gateway attribution settings or reader configuration differ."
        elif alias not in current_refs or current_refs[alias] != previous_refs.get(alias):
            reason = "Gateway test identity references differ or are missing."
        elif previous.get("collection_version") != COLLECTION_VERSION:
            reason = "Rerun the baseline with complete spend-log attribution evidence."
        elif not baseline_check or baseline_check.status != "pass" or old != states.GATEWAY_ATTRIBUTION_VERIFIED:
            reason = "The baseline lacks complete verified attribution for the selected identities."
        elif current == states.GATEWAY_ATTRIBUTION_UNVERIFIED:
            reason = "Current attribution is incomplete for this identity."
        else:
            status = "fail" if current == states.GATEWAY_ATTRIBUTION_MISMATCH else "pass"
            reason = ("A previously verified identity now has a gateway identity or token mismatch."
                      if status == "fail" else "The identity and final token counts still match.")
        rows.append({"check": CHECK, "scenario": alias, "scenario_label": alias,
                     "metric": "attribution_outcome", "aggregation": "observed",
                     "current": current, "baseline": old, "status": status, "reason": reason,
                     "current_samples": current_samples, "baseline_samples": baseline_samples,
                     "worsening": 100 if status == "fail" else 0,
                     "evidence_ids": evidence.get("request_ids", [])})
    return rows


def _compare_gateway_access(current, baseline, declarations, incompatibility, *, current_refs, old_refs):
    from .gateway_access import EVIDENCE_VERSION

    def normalized_reference(reference):
        if not isinstance(reference, dict):
            return None
        try:
            identity = TestIdentity.model_validate(reference, strict=True)
        except ValidationError:
            return None
        if "headers_env" not in reference:
            return reference
        headers = {name.lower(): env for name, env in identity.headers_env.items()}
        return {**reference, "headers_env": headers}

    def matched(policy, case):
        return next((row for row in policy.get("cases", [])
                     if all(row.get(field) == value for field, value in case.items())), {})

    def decision(row):
        observed = row.get("observed")
        return observed if observed in ("allow", "deny") else "unverified"

    current_policy = current.metrics.get("gateway_access", {})
    old_policy = baseline.metrics.get("gateway_access", {}) if baseline else {}
    current_refs = current_refs if isinstance(current_refs, dict) else {}
    old_refs = old_refs if isinstance(old_refs, dict) else {}
    evidence_matches = (current_policy.get("evidence_version") == EVIDENCE_VERSION
                        and old_policy.get("evidence_version") == EVIDENCE_VERSION)
    baseline_passed = (baseline is not None and baseline.status == "pass"
                       and old_policy.get("coverage_complete") is True
                       and current_policy.get("profile") == old_policy.get("profile") == "litellm")
    rows = []
    for case in declarations:
        latest, previous = matched(current_policy, case), matched(old_policy, case)
        observed, prior = decision(latest), decision(previous)
        status = "inconclusive"
        if incompatibility:
            reason = incompatibility
        elif not evidence_matches:
            reason = "Effective gateway credential evidence is missing. Rerun the access check and baseline."
        elif ((reference := normalized_reference(current_refs.get(case["identity"]))) is None
              or reference != normalized_reference(old_refs.get(case["identity"]))):
            reason = "Gateway test identity references differ."
        elif not baseline_passed or prior != case["expected"]:
            reason = "The baseline lacks a complete passing access matrix for these declarations."
        elif observed not in {"allow", "deny"}:
            reason = "The current run has no qualified access observation for this case."
        else:
            status = "pass" if observed == case["expected"] else "fail"
            reason = ("The observed decision still matches the declared policy." if status == "pass" else
                      "This previously passing access case now differs from the declared policy.")
        rows.append({"check": "gateway_access", "scenario": case["name"],
                     "identity": case["identity"], "expected": case["expected"],
                     "scenario_label": f'{case["name"]} ({case["identity"]}) · expected {case["expected"]}',
                     "metric": "policy_acceptance", "aggregation": "observed", "status": status,
                     "current": observed, "baseline": prior,
                     "current_samples": int(observed in {"allow", "deny"}),
                     "baseline_samples": int(prior in {"allow", "deny"}),
                     "threshold": 0, "worsening": 100 if status == "fail" else 0,
                     "reason": reason, "evidence_ids": [latest["request_id"]] if latest.get("request_id") else []})
    return rows


def _ordinary_timing_request(record):
    return (record.identity is None and "prefill" not in record.check_ids
            and record.scenario not in states.SETUP_PROBE_SCENARIOS)


def _request_timing_key(record):
    if not _ordinary_timing_request(record) or not _is_workload_digest(record.request_hash):
        return None
    position = record.workload.get("request_index")
    if (record.scenario == "pack_loaded" or position is not None) and (type(position) is not int or position < 0):
        return None
    return (record.scenario, record.condition_id, record.fixture_id, record.request_hash, record.stream,
            tuple(sorted(record.check_ids)), record.traffic_class, record.traffic_rate_rps, position)


def _request_workload(record):
    # Token probes and run-relative arrival and readiness times describe execution.
    # The saved condition and request hash identify the planned work.
    return {key: value for key, value in record.workload.items()
            if key not in {"token_evidence", "scheduled_ms", "ready_ms"}}


def _request_work_index(records):
    # Index failed and unmeasured siblings too. Dropping one can turn an
    # ambiguous repeat into an apparently unique match.
    pairs = {}
    ids = Counter(record.id for record in records)
    for record in records:
        key = _request_timing_key(record)
        if key is not None:
            pairs[key] = record if key not in pairs and ids[record.id] == 1 else None
    return pairs


def _request_start(record):
    start = record.dispatch_ms
    if start is None or not math.isfinite(start) or start < 0:
        raise ValueError("Unknown request dispatch")
    return start


def _request_timing_window(record):
    start, end = _request_start(record), record.completed_ms
    if end is None or not math.isfinite(end) or end < start:
        raise ValueError("Unknown request completion")
    return start, end


def _prefill_traffic_key(record):
    """Match the generated workload across runs without serving its random nonce again."""
    data = record.workload
    length, order, planned_cache = (data.get(key) for key in ("prefill_length", "order", "planned_cache"))
    if (record.check_ids != ["prefill"] or record.identity is not None
            or type(length) is not int or length != record.requested_input_tokens
            or record.fixture_id != f"prefill.{length}.v1"
            or type(order) is not int or order < 0
            or planned_cache not in ("unique", "repeat")
            or not _is_workload_digest(shape := data.get("prefill_shape_hash"))):
        return None
    band = "cold" if planned_cache == "unique" else "cache_hit"
    if record.scenario != f"prefill_{band}_{length}":
        return None
    return shape, order, planned_cache


def _prefill_nonce_relationships(run, config, targets):
    """Validate fresh prompts and exact repeats before removing nonce identity."""
    settings = _prefill_settings(config)
    if settings is None:
        return set(), set()
    cohorts = defaultdict(list)
    unique_by_hash = defaultdict(list)
    for record in run.requests:
        if record.target not in targets or "prefill" not in record.check_ids or record.sent is not True:
            continue
        if (key := _prefill_traffic_key(record)) is None:
            continue
        cohorts[record.target, record.requested_input_tokens].append((key, record))
        if key[2] == "unique" and _is_workload_digest(record.request_hash):
            unique_by_hash[record.target, record.request_hash].append(record)
    duplicate_uniques = set()
    for records in unique_by_hash.values():
        if len(records) > 1:
            # The earliest use is still fresh. Do not use persistence order to
            # decide which subsequent requests repeated that nonce.
            first, second, *rest = sorted(records, key=_request_start)
            if first.dispatch_ms == second.dispatch_ms:
                duplicate_uniques.add(id(first))
            duplicate_uniques.update(id(record) for record in (second, *rest))
    members = defaultdict(list)
    for check in run.checks:
        if check.id == "prefill" and check.target in targets:
            members[check.target].append(Counter(check.evidence_ids))
    ids = Counter(record.id for record in run.requests)
    validated = set()
    for (target, length), cohort in cohorts.items():
        if length not in settings.input_tokens or len(members[target]) != 1:
            continue
        cold = [(key, record) for key, record in cohort if key[2] == "unique"]
        repeats = [(key, record) for key, record in cohort if key[2] == "repeat"]
        if len(repeats) != 1 or sorted(key[1] for key, _ in cold) != list(range(settings.cold_repeats)):
            continue
        (repeat_key, repeat), = repeats
        previous_key, previous = max(cold, key=lambda row: row[0][1])
        membership = members[target][0]
        if (repeat_key[:2] != (previous_key[0], settings.cold_repeats) or id(previous) in duplicate_uniques
                or not _is_workload_digest(repeat.request_hash) or repeat.request_hash != previous.request_hash
                or any(not row.id or ids[row.id] != 1 or membership[row.id] != 1 or row.sent is not True
                       for row in (repeat, previous))):
            continue
        try:
            ordered = sorted(cold, key=lambda row: row[0][1])
            windows = [_request_timing_window(row) for _, row in ordered]
            starts = [start for start, _ in windows[1:]] + [_request_start(repeat)]
        except ValueError:
            continue
        if all(end <= start + WINDOW_TOLERANCE_MS for (_, end), start in zip(windows, starts)):
            validated.add(repeat.id)
    return duplicate_uniques, validated


def _request_endpoint_history(run, config, target):
    """Index relevant routing, preparation and request intervals within a recorded origin."""
    targets, identities = _endpoint_targets(config, target)
    if not identities.get(target):
        raise ValueError("Unknown request endpoint")

    @cache
    def route(name, identity=None):
        peer = targets[name]
        if identity is not None:
            bindings = peer["test_identities"][identity]
        else:
            bindings = peer
        return identities[name], peer.get("route"), peer.get("parent"), _inference_headers(bindings)

    preflights = [(route(name), count) for name, count in _endpoint_preflights(run, targets, identities)]
    duplicate_uniques, repeat_ids = _prefill_nonce_relationships(run, config, identities)
    rows = []
    unknown_from = math.inf
    for record in run.requests:
        if record.sent is False:
            continue
        if record.target not in targets:
            raise ValueError("Unknown traffic target")
        if record.target not in identities:
            continue
        start = _request_start(record)
        try:
            if not identities[record.target] or record.sent is not True:
                raise ValueError("Unknown endpoint traffic")
            start, end = _request_timing_window(record)
        except ValueError:
            # A late dispatch with incomplete completion evidence can only
            # affect a sample that reaches that dispatch.
            unknown_from = min(unknown_from, start)
            continue
        try:
            if not _is_workload_digest(record.request_hash):
                raise ValueError("Unknown request payload")
            timeout = (config["request_timeout_seconds"] if record.scenario == states.SETUP_PROBE_PERFORMANCE_EVIDENCE
                       else record.request_timeout_seconds)
            repeat = (record.workload.get("planned_cache") == "repeat"
                      or record.scenario.startswith("prefill_cache_hit_"))
            if id(record) in duplicate_uniques or (repeat and record.id not in repeat_ids):
                raise ValueError("Unverified prefill nonce relationship")
            work = (route(record.target, record.identity), record.scenario, record.condition_id,
                    record.fixture_id, _prefill_traffic_key(record) or record.request_hash, record.stream, timeout,
                    record.traffic_class, record.traffic_rate_rps, record.workload.get("request_index"),
                    record.http_status, request_outcome(record),
                    json.dumps(record.load_point, sort_keys=True, allow_nan=False))
            hash(work)  # Refuse malformed saved plan positions before indexing traffic.
        except (KeyError, TypeError, ValueError):
            # A later request with unknown work does not affect earlier samples.
            work = object()
        rows.append((start, end, work))
    # Completion only breaks ties between occurrences of identical work
    # dispatched at the same instant. Later persistence order is irrelevant.
    rows.sort(key=lambda row: row[:2])
    times = {}
    seen = Counter()
    for start, end, work in rows:
        seen[work] += 1
        occurrence = work, seen[work]
        times[occurrence] = (start, end)
    return route(target), preflights, times, unknown_from


def _traffic_prefixes(current, baseline):
    """Test equality of chronological work prefixes without materializing one per request."""
    ranks = {work: index for index, (_, work) in enumerate(baseline, 1)}
    maximum = 0
    shared = [True]
    for length, (_, work) in enumerate(current, 1):
        maximum = max(maximum, ranks.get(work, len(baseline) + 1))
        # Equal-length prefixes contain the same work exactly when every
        # current occurrence appears within the baseline prefix.
        shared.append(maximum == length and length <= len(baseline))
    return shared


def _request_traffic_comparison(report, baseline, config, old_config, target):
    if any("proxy" not in cfg or (cfg["proxy"] is not None and not isinstance(cfg["proxy"], str))
           for cfg in (config, old_config)):
        raise ValueError("Unknown inference proxy")
    if (config["proxy"] != old_config["proxy"]
            or (config.get("restart_target") == target) != (old_config.get("restart_target") == target)):
        return None
    routing, probes, times, unknown_from = _request_endpoint_history(report, config, target)
    old_routing, old_probes, old_times, old_unknown = _request_endpoint_history(baseline, old_config, target)
    if routing != old_routing or probes != old_probes:
        return None

    def boundaries(intervals, index):
        return sorted(((interval[index], work) for work, interval in intervals.items()), key=lambda row: row[0])

    starts, ends = boundaries(times, 0), boundaries(times, 1)
    old_starts, old_ends = boundaries(old_times, 0), boundaries(old_times, 1)
    start_prefixes = _traffic_prefixes(starts, old_starts)
    end_prefixes = _traffic_prefixes(ends, old_ends)
    conflict = min(_serial_order_conflicts(times, old_times, require_non_overlap=True), default=math.inf)
    old_conflict = min(_serial_order_conflicts(old_times, times, require_non_overlap=True), default=math.inf)
    start_times, end_times, old_start_times, old_end_times = (
        [time for time, _ in rows] for rows in (starts, ends, old_starts, old_ends)
    )

    def reason(current, old):
        try:
            start, end = _request_timing_window(current)
            old_start, old_end = _request_timing_window(old)
        except ValueError:
            return "endpoint_traffic_unavailable"
        if unknown_from < end - WINDOW_TOLERANCE_MS or old_unknown < old_end - WINDOW_TOLERANCE_MS:
            return "endpoint_traffic_unavailable"
        began = bisect_left(start_times, end - WINDOW_TOLERANCE_MS)
        old_began = bisect_left(old_start_times, old_end - WINDOW_TOLERANCE_MS)
        finished = bisect_right(end_times, start + WINDOW_TOLERANCE_MS)
        old_finished = bisect_right(old_end_times, old_start + WINDOW_TOLERANCE_MS)
        if (began != old_began or not start_prefixes[began]
                or finished != old_finished or not end_prefixes[finished]
                or start + WINDOW_TOLERANCE_MS >= conflict
                or old_start + WINDOW_TOLERANCE_MS >= old_conflict):
            return "endpoint_traffic_differs"
        return None

    return reason


def _request_timings(current, previous, traffic, *, settings_differ=False):
    measured = [record for record in current if record.prefill is not None and _ordinary_timing_request(record)]
    if not measured:
        return [], {}
    if settings_differ:
        return [], {"comparison_settings_differ": len(measured)}
    traffic_reason, traffic_error = traffic()
    if traffic_error:
        return [], {traffic_error: len(measured)}

    current_index, previous_index = _request_work_index(current), _request_work_index(previous)
    rows = []
    exclusions = Counter()

    def change(before, after):
        return {"baseline": before, "current": after, "delta": after - before}

    for record in measured:
        key = _request_timing_key(record)
        old = previous_index.get(key)
        if current_index.get(key) is not record or old is None or record.load_point != old.load_point:
            exclusions["request_work_differs"] += 1
        elif _request_workload(record) != _request_workload(old):
            exclusions["request_work_differs"] += 1
        elif (work := prompt_work(record)) is None or work != prompt_work(old):
            exclusions["prefill_evidence_unavailable"] += 1
        elif reason := traffic_reason(record, old):
            exclusions[reason] += 1
        else:
            first = None
            if record.timing_schema == old.timing_schema and all(map(qualified_first_output, (record, old))):
                first = change(old.first_output_ms, record.first_output_ms)
            rows.append({"request_id": record.id, "baseline_request_id": old.id,
                         "scenario": record.scenario, "fixture_id": record.fixture_id,
                         "prefill_ms": change(old.prefill.duration_ms, record.prefill.duration_ms),
                         "first_output_ms": first})
    return rows, dict(exclusions)


PREFILL_RATE_EXCLUSION_LABELS = {
    "comparison_settings_differs": "Comparison settings differ",
    "prefill_evidence_unavailable": "Prefill evidence unavailable",
    "prefill_evidence_invalid": "Saved prefill evidence is inconsistent",
    "prefill_definition_differs": "Prefill measurement version differs or is unavailable",
    "prefill_engine_version_unavailable": "Ollama version not reported or changed during the run",
    "prefill_build_differs": "Engine builds differ",
    "request_work_differs": "Prompt work or request settings differ",
    "endpoint_traffic_unavailable": "Endpoint traffic evidence unavailable",
    "endpoint_traffic_differs": "Endpoint traffic or routing differs",
}


def _prefill_window_omissions(report, baseline):
    """Identify lengths unique to each run whose window skip is attested for every target."""
    configs = [run.manifest.get("config", {}) for run in (report, baseline)]
    latest, prior = (_prefill_settings(config) for config in configs)
    if (latest is None or prior is None or latest.input_tokens == prior.input_tokens
            or latest.max_tokens != prior.max_tokens or latest.cold_repeats != prior.cold_repeats):
        return None

    def effective_prefill(run):
        effective = run.manifest.get("effective_checks")
        return effective.get("prefill") if isinstance(effective, dict) else None

    current_effective, old_effective = effective_prefill(report), effective_prefill(baseline)
    if (not isinstance(current_effective, dict) or current_effective != old_effective
            or not current_effective.get("request_timeout_seconds")):
        return None

    current, old = set(latest.input_tokens), set(prior.input_tokens)
    omitted = current - old, old - current
    for run, config, settings, extra in zip((report, baseline), configs, (latest, prior), omitted):
        if extra and not _prefill_window_skipped(run, config, settings, extra):
            return None
    return omitted


def _prefill_window_skipped(run, config, settings, lengths):
    from .prefill import (
        CACHE_HIT, COLD, DEFINITION_ID, INPUT_TOKEN_TOLERANCE, THRESHOLDS, condition_summary_matches, scenario,
    )
    from .workload_versions import WORKLOAD_VERSIONS

    if not is_supported_schema(run.schema_version) or run.manifest.get("prefill_workload_version") != WORKLOAD_VERSIONS["prefill"]:
        return False
    targets = config.get("targets")
    if not isinstance(targets, list) or not targets:
        return False
    if any(not isinstance(target, dict) or not isinstance(target.get("name"), str) for target in targets):
        return False

    scenario_ids = {scenario(condition, length) for length in lengths for condition in (COLD, CACHE_HIT)}
    scenario_ids.update(f"prefill_preparation_{length}" for length in lengths)
    if any(record.scenario in scenario_ids or record.condition_id in scenario_ids
           or ("prefill" in record.check_ids and any(
               record.workload.get("prefill_length") == length or record.requested_input_tokens == length
               or record.fixture_id == f"prefill.{length}.v1"
               for length in lengths))
           for record in run.requests):
        return False

    for target in targets:
        name = target["name"]
        checks = [check for check in run.checks if check.id == "prefill" and check.target == name]
        if len(checks) != 1:
            return False
        summary = checks[0].metrics.get("prefill")
        if (not isinstance(summary, dict) or summary.get("definition") != {"id": DEFINITION_ID, "thresholds": THRESHOLDS}
                or not isinstance(entries := summary.get("lengths"), list)):
            return False
        for length in lengths:
            selected = [entry for entry in entries
                        if isinstance(entry, dict) and type(entry.get("requested_input_tokens")) is int
                        and entry["requested_input_tokens"] == length]
            if len(selected) != 1:
                return False
            entry = selected[0]
            if (type(window := entry.get("window")) is not int or window <= 0
                    or not isinstance(source := entry.get("window_source"), str) or not source
                    or not isinstance(conditions := entry.get("conditions"), dict)):
                return False
            local_count = entry.get("local_input_tokens")
            tolerance = length * INPUT_TOKEN_TOLERANCE
            if type(local_count) is not int or local_count <= 0 or abs(local_count - length) > tolerance:
                return False
            # Only the first calibration count was saved. A later prompt may have been longer.
            max_input_tokens = local_count if settings.cold_repeats == 1 else length + math.floor(tolerance)
            if max_input_tokens + settings.max_tokens <= window:
                return False
            for condition, planned in ((COLD, settings.cold_repeats), (CACHE_HIT, 1)):
                saved = conditions.get(condition)
                rows = [row for row in run.conditions if row.get("target") == name
                        and row.get("condition_id") == scenario(condition, length)]
                if not condition_summary_matches(
                    saved, [], condition=condition, length=length, planned=planned,
                    include_first_output=True, window_exceeded=True,
                ):
                    return False
                if len(rows) != 1:
                    return False
                row = rows[0]
                if (row.get("planned_kind") != "exact" or row.get("check_id") != "prefill"
                        or row.get("planned_condition") is not True or row.get("lifecycle_status") != "finished"
                        or row.get("status") != states.CONDITION_AGGREGATE_SKIPPED
                        or row.get("aggregate_status") != states.CONDITION_AGGREGATE_SKIPPED
                        or row.get("request_statuses") != {}):
                    return False
                counts = dict.fromkeys(("sent", "started", "running", "completed", "failed"), 0)
                counts.update(planned=planned, not_sent=planned, not_started=planned)
                if any(type(row.get(key)) is not int or row[key] != count for key, count in counts.items()):
                    return False
    return True

def _prefill_saved_positions(run, target, settings):
    from .first_answer import TIMING_MEASUREMENT_VERSION
    from .prefill import COLD, DEFINITION_ID, THRESHOLDS
    from .workload_versions import WORKLOAD_VERSIONS

    checks = [check for check in run.checks if check.target == target and check.id == "prefill"]
    if len(checks) != 1 or not is_supported_schema(run.schema_version):
        return {}, "prefill_evidence_unavailable"
    timing_version = run.manifest.get("timing_measurement_version")
    if type(timing_version) is not int or timing_version != TIMING_MEASUREMENT_VERSION:
        return {}, "endpoint_traffic_unavailable"
    check = checks[0]
    summary = check.metrics.get("prefill")
    if not isinstance(summary, dict) or not isinstance(entries := summary.get("lengths"), list):
        return {}, "prefill_evidence_invalid"
    version = run.manifest.get("prefill_workload_version")
    if (type(version) is not int or version != WORKLOAD_VERSIONS["prefill"]
            or summary.get("definition") != {"id": DEFINITION_ID, "thresholds": THRESHOLDS}):
        return {}, "prefill_definition_differs"
    if run.manifest.get("outcome_counting_version") != states.OUTCOME_COUNTING_VERSION:
        return {}, "prefill_evidence_unavailable"

    ids = Counter(record.id for record in run.requests)
    members = Counter(check.evidence_ids)
    by_length = defaultdict(list)
    for record in run.requests:
        if record.target != target or "prefill" not in record.check_ids:
            continue
        length = record.workload.get("prefill_length")
        if type(length) is int and record.workload.get("planned_cache") == "unique":
            by_length[length].append(record)
    digests = Counter(record.request_hash for cohort in by_length.values() for record in cohort
                      if _is_workload_digest(record.request_hash))

    saved = defaultdict(list)
    for entry in entries:
        if isinstance(entry, dict) and type(length := entry.get("requested_input_tokens")) is int:
            saved[length].append(entry)
    positions = {}
    for length in settings.input_tokens:
        if len(saved[length]) != 1:
            continue
        conditions = saved[length][0].get("conditions")
        cold = conditions.get(COLD) if isinstance(conditions, dict) else None
        if (not isinstance(cold, dict) or type(cold.get("planned")) is not int
                or cold["planned"] != settings.cold_repeats
                or not isinstance(request_ids := cold.get("request_ids"), list)
                or any(not isinstance(value, str) for value in request_ids)
                or Counter(request_ids) != Counter(record.id for record in by_length[length])):
            continue
        cohort = {}
        for record in by_length[length]:
            if (not record.id or ids[record.id] != 1 or members[record.id] != 1
                    or not _is_workload_digest(record.request_hash) or digests[record.request_hash] != 1
                    or (key := _prefill_traffic_key(record)) is None
                    or key[1] >= settings.cold_repeats or key[1] in cohort):
                break
            cohort[key[1]] = record
        else:
            positions[length] = (dict(sorted(cohort.items())), cold)
    return positions, None


def ollama_version(run, target) -> str | None:
    """Return the one version Ollama itself reported, if discovery read it at both the start and end of the run."""
    try:
        observation = run.observations["targets"][target]
        history = observation["deployment_history"]
        reported = [snapshot["fields"].get("runtime.version", {}).get("reported")
                    for snapshot in (observation["deployment"], *history)]
        # A read during the run can time out under load. Without the last one, a version change could go unseen.
        if not history or reported[0] is None or reported[-1] is None:
            return None
        # A configured collector can replace the version Ollama reported with a stale one.
        (provenance, version), = {(fact["provenance"], fact["value"]) for fact in reported if fact is not None}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return version if provenance == "runtime-reported" and isinstance(version, str) and version else None


def _prefill_engine_build(run, target, record):
    """Identify the source and build behind a rate, or None when the Ollama version is not established."""
    source = record.prefill.source
    if source == "llamacpp.timings":
        return source, record.prefill_build_sha256
    version = ollama_version(run, target)
    return None if version is None else (source, version)


def _compare_prefill_rates(report, baseline, target, config, old_config, traffic, *, settings_differ):
    """Describe cold rates only when each planned position has comparable saved evidence."""
    from .prefill import COLD, DEFINITION_ID, condition_summary_matches, prefill_rate

    latest, prior = _prefill_settings(config), _prefill_settings(old_config)
    if latest is None and prior is None:
        return []
    current, current_error = _prefill_saved_positions(report, target, latest) if latest else ({}, None)
    old, old_error = _prefill_saved_positions(baseline, target, prior) if prior else ({}, None)
    # The allowed lengths come from the actual saved settings, never model defaults.
    lengths = sorted(set(latest.input_tokens if latest else ()) | set(prior.input_tokens if prior else ()))

    def compare_pair(record, previous):
        if record is None or previous is None:
            return "prefill_evidence_unavailable", None
        if (record.workload.get("prefill_definition") != DEFINITION_ID
                or previous.workload.get("prefill_definition") != DEFINITION_ID):
            return "prefill_definition_differs", None
        rate, old_rate = prefill_rate(record), prefill_rate(previous)
        if rate is None or old_rate is None:
            return "prefill_evidence_unavailable", None
        build, old_build = _prefill_engine_build(report, target, record), _prefill_engine_build(baseline, target, previous)
        if build is None or old_build is None:
            return "prefill_engine_version_unavailable", None
        if build != old_build:
            return "prefill_build_differs", None
        if (_prefill_traffic_key(record) != _prefill_traffic_key(previous)
                or record.requested_max_tokens != latest.max_tokens
                or previous.requested_max_tokens != prior.max_tokens
                or prompt_work(record, allow_budget_exhausted=True)
                != prompt_work(previous, allow_budget_exhausted=True)):
            return "request_work_differs", None
        if any(type(timeout) not in (int, float) or not 0 < timeout <= float_info.max
               for timeout in (record.request_timeout_seconds, previous.request_timeout_seconds)):
            return "endpoint_traffic_unavailable", None
        endpoint_reason, traffic_error = traffic()
        if reason := traffic_error or endpoint_reason(record, previous):
            return reason, None
        return None, (rate, old_rate)

    result = []
    for length in lengths:
        planned = max(settings.cold_repeats for settings in (latest, prior)
                      if settings is not None and length in settings.input_tokens)
        exclusions = Counter()
        matched = []
        change = None
        reason = current_error or old_error
        if (settings_differ or latest is None or prior is None or length not in latest.input_tokens
                or length not in prior.input_tokens or latest.cold_repeats != prior.cold_repeats
                or latest.max_tokens != prior.max_tokens):
            reason = "comparison_settings_differs"
        elif reason is None and (length not in current or length not in old):
            reason = "prefill_evidence_invalid"
        if reason is not None:
            exclusions[reason] = planned
        else:
            (current_positions, current_summary), (old_positions, old_summary) = current[length], old[length]
            for position in range(planned):
                reason, rates = compare_pair(current_positions.get(position), old_positions.get(position))
                if reason:
                    exclusions[reason] += 1
                else:
                    matched.append(rates)
            if len(matched) == planned:
                after, before = (median(side) for side in zip(*matched))
                one_build = len({_prefill_engine_build(report, target, record) for record in current_positions.values()}) == 1
                summaries_agree = all(
                    summary.get("state") == states.PREFILL_MEASURED and summary.get("n") == planned
                    and condition_summary_matches(summary, positions.values(), condition=COLD, length=length, planned=planned)
                    for positions, summary in ((current_positions, current_summary), (old_positions, old_summary))
                )
                if one_build and summaries_agree:
                    change = {"baseline": before, "current": after, "delta": after - before}
                else:
                    matched.clear()
                    exclusions["prefill_evidence_invalid" if one_build else "prefill_build_differs"] = planned
        result.append({"input_tokens": length, "matched": len(matched), "planned": planned,
                       "tokens_per_second": change, "exclusions": dict(exclusions)})
    return result


def _cancellation_grading(check: CheckResult | None) -> int | None:
    results = check.metrics.get("cancellation_results") if check else None
    if not isinstance(results, dict):
        return None
    statuses = (states.CHECK_PASS, states.CHECK_FAIL, states.CHECK_INCONCLUSIVE)
    for key in CANCELLATION_SECTIONS:
        section = results.get(key)
        if not isinstance(section, dict) or section.get("status") not in statuses:
            return None
    answer = results["answer"]
    counts = correct, scored, attempted = [answer.get(key) for key in ("correct", "scored", "attempted")]
    evidence = answer.get("evidence_ids")
    if (not all(type(count) is int for count in counts) or not 0 <= correct <= scored <= attempted
            or not isinstance(evidence, list) or not all(isinstance(rid, str) and rid for rid in evidence)):
        return None
    if "grading_version" not in answer:
        # The historical answer row had one cohort and no copy, reply, or attribution fields.
        if (answer.keys() == {"title", "status", "summary", "correct", "scored", "attempted", "evidence_ids"}
                and len(evidence) == attempted):
            return 1
        return None
    version = answer["grading_version"]
    if type(version) is not int or version != ANSWER_GRADING_VERSION:
        return None
    counts = copy_correct, copy_scored, copy_attempted, received, sent = [
        answer.get(key) for key in ("copy_correct", "copy_scored", "copy_attempted", "replies_received",
                                    "replies_attempted")]
    if not all(type(count) is int and count >= 0 for count in counts):
        return None
    facts, label = answer.get("facts"), answer.get("label")
    if (not isinstance(label, str) or not label
            or not isinstance(facts, list) or not all(isinstance(fact, str) for fact in facts)
            or "copy_cause" not in answer or not isinstance(answer["copy_cause"], (str, type(None)))):
        return None
    # Client copy probes are a subset of both the graded cohort and the follow-up requests.
    if (0 <= copy_correct <= copy_scored <= copy_attempted <= min(attempted, sent)
            and copy_correct <= correct and copy_scored - copy_correct <= scored - correct
            and copy_scored <= received <= sent <= len(evidence)
            and copy_attempted - copy_scored <= attempted - scored):
        return version
    return None


def _unscored_by_older_rules(run: RunReport) -> dict[str, RequestRecord]:
    """Answers, by request id, that an older scoring version left unscored and the current rules may count as wrong."""
    if run.manifest.get("answer_scoring_version", 1) == states.ANSWER_SCORING_VERSION:
        return {}

    # Configurations gained this key after replies gained the warning, so with it a missing warning means no loop.
    warned = "prefill" in run.manifest.get("config", {})

    def may_repeat(record: RequestRecord) -> bool:
        if warned or "repeated_tail" in record.response_warnings:
            return "repeated_tail" in record.response_warnings
        if not record.output:
            return record.output_chars >= _MIN_REPEATED_CHARS
        return "repeated_tail" in _response_warnings(final_answer(record.output)[0])

    return {r.id: r for r in run.requests if r.valid and r.finish_reason == "length" and r.score is None
            and r.evaluation and r.evaluation.scorer in {"exact", "contains"} and may_repeat(r)}


def compare_baseline(report: RunReport, baseline: RunReport) -> RunReport:
    """Return a new report with explicit baseline evidence; never mutate or promote a baseline."""
    from .answer_changes import answer_changes, saved_answers
    from .gateway_policy import VERSION as POLICY_VERSION

    result = report.model_copy(deep=True)
    result.checks = [check for check in result.checks if check.id != "baseline"]
    reason_details = {}
    reasons = _settings_reasons(report, baseline, details=reason_details)
    config = report.manifest.get("config", {})
    limits = config.get("limits", {})
    minimum = max(2, int(limits.get("min_samples", 5)))
    threshold = float(limits.get("regression_percent", 20))
    rate_threshold = float(limits.get("regression_rate_points", 5))
    old_config = baseline.manifest.get("config", {})
    changed_grading, older_grading = _changed_grading(report, baseline)
    access_only = all(
        isinstance(checks := cfg.get("checks"), list) and "gateway_access" in checks
        and not any(_uses_shared_request_options(cfg, check) for check in checks)
        for cfg in (config, old_config)
    )
    cancellation_selected = any(
        isinstance(checks := cfg.get("checks"), list) and "cancellation" in checks
        for cfg in (config, old_config)
    )
    older_unscored = {}
    if report.manifest.get("answer_scoring_version", 1) != baseline.manifest.get("answer_scoring_version", 1):
        older_unscored = {"current": _unscored_by_older_rules(report), "baseline": _unscored_by_older_rules(baseline)}
    old_targets = {t["name"]: t for t in old_config.get("targets", [])}
    targets = config.get("targets", [])
    comparison: dict[str, Any] = {
        "run_id": baseline.run_id, "status": "inconclusive", "targets": [],
        "min_samples": minimum, "regression_threshold": threshold,
        "regression_rate_threshold": rate_threshold,
        "deployment_changes_establish_causality": False,
        "source_outcome": baseline.overall,
        "acceptance": {label: _acceptance_status(run)
                       for label, run in (("baseline", baseline), ("current", report))},
        "source_started_at": baseline.started_at, "source_finished_at": baseline.finished_at,
        "method": "Per check/scenario; medians for timing and means for rates; "
                  "400 deterministic bootstrap resamples, 95% sample intervals. "
                  "Rates use a percentage-point threshold; timing and output rate use relative percent. "
                  "Output token rate is end-to-end server-reported output tokens / elapsed seconds. "
                  "Intervals describe within-run variation, not cross-run environmental stability. "
                  "Per-user shared-window delivery compares observed common-window rates without a confidence interval. "
                  "Gateway attribution compares qualified identity and token outcomes without a confidence interval. "
                  "Gateway policy acceptance compares qualified observations under matching declarations without timing inference.",
    }
    current_by_target, baseline_by_target = defaultdict(list), defaultdict(list)
    for record in report.requests:
        current_by_target[record.target].append(record)
    for record in baseline.requests:
        baseline_by_target[record.target].append(record)
    answer_runs = {"current_run": saved_answers(report), "baseline_run": saved_answers(baseline)}
    current_ids, old_ids = (Counter(record.id for record in run.requests) for run in (report, baseline))

    for target in targets or [{"name": "unknown"}]:
        name = target["name"]
        target_reasons = list(reasons)
        target_details = dict(reason_details)
        saturated_runs = [label for label, run in (("Current", report), ("Baseline", baseline))
                          if _generator_saturated(run, name)]
        old_target = old_targets.get(name)
        identity_changes = {}
        identity_reasons = []
        if old_target is None:
            _comparison_reason(identity_reasons, target_details, "Target is absent from the baseline.",
                               "target_absent", side="baseline")
        else:
            for key in ("model", "url", "route", "parent"):
                current, previous = target.get(key), old_target.get(key)
                current_known, previous_known = key in target, key in old_target
                text = f"Target {key} differs or is unknown."
                if key == "url":
                    current_url, previous_url = _recorded_url(current), _recorded_url(previous)
                    current_known, previous_known = current_url is not None, previous_url is not None
                    text = _target_url_reason(current_url, previous_url)
                    current = current if current_known else None
                    previous = previous if previous_known else None
                if not (current_known and previous_known) or current != previous:
                    _comparison_reason(identity_reasons, target_details, text,
                                       "target_differs" if current_known and previous_known else "target_unknown",
                                       key, current, previous, side=_missing_side(current_known, previous_known))
            for key in set(target.get("identity", {})) | set(old_target.get("identity", {})):
                previous, current = old_target.get("identity", {}).get(key), target.get("identity", {}).get(key)
                if previous != current:
                    identity_changes[key] = {"baseline": previous, "current": current}
        target_reasons.extend(identity_reasons)
        current_deployment = report.observations.get("targets", {}).get(name, {}).get("deployment")
        old_deployment = baseline.observations.get("targets", {}).get(name, {}).get("deployment")
        configuration_diff = deployment_diff(current_deployment, old_deployment)
        placement = placement_comparison((current_deployment or {}).get("model_placement"),
                                         (old_deployment or {}).get("model_placement"))
        current_observed = report.observations.get("targets", {}).get(name)
        baseline_observed = baseline.observations.get("targets", {}).get(name)
        host_memory = host_memory_comparison((current_observed or {}).get("host_memory"),
                                             (baseline_observed or {}).get("host_memory"),
                                             current_target=current_observed is not None,
                                             baseline_target=baseline_observed is not None)
        consistency_changes = []
        for check in report.checks:
            if check.target == name and check.id == "consistency":
                previous = next((c for c in baseline.checks if c.target == name and c.id == "consistency"), None)
                for scenario, bucket in check.metrics.get("buckets", {}).items():
                    old_bucket = previous.metrics.get("buckets", {}).get(scenario, {}) if previous else {}
                    consistency_changes.append({"scenario": scenario,
                        "current_agreement": bucket.get("agreement_rate"),
                        "baseline_agreement": old_bucket.get("agreement_rate"),
                        "comparable": not target_reasons,
                        "interpretation": "Repeatability and task correctness are separate. Different answers alone do not prove regression."})
        rows = _compare_gateway_attribution(report, baseline, name, not target_reasons, target, old_target or {})
        current_access = next((check for check in report.checks if check.id == "gateway_access"
                               and check.target == name and check.required), None)
        access_reasons = list(identity_reasons) + [text for text in reasons
                                                  if reason_details[text]["code"] in {"outcome_counting_differs", "outcome_counting_outdated"}]
        if current_access and "gateway_access" in config.get("checks", []):
            old_access = next((check for check in baseline.checks if check.id == "gateway_access"
                               and check.target == name and check.required), None)
            try:
                access_settings = GatewayAccess.model_validate(config.get("gateway_access"))
            except ValidationError:
                access_settings = None
            try:
                old_access_settings = GatewayAccess.model_validate(old_config.get("gateway_access"))
            except ValidationError:
                old_access_settings = None
            # Access sends its own fixed probes. Shared timing, fixture settings and
            # limits only matter to Access when they leave a case without evidence.
            if not all(is_supported_schema(run.schema_version) for run in (report, baseline)):
                _comparison_reason(access_reasons, target_details, "Report schema versions differ.",
                                          "schema_differs", side=_missing_side(*[
                                              is_supported_schema(run.schema_version) for run in (report, baseline)]))
            elif any(type(version) is not int or version != 2
                     for version in (config.get("config_version", 2), old_config.get("config_version", 2))):
                _comparison_reason(access_reasons, target_details, "Recorded configuration has an unsupported config_version.",
                                          "config_unsupported", key="config_version", side=_missing_side(*[type(cfg.get("config_version", 2)) is int and cfg.get("config_version", 2) == 2
                                                              for cfg in (config, old_config)]))
            elif not isinstance(old_checks := old_config.get("checks"), list) or "gateway_access" not in old_checks:
                _comparison_reason(access_reasons, target_details, "The baseline did not record a gateway access check.",
                                          "gateway_access_missing", side="baseline")
            elif (access_settings is None or old_access_settings is None
                  or access_settings.model_dump(exclude={"auth_header"}) != old_access_settings.model_dump(exclude={"auth_header"})
                  or (access_settings.auth_header or "").lower() != (old_access_settings.auth_header or "").lower()):
                _comparison_reason(access_reasons, target_details, "Gateway access settings differ or are missing.",
                                          "gateway_access_settings_unknown" if access_settings is None or old_access_settings is None else "gateway_access_settings_differs", key="gateway_access", side=_missing_side(access_settings is not None, old_access_settings is not None))
            elif not access_reasons:
                uses_tls = any(isinstance(url, str) and url.lower().startswith("https://")
                               for url in (target["url"], config.get("proxy")))
                if (config.get("proxy") != old_config.get("proxy")
                        or (uses_tls and config.get("ca_bundle") != old_config.get("ca_bundle"))):
                    _comparison_reason(access_reasons, target_details, "Gateway access transport settings differ.",
                                          "gateway_access_transport_differs")
                else:
                    version = report.manifest.get("gateway_access_workload_version")
                    old_version = baseline.manifest.get("gateway_access_workload_version")
                    if type(version) is not int or type(old_version) is not int or version != old_version:
                        _comparison_reason(
                            access_reasons, target_details,
                            "Gateway access workload version differs or is missing. Rerun the access check and baseline.",
                            "gateway_access_workload_version_differs" if type(version) is int and type(old_version) is int
                            else "gateway_access_workload_version_unknown", "gateway_access_workload_version",
                            version, old_version, side=_missing_side(type(version) is int, type(old_version) is int))
            if access_settings is not None:
                rows.extend(_compare_gateway_access(current_access, old_access,
                                                    [case.model_dump() for case in access_settings.cases],
                                                    " ".join(access_reasons),
                                                    current_refs=target.get("test_identities"),
                                                    old_refs=(old_target or {}).get("test_identities")))
        for current_check in report.checks:
            if current_check.id != "gateway_policy" or current_check.target != name or not current_check.required:
                continue
            current_policy = current_check.metrics.get("gateway_policy", {})
            old_check = next((check for check in baseline.checks
                              if check.id == "gateway_policy" and check.target == name and check.required), None)
            old_policy = old_check.metrics.get("gateway_policy", {}) if old_check else {}
            try:
                settings = GatewayPolicy.model_validate(config.get("gateway_policy"))
                old_settings = GatewayPolicy.model_validate(old_config.get("gateway_policy"))
            except ValidationError:
                settings = old_settings = None
            current_refs = target.get("test_identities") or {}
            old_refs = (old_target or {}).get("test_identities") or {}
            refs_match = settings is not None and all(
                user.identity in current_refs and current_refs[user.identity] == old_refs.get(user.identity)
                for user in settings.users)
            current_users, old_users = current_policy.get("users", []), old_policy.get("users", [])
            identities = {user.identity for user in settings.users} if settings else set()
            outcomes_match = all(len(users) == len(identities)
                                 and {user.get("identity") for user in users} == identities
                                 for users in (current_users, old_users))
            version = report.manifest.get("gateway_policy_workload_version")
            old_version = baseline.manifest.get("gateway_policy_workload_version")
            compatible = (not target_reasons and refs_match and outcomes_match
                          and type(version) is int and type(old_version) is int and version == old_version
                          and current_policy.get("version") == old_policy.get("version") == POLICY_VERSION
                          and settings == old_settings
                          and settings.model_dump(mode="json") == current_policy.get("settings") == old_policy.get("settings")
                          and old_check is not None and old_check.status == "pass"
                          and old_policy.get("qualification") == "observed")
            status = (current_check.status if compatible and current_check.status in {"pass", "fail"}
                      else "inconclusive")
            rows.append({"check": "gateway_policy", "scenario": "gateway_policy", "scenario_label": "Whole policy",
                "metric": "policy_acceptance", "aggregation": "observed",
                "status": status, "current": current_policy.get("qualification"),
                "baseline": old_policy.get("qualification"),
                "current_samples": sum(user["dispatched"] for user in current_users),
                "baseline_samples": sum(user["dispatched"] for user in old_users),
                "current_outcomes": current_users, "baseline_outcomes": old_users,
                "qualification": current_policy.get("qualification"), "threshold": 0,
                "worsening": 100 if status == "fail" else 0,
                "reason": current_check.summary if compatible else
                          "Policy identities, outcomes, settings, source, summary version or qualified passing baseline do not match.",
                "evidence_ids": [request_id for user in current_users for request_id in user["request_ids"]]})
        slot_changes = _scheduled_user_slot_changes(report, baseline, name)
        user_details = []
        older_scoring_sides = {check: side for side, records in older_unscored.items()
                               for record in records.values() if record.target == name for check in record.check_ids}
        regraded_checks = set()
        # Multi-user counts a wrong answer as an error, so grades reach every row, including timing.
        if not target_reasons and _grades_differ(changed_grading, [
                record for record in current_by_target[name] + baseline_by_target[name]
                if "multi_user" in record.check_ids]):
            regraded_checks.add("multi_user")
        user_rows, user_reasons = ([], []) if "multi_user" in older_scoring_sides else _compare_user_delivery(
            report, baseline, name, target_reasons or sorted(regraded_checks), threshold, slot_changes, details=user_details)
        rows.extend(user_rows)
        qualified_user_probes = {row["scenario"] for row in user_rows if row.get("timing_exposure_qualified")}
        # Optional observations and checks without inference/acceptance cohorts
        # do not participate in baseline verdicts or sample-collection guidance.
        non_request_checks = {"gpu", "scale_down", "prefill"}
        non_verdict_checks = non_request_checks | {
            check.id for run in (report, baseline) for check in run.checks
            if check.target == name and not check.required
        }
        load_tests = (_compare_load_tests(report, baseline, name, target_reasons)
                      if "load" not in non_verdict_checks else None)
        if any(row.get("reason_code") == "grading_differs" for row in (load_tests or {}).get("points", [])):
            regraded_checks.add("load")
        load_exclusions = []
        observed_outputs = []
        load_points = {label: {point['id']: point for check in run.checks
                              if check.id == 'load' and check.target == name
                              for point in check.metrics.get('points', [])}
                       for label, run in (("Current", report), ("Baseline", baseline))}
        def load_shape_shares(run):
            counts = defaultdict(Counter)
            for record in run.requests:
                point = record.load_point or {}
                if record.target == name and "load" in record.check_ids and point.get("point_id"):
                    counts[point["point_id"]][point.get("shape")] += 1
            return {point_id: {shape: Fraction(count, sum(shapes.values())) for shape, count in shapes.items()}
                    for point_id, shapes in counts.items()}
        current_shares, old_shares = load_shape_shares(report), load_shape_shares(baseline)
        current_groups, old_groups = _groups(report.requests, name), _groups(baseline.requests, name)
        group_keys = set(current_groups) | set(old_groups)
        cancellation_reason = None
        cancellation_side = None
        if cancellation_selected and "cancellation" not in non_verdict_checks:
            cancellation_checks = [
                next((check for check in run.checks if check.id == "cancellation" and check.target == name
                      and check.status != states.CHECK_SKIPPED), None)
                for run in (report, baseline)
            ]
            current_grade, old_grade = map(_cancellation_grading, cancellation_checks)
            if current_grade is None or old_grade is None:
                cancellation_reason = "Cancellation grading is missing or invalid. Rerun the affected cancellation checks."
                cancellation_side = _missing_side(current_grade, old_grade)
            elif current_grade != old_grade:
                cancellation_side = "current" if current_grade < old_grade else "baseline"
                cancellation_reason = (f"Cancellation verdict definitions differ. Rerun the {cancellation_side} run "
                                       "to record the current cancellation answer grading.")
        if not target_reasons:
            for check, scenario in sorted(group_keys):
                if check == "gateway_policy":
                    continue
                if (check in non_verdict_checks or (check == "cancellation" and cancellation_reason)
                        or (check == "multi_user" and (check in regraded_checks or check in older_scoring_sides))):
                    continue
                current_records = current_groups.get((check, scenario), [])
                old_records = old_groups.get((check, scenario), [])
                record_cohorts = current_records, old_records
                conversation_user = check == "multi_user" and any(
                    r.workload.get("session_id") for cohort in record_cohorts for r in cohort)
                point_records = current_records or old_records
                workload = point_records[0].workload
                if check == "multi_user" and workload.get("window_id") in slot_changes:
                    continue
                unqualified_user_probe = (check == "multi_user" and workload.get("scenario") == "noisy_neighbors"
                                          and workload.get("role") == "probe" and scenario not in qualified_user_probes)
                load_point = ({field: point_records[0].load_point.get(field) for field in (*_LOAD_POINT_FIELDS, "point_id")}
                              if check == "load" and point_records else None)
                if load_point and load_point["pattern"] == "interference":
                    load_point.update({field: point_records[0].load_point.get(field)
                                       for field in ("phase", "role", "interference_mode")})
                # Requested shape is checked too, rather than relying on configuration alone.
                def shapes(records: list[RequestRecord]) -> dict[tuple, Fraction]:
                    counts = Counter((r.fixture_id, r.input_chars, r.requested_max_tokens, r.stream)
                                     for r in records)
                    return {shape: Fraction(count, len(records)) for shape, count in counts.items()}
                work_reason, mix_changed = (_load_work_comparison(current_records, old_records, compare_stream_options=False)
                                            if check in {"load", "multi_user"} else (None, False))
                if check not in {"load", "multi_user"} and (not current_records or not old_records or shapes(current_records) != shapes(old_records)):
                    work_reason = "missing or different request shapes or proportions."
                if work_reason:
                    if check == "load":
                        load_exclusions.append({"scenario": scenario, "load_point": load_point, "reason": work_reason})
                    else:
                        rows.append({"check": check, "scenario": scenario, "metric": "request_shapes",
                                     "status": "inconclusive", "reason": "Missing or different request shapes or proportions.",
                                     "current_samples": len(current_records), "baseline_samples": len(old_records),
                                     "evidence_ids": [record.id for record in current_records]})
                    # Conversation timing can still match even when attempts differ.
                    if not conversation_user:
                        continue
                if load_point:
                    current_mix = current_shares.get(current_records[0].load_point.get("point_id"), {})
                    old_mix = old_shares.get(old_records[0].load_point.get("point_id"), {})
                    mix_changed |= any(abs(current_mix.get(shape, 0) - old_mix.get(shape, 0)) > Fraction(1, 10)
                                       for shape in current_mix.keys() | old_mix.keys())
                scheduled_user = check == "multi_user" and workload.get("scenario") in {"arrivals", "recovery"}
                track_timing = conversation_user or scheduled_user
                current_timing, old_timing = {}, {}
                current_split = _cache_split_cohort(current_records, check, current_ids)
                old_split = _cache_split_cohort(old_records, check, old_ids)
                current_metrics = _metric_values(current_records, check=check, timing_records=current_timing,
                                                 cache_cohort=current_split)
                old_metrics = _metric_values(old_records, check=check, timing_records=old_timing,
                                             cache_cohort=old_split)
                current_work, old_work = (_output_work(records, check=check) for records in record_cohorts)
                if not work_reason:
                    outputs = _output_observations(check, scenario, current_work, old_work)
                    if load_point:
                        for output in outputs:
                            output["load_point"] = load_point
                    observed_outputs.extend(outputs)
                different_work = _different_output_work(current_work, old_work, threshold)
                live_inputs_differ = live_output_differs = False
                if check == "multi_user" and not conversation_user:
                    completions = tuple([r for r in cohort if _valid_completion(r, check)]
                                        for cohort in record_cohorts)
                    live_inputs_differ = _live_input_work_changed(*completions, threshold)
                    live_output_differs = (not live_inputs_differ and _live_input_work_changed(
                        *completions, threshold, compare_output=True))
                elif check != "multi_user":
                    live_inputs_differ = (any(r.workload.get("mode") == "live" for r in current_records)
                                          and Counter(r.request_hash for r in current_records)
                                          != Counter(r.request_hash for r in old_records))
                input_work_changed = _input_work_changed(*record_cohorts, threshold)
                # Without requests outside the cached group, the cached row only repeats the pooled row.
                cache_split = any(cohort.reported[True] for cohort in (current_split, old_split)) and any(
                    cohort.completions > cohort.reported[True] or cohort.ambiguous_ids["first_output_uncached_ms"]
                    for cohort in (current_split, old_split))
                cache_share_warning = _cache_share_warning(current_split, old_split)
                for metric, values in current_metrics.items():
                    split = metric in _CACHE_SPLIT_METRICS
                    if split and not cache_split:
                        continue
                    if not split and not values and not old_metrics[metric]:
                        continue
                    timing_metric = _CACHE_SPLIT_METRICS.get(metric) or _TAIL_TIMING_METRICS.get(metric, metric)
                    cohort_metric = metric if split else timing_metric
                    is_tail = metric in _TAIL_TIMING_METRICS
                    measured_conversation = conversation_user and timing_metric in TIMING_METRICS
                    if work_reason and not measured_conversation:
                        continue
                    # A p95 needs enough samples; below the floor the median row already
                    # covers the metric, so omit tail rows rather than add "not comparable" noise.
                    if is_tail and min(len(values), len(old_metrics[metric])) < _P95_MINIMUM_SAMPLES:
                        continue
                    row = _compare_metric(metric, values, old_metrics[metric],
                                          1 if check == "access" and metric in {"valid_completion_rate", "error_rate"} else minimum,
                                          threshold, rate_threshold=rate_threshold)
                    current_samples, old_samples = record_cohorts
                    current_output, old_output = current_work, old_work
                    metric_work_reason, metric_mix_changed = None, mix_changed
                    metric_input_changed, metric_output_changed = input_work_changed, different_work
                    metric_live_inputs, metric_live_output = live_inputs_differ, live_output_differs
                    metric_fixed_output = False
                    generation_work_changed = visible_work_changed = recovery_work_changed = False
                    if (track_timing or is_tail or split) and timing_metric in TIMING_METRICS:
                        current_samples, old_samples = current_timing[cohort_metric], old_timing[cohort_metric]
                        if split and check not in {"load", "multi_user"}:
                            metric_work_reason, metric_mix_changed = (
                                "Missing or different request shapes or proportions."
                                if current_samples and old_samples and shapes(current_samples) != shapes(old_samples)
                                else None), False
                        else:
                            metric_work_reason, metric_mix_changed = (
                                _load_work_comparison(current_samples, old_samples, compare_stream_options=False)
                                if current_samples and old_samples else (None, False))
                        current_output = _output_work(current_samples, check=check)
                        old_output = _output_work(old_samples, check=check)
                        metric_output_changed = _different_output_work(
                            current_output, old_output, threshold) or (
                            is_tail and _output_tail_shifted(current_samples, old_samples, threshold, check=check))
                    empty_split = split and (not current_samples or not old_samples)
                    split_histories_unmatched = False
                    if split and check != "load":
                        split_histories_unmatched = not empty_split and _split_histories_unmatched(
                            current_samples, old_samples, check)
                        metric_live_inputs = split_histories_unmatched
                        metric_live_output = False
                    if not empty_split and (measured_conversation or (split and check == "multi_user")):
                        metric_live_inputs = metric_live_inputs or _live_input_work_changed(
                            current_samples, old_samples, threshold)
                        metric_live_output = (not metric_live_inputs and _live_input_work_changed(
                            current_samples, old_samples, threshold, compare_output=True))
                    if measured_conversation:
                        metric_fixed_output = _fixed_generation_work_changed(current_samples, old_samples, threshold)
                    if measured_conversation or split:
                        metric_input_changed = _input_work_changed(
                            current_samples, old_samples, threshold, compare_zero_baseline=split)
                    if split:
                        # The point-level shape mix still qualifies each cohort, as it does tail rows.
                        metric_mix_changed |= mix_changed
                        if not empty_split:  # Partial reuse leaves different prompt work in either group.
                            metric_input_changed |= bool(_uncached_input_work_changed(current_samples, old_samples, threshold))
                    if scheduled_user and timing_metric in TIMING_METRICS and not empty_split:
                        metric_input_changed = bool(
                            _measured_token_work_changed(current_samples, old_samples, threshold, lambda r: r.input_tokens)
                            or _uncached_input_work_changed(current_samples, old_samples, threshold))
                        generation_work_changed = _measured_token_work_changed(
                            current_samples, old_samples, threshold, _total_generated_tokens)
                        # Visible tokens after the first answer affect completion
                        # and streaming work without changing the first-answer boundary.
                        visible_work_changed = timing_metric != "first_output_ms" and _measured_token_work_changed(
                            current_samples, old_samples, threshold, lambda r: r.output_tokens)
                        if workload.get("scenario") == "recovery" and current_samples and old_samples:
                            recovery_work_changed = _matched_recovery_work_changed(
                                current_samples, old_samples, threshold, compare_visible=timing_metric != "first_output_ms")
                    if is_tail:
                        metric_mix_changed |= mix_changed
                        metric_input_changed |= _input_work_changed(
                            current_samples, old_samples, threshold, include_tail=True)
                    warnings = []
                    initial_uncertainty = row["reason"] if row["status"] == "inconclusive" else None
                    def warn(code, message, *, preserve_failure=False):
                        warnings.append({"code": code, "message": message})
                        if not preserve_failure or row["status"] != "fail":
                            row["status"] = "inconclusive"
                    if metric == "correctness_rate" and _grades_differ(changed_grading, current_records + old_records):
                        regraded_checks.add(check)
                        warn("grading_differs", _GRADING_DIFFERS)
                    if split_histories_unmatched:
                        warn("input_work_changed", "Request histories differ or are missing; timing requires matching histories.")
                    elif (metric_input_changed or metric_live_inputs) and timing_metric in TIMING_METRICS:
                        warn("input_work_changed", "Observed input work differs or lacks evidence; timing requires comparable input work."
                             if scheduled_user else "Observed input work or live generated histories differ; timing is not like-for-like.")
                    if generation_work_changed and timing_metric in TIMING_METRICS:
                        warn("output_work_changed", "Observed total generation differs or lacks evidence; timing requires comparable generated work.")
                    elif visible_work_changed:
                        warn("output_work_changed", "Observed visible output differs or lacks evidence; timing requires comparable generated work.")
                    elif metric_live_output and timing_metric in TIMING_METRICS:
                        warn("output_work_changed", "Observed generated work differs at matching live conversation turns; timing is not like-for-like.")
                    elif metric_fixed_output:
                        warn("output_work_changed", "Observed total generation differs at matching fixed conversation turns. Timing requires comparable generated work.")
                    elif metric_output_changed and timing_metric in {"latency_ms", "max_stream_gap_ms", "output_tokens_per_second", "generation_tokens_per_second"}:
                        warn("output_work_changed", "Actual generated output lengths differ materially: "
                             f"median {old_output['reported_output_tokens_p50']} → {current_output['reported_output_tokens_p50']} tokens "
                             f"and {old_output['output_chars_p50']} → {current_output['output_chars_p50']} characters. "
                             + (f"P95 {old_output['reported_output_tokens_p95']} → {current_output['reported_output_tokens_p95']} tokens "
                                f"and {old_output['output_chars_p95']} → {current_output['output_chars_p95']} characters. " if is_tail else "") +
                             "These timings include different amounts of generated work; this does not establish a speed improvement or regression.")
                    if metric_work_reason:
                        warn("requested_work_changed", metric_work_reason)
                    if recovery_work_changed:
                        warn("matched_recovery_work_changed", "Observed work differs or lacks evidence for matched recovery requests.")
                    if metric_mix_changed:
                        warn("request_mix_changed", "Request work identity shares differ by more than 10 percentage points; observed aggregate values reflect different request mixes.")
                    if timing_metric in TIMING_METRICS:
                        stream_reason = _stream_options_reason(current_timing[cohort_metric], old_timing[cohort_metric])
                        if stream_reason:
                            warn("stream_options_changed", stream_reason)
                        if unqualified_user_probe:
                            warn("unqualified_interference", "Noisy-neighbor probe timing requires comparable matched work and qualified heavy overlap in both runs.")
                        if load_point:
                            for label, records in (("Current", current_records), ("Baseline", old_records)):
                                point = load_points[label].get(records[0].load_point.get("point_id"), records[0].load_point)
                                if _load_not_delivered(point):
                                    if _server_limited_load(point):
                                        message = f"{label}: {_server_limited_text(point)}; requested load was not evidenced, so the timing populations differ."
                                    else:
                                        detail = point.get("concurrency_reason") or point.get("reason") or "Client occupancy or stream concurrency evidence is insufficient."
                                        message = f"{label} requested concurrency was not delivered or evidenced; {detail} Server queueing is not established."
                                    warn("load_not_delivered", message, preserve_failure=label == "Current")
                        quality = {label: _timing_quality(run, name, samples, (timing_metric,))
                                   for label, run, samples in (("Current", report, current_samples),
                                                               ("Baseline", baseline, old_samples))
                                   if not split or samples}
                        delayed_runs = [label for label, item in quality.items() if item["status"] == "client_delayed"]
                        row["timing_quality"] = quality
                        if delayed_runs:
                            for label in delayed_runs:
                                q = quality[label]
                                if q["scope"] == "legacy_run_maximum":
                                    delay = (f"{label} recorded a run-wide maximum client scheduling delay of "
                                             f"{q['max_overlapping_lag_ms']:.0f} ms "
                                             f"(threshold {q['threshold_ms']:.0f} ms). "
                                             "Request-level overlap was not recorded; the legacy fallback "
                                             "conservatively qualifies all samples.")
                                else:
                                    delay = (f"{label} client scheduling delay overlaps "
                                             f"{q['affected_requests']}/{q['total_requests']} requests for this metric "
                                             f"(maximum overlapping delay {q['max_overlapping_lag_ms']:.0f} ms; "
                                             f"threshold {q['threshold_ms']:.0f} ms).")
                                warn("client_delayed", delay + " Some waiting time may come from Giraffe, "
                                     "so endpoint timing attribution is uncertain.")
                        if check == "load" and timing_metric in {"latency_ms", "first_output_ms"}:
                            missing_timing = (current_split.measured < current_split.completions
                                              or old_split.measured < old_split.completions) if split else any(
                                len(metrics[timing_metric]) < sum(request_outcome(r) == "ok" for r in cohort)
                                for metrics, cohort in ((current_metrics, current_records), (old_metrics, old_records)))
                            if missing_timing:
                                warn("missing_timing", "Per-response timing evidence is incomplete; missing clocks remain unknown.")
                        if report.manifest.get("timing_measurement_version", 1) != baseline.manifest.get("timing_measurement_version", 1):
                            warn("timing_version", "Client timing measurement boundaries differ; rerun the baseline.")
                    if metric == "correctness_rate" and check in older_scoring_sides and any(
                            record.id in older_unscored[side]
                            for side, cohort in (("current", current_records), ("baseline", old_records))
                            for record in cohort):
                        warn("answer_scoring_version",
                             f"Answer scoring rules differ; rerun the {older_scoring_sides[check]} run.")
                    if split:
                        row["cache_unknown_samples"] = {"current": current_split.unknown, "baseline": old_split.unknown}
                        current_ambiguous, old_ambiguous = (cohort.ambiguous_ids[metric]
                                                            for cohort in (current_split, old_split))
                        if current_ambiguous or old_ambiguous:
                            warn("cache_request_ids_ambiguous",
                                 f"{current_ambiguous} current and {old_ambiguous} baseline "
                                 "first-answer samples in this cache group had blank or duplicate request IDs and were excluded.")
                        if any(Fraction(cohort.unknown, cohort.measured) > Fraction(1, 10)
                               for cohort in (current_split, old_split) if cohort.measured):
                            warn("cache_evidence_missing",
                                 f"{current_split.unknown} current and {old_split.unknown} baseline first-answer "
                                 "samples lacked usable prompt-cache evidence and are excluded from cached and uncached rows.",
                                 preserve_failure=True)
                        if cache_share_warning:
                            warn("cache_share_changed", cache_share_warning)
                    if warnings:
                        if initial_uncertainty:
                            warnings.insert(0, {"code": "sample_uncertainty", "message": initial_uncertainty})
                        row["reason"] = " ".join(warning["message"] for warning in warnings)
                    # Each run chooses its own cached requests, so a faster cache group may only hold other requests.
                    elif row["status"] == "pass" and not split and _better_beyond_threshold(row):
                        current_side, old_side = (
                            _measured_for(metric, work, metrics[metric], timed, check=check)
                            for work, metrics, timed in zip(
                                _shared_work((report, baseline), name, check, record_cohorts),
                                (current_metrics, old_metrics), (current_timing, old_timing)))
                        if _gain_established(metric, current_side, old_side, minimum, threshold, rate_threshold):
                            row["improved"] = True
                        else:
                            row["reason"] += _GAIN_NOT_ESTABLISHED
                    # Comparable but variable samples retain their computed interval.
                    if split and row["status"] == "inconclusive" and (warnings or "worsening_interval_95" not in row):
                        row["change_withheld"] = True
                        for field in ("observed_delta", "observed_change", "worsening", "worsening_interval_95"):
                            row.pop(field, None)
                    row["warnings"] = warnings
                    row.update(check=check, scenario=scenario,
                               output_work={"current": current_output, "baseline": old_output},
                               evidence_ids=[record.id for record in current_samples])
                    if load_point:
                        row["load_point"] = load_point
                    if check == "multi_user":
                        row.update({key: point_records[0].workload.get(key)
                                    for key in ("user_id", "population", "profile", "window_id", "role", "trigger", "heavy_profile", "cohort")})
                        row["timing_origin"] = "user_ready"
                    rows.append(row)
        if cancellation_reason:
            _comparison_reason(target_reasons, target_details, cancellation_reason,
                               "cancellation_grading_differs", side=cancellation_side)
        if regraded_checks:
            _comparison_reason(target_reasons, target_details,
                               f"{_GRADING_DIFFERS} Rerun the {older_grading} run to compare graded results.",
                               "grading_differs", side=older_grading)
        target_reasons.extend(user_reasons)
        for text in dict.fromkeys(slot_changes.values()):
            _comparison_reason(target_reasons, target_details, text, "user_slots_differs")
        covered_load_points = {point["id"] for row in (load_tests or {}).get("points", [])
                               for side in ("current", "baseline") if (point := row.get(side))
                               and point.get("id") and point.get("pattern") != "interference"}
        for exclusion in load_exclusions:
            point = exclusion.get("load_point") or {}
            if point.get("pattern") == "interference" or point.get("point_id") not in covered_load_points:
                _comparison_reason(target_reasons, target_details,
                                   f"load/{exclusion['scenario']}: {exclusion['reason']}",
                                   "load_samples_missing" if not current_groups.get(("load", exclusion["scenario"]))
                                   or not old_groups.get(("load", exclusion["scenario"])) else "load_work_excluded",
                                   side=_missing_side(bool(current_groups.get(("load", exclusion["scenario"]))),
                                                      bool(old_groups.get(("load", exclusion["scenario"])))))
        assessed = [row for row in rows if "worsening" in row and row["status"] in {"pass", "fail"}]
        failures = [row for row in assessed if row["status"] == "fail"]
        # A split row breaks down its pooled median, so a slowdown both report counts once.
        pooled_failures = {(row["check"], row["scenario"]) for row in failures if row["metric"] == "first_output_ms"}
        failures = [row for row in failures if row["metric"] not in _CACHE_SPLIT_METRICS
                    or (row["check"], row["scenario"]) not in pooled_failures]
        # A sparse secondary metric cannot invalidate an otherwise measured check.
        # Coverage must nevertheless concern that check's actual verdict evidence.
        verdict_metrics = {
            "access": {"valid_completion_rate", "error_rate"},
            "serving": {"valid_completion_rate", "error_rate"},
            "first_output": {"first_output_ms"},
            "generation": {"generation_tokens_per_second", "max_stream_gap_ms", "output_tokens_per_second"},
            **{check: {"correctness_rate"} for check in
               ("correctness", "json", "context", "tools", "consistency")},
        }
        # Load is judged by its acceptance points, not by its correctness row.
        scoring_checks = sorted(check for check in older_scoring_sides
                                if check != "load" and check not in non_verdict_checks
                                and "correctness_rate" in verdict_metrics.get(check, {"correctness_rate"}))
        if scoring_checks:
            side = older_scoring_sides[scoring_checks[0]]
            _comparison_reason(target_reasons, target_details,
                               f"Answer scoring rules differ for {', '.join(scoring_checks)}; rerun the {side} run.",
                               "answer_scoring_differs", side=side)
        request_paths = ((set(CHECK_NAMES) - non_request_checks)
                         | {check for check, _ in group_keys})
        selected_checks = {check.id for check in report.checks
                           if check.target == name and check.id != "baseline" and check.required
                           and check.status != "skipped"
                           and (check.id not in non_verdict_checks or check.id in SHARED_BASELINE_EXCLUDED_WORKLOADS)
                           and check.id in config.get("checks", []) and check.id in request_paths}
        # Cached/uncached rows break down an already counted metric: they can fail the
        # target but never add coverage or change the comparable / not-comparable counts.
        primary = [row for row in assessed if row["metric"] not in _CACHE_SPLIT_METRICS]
        # Label a level from the rows the verdict uses: primary rows cover it, and any failure can decide it.
        compared_points = {row["load_point"]["point_id"] for row in (*primary, *failures) if row.get("load_point")}
        for row in (load_tests or {}).get("points", []):
            measured = any(point["id"] in compared_points for side in ("current", "baseline") if (point := row[side]))
            decided = row["status"] in {"pass", "fail"}
            if row.get("unmatched"):
                row["comparison"] = (states.LOAD_LEVEL_PARTIAL if measured
                                     else states.LOAD_LEVEL_ACCEPTANCE_ONLY if decided else states.LOAD_LEVEL_EXCLUDED)
            else:
                row["comparison"] = states.LOAD_LEVEL_COMPARED if measured or decided else states.LOAD_LEVEL_INSUFFICIENT
        covered = {row["check"] for row in primary
                   if row["metric"] in verdict_metrics.get(row["check"], {row["metric"]})}
        if current_access and (current_access.status != "pass"
                               or current_access.metrics.get("gateway_access", {}).get("coverage_complete") is not True):
            covered.discard("gateway_access")
        if any(row["status"] in {"pass", "fail"} for row in (load_tests or {}).get("points", [])):
            covered.add("load")
        covered.difference_update(row["check"] for row in rows
                                  if row["check"] in SHARED_BASELINE_EXCLUDED_WORKLOADS
                                  and row["status"] == "inconclusive")
        if "knee" in selected_checks:
            selected_checks.remove("knee")
            _comparison_reason(target_reasons, target_details,
                               "Knee discovery is excluded from baseline comparisons because "
                               "adaptive runs can measure different concurrency levels.",
                               "knee_unsupported")
        missing_checks = sorted(selected_checks - covered)
        load_failures = [row for row in (load_tests or {}).get("points", []) if row["status"] == "fail"]
        point_count = sum(row["status"] in {"pass", "fail"}
                          for row in (load_tests or {}).get("points", []))
        if any(check.id == "scale_down" and check.target == name and check.status != "skipped"
               for run in (report, baseline) for check in run.checks):
            _comparison_reason(target_reasons, target_details, "Automatic scale-down comparison is unsupported: separate external removals are not interchangeable traffic measurements.",
                               "scale_down_unsupported")
        verdict_reasons = access_reasons if access_only and current_access else target_reasons
        verdict_details = _comparison_reason_details(verdict_reasons, target_details, user_details)
        reason_codes = list(dict.fromkeys(detail["code"] for detail in verdict_details))
        # The three "Nothing comparable" branches below; the lists are empty where their sentence names none.
        nothing_comparable = (rc.reason("baseline_nothing_comparable", reason_codes=reason_codes,
                                        missing_checks=missing_checks, load_reason_code="no_accepted_baseline")
                              if (load_tests or {}).get("reason_code") == "no_accepted_baseline" else
                              rc.reason("baseline_nothing_comparable", reason_codes=reason_codes,
                                        missing_checks=missing_checks))
        show_no_verdict_metrics = False
        if failures or load_failures:
            status = "fail"
            summary = f"{len(failures)} material metric regression(s) against {baseline.run_id}."
            baseline_reasons = [
                rc.reason("baseline_regression", metric_regressions=len(failures), load_regressions=len(load_failures),
                          uncompared_reason_codes=reason_codes, baseline_run_id=baseline.run_id)
                if len(baseline.run_id) <= rc.MAX_REASON_STR_CHARS else
                rc.reason("baseline_regression", metric_regressions=len(failures), load_regressions=len(load_failures),
                          uncompared_reason_codes=reason_codes)]
            if load_failures:
                summary += f" {len(load_failures)} previously acceptable tested load(s) now fail."
            if verdict_reasons:
                summary += " Other scenarios could not be compared: " + " ".join(verdict_reasons)
        elif verdict_reasons:
            status = "inconclusive"
            show_no_verdict_metrics = not primary and not point_count
            prefix = "" if show_no_verdict_metrics else "Baseline comparison is inconclusive: "
            baseline_reasons = ([nothing_comparable]
                       if show_no_verdict_metrics else
                       [rc.reason("baseline_partially_comparable", reason_codes=reason_codes,
                                  missing_checks=missing_checks)])
            summary = prefix + " ".join(verdict_reasons)
            if missing_checks:
                summary += " No comparable verdict metric for selected check(s): " + ", ".join(missing_checks) + "."
        elif missing_checks:
            status = "inconclusive"
            show_no_verdict_metrics = not primary and not point_count
            baseline_reasons = ([nothing_comparable]
                       if show_no_verdict_metrics else
                       [rc.reason("baseline_check_not_covered", missing_checks=missing_checks)])
            summary = "No comparable verdict metric for selected check(s): " + ", ".join(missing_checks) + "."
        elif (load_tests is not None and load_tests["status"] == "inconclusive"
              and load_tests.get("reason_code") != "no_accepted_baseline"):
            # A comparable point covers the selected check, but cannot establish
            # preservation of a different, previously accepted load level.
            status = "inconclusive"
            summary = load_tests["reason"]
            acceptance_counts = load_tests.get("summary_counts", {})
            baseline_reasons = [rc.reason("baseline_load_acceptance_unverified",
                                 not_established_in_current=acceptance_counts.get(states.LOAD_ACCEPTANCE_NOT_ESTABLISHED_IN_CURRENT, 0),
                                 not_tested_in_current=acceptance_counts.get(states.LOAD_ACCEPTANCE_NOT_TESTED_IN_CURRENT, 0),
                                 work_changed=acceptance_counts.get(states.LOAD_ACCEPTANCE_WORK_CHANGED, 0),
                                 unmatched_levels=load_tests["unmatched_levels"])]
        elif not primary and not point_count:
            status = "inconclusive"
            show_no_verdict_metrics = True
            summary = ""
            baseline_reasons = [nothing_comparable]
        else:
            status = "pass"
            baseline_reasons = []
            measurements = ([f"{len(primary)} comparable metric(s)"] if primary else [])
            if point_count:
                measurements.append(f"{point_count} comparable acceptance point(s)")
            summary = "No material regression detected in " + " and ".join(measurements) + "."
        excluded = sum(row.get("metric") not in _CACHE_SPLIT_METRICS for row in rows) - len(primary)
        if (load_tests and load_tests["reason"] not in summary
                and (load_tests["status"] == "inconclusive"
                     or any(load_tests.get("summary_counts", {}).get(change) for change in (states.LOAD_ACCEPTANCE_GAINED, states.LOAD_ACCEPTANCE_LOST)))):
            summary += " " + load_tests["reason"]
        if excluded:
            causes = "low samples, undefined values" + (", different grading rules" if regraded_checks else "") + " or uncertain attribution"
            summary += f" {excluded} metric(s) not comparable ({causes}); see comparison details."
        if (status == "inconclusive" and not identity_reasons
                and set(missing_checks) - {"gateway_access", "gateway_attribution"} - regraded_checks):
            summary += (f" To conclude, collect at least {minimum} measured samples per metric in both the current and baseline runs,"
                        " using the same workload and settings; rerun longer if variation remains uncertain.")
        entry = {"target": name, "status": status, "summary": summary, "reasons": verdict_reasons,
                 "load_exclusions": load_exclusions,
                 "observed_outputs": observed_outputs,
                 "reason_details": verdict_details,
                 "client_delayed_runs": saturated_runs,
                 "generator_saturated_runs": saturated_runs,
                 "identity_changes": identity_changes, "configuration_diff": configuration_diff,
                 "placement": placement, "host_memory": host_memory,
                 "consistency_changes": consistency_changes,
                 "telemetry": {"current": report.observations.get("targets", {}).get(name, {}).get("serving_telemetry"),
                               "baseline": baseline.observations.get("targets", {}).get(name, {}).get("serving_telemetry")},
                 "comparisons": rows}

        @cache
        def traffic():
            try:
                reason = _request_traffic_comparison(report, baseline, config, old_config, name)
            except (KeyError, TypeError, ValueError, OverflowError):
                return None, "endpoint_traffic_unavailable"
            return reason, "endpoint_traffic_differs" if reason is None else None

        request_timings, timing_exclusions = _request_timings(
            current_by_target[name], baseline_by_target[name], traffic,
            settings_differ=bool(identity_reasons) or any(
                detail["code"] not in {"evaluation_failed", "judge_incomplete"}
                for detail in reason_details.values()
            ),
        )
        if request_timings:
            entry["request_timings"] = request_timings
        if timing_exclusions:
            entry["request_timing_exclusions"] = timing_exclusions
        prefill_rates = _compare_prefill_rates(
            report, baseline, name, config, old_config, traffic,
            settings_differ=bool(identity_reasons) or any(
                detail["code"] in {"config_invalid", "config_unsupported"} for detail in reason_details.values()
            ),
        )
        if prefill_rates:
            entry["prefill_rates"] = prefill_rates
        token_comparison = compare_tokens([record for record in report.requests if record.target == name],
                                          [record for record in baseline.requests if record.target == name])
        if token_comparison:
            entry["token_comparison"] = describe_token_comparison(token_comparison)
        if show_no_verdict_metrics:
            separate = [label for label, compared in (
                ("Prompt processing rates", any(row["tokens_per_second"] is not None for row in prefill_rates)),
                ("Token comparisons", token_comparison and any(row["status"] != TOKENS_UNKNOWN
                                                               for row in token_comparison["rows"])),
            ) if compared]
            headline = (f"No pass/fail metrics were comparable. {' and '.join(separate).capitalize()} are reported separately."
                        if separate else "Nothing comparable between the runs.")
            summary = f"{headline} {summary.lstrip()}" if summary else headline
            entry["summary"] = summary
        entry["comparability"] = states.worst_baseline_comparability([
            states.baseline_comparability([detail["code"] for detail in entry["reason_details"]]),
            _load_point_comparability(load_tests)])
        if load_tests is not None:
            entry["load_test"] = load_tests
        if changes := answer_changes(current_by_target[name], baseline_by_target[name], **answer_runs):
            entry["answer_changes"] = changes
        comparison["targets"].append(entry)
        result.checks.append(CheckResult(
            id="baseline", target=name, title="Baseline comparison", required=True,
            status=status, summary=summary,
            metrics={"compared_metrics": len(primary), "excluded_metrics": excluded,
                     "regressions": len(failures) + len(load_failures),
                     "baseline_run_id": baseline.run_id},
            evidence_ids=list(dict.fromkeys(rid for row in failures + load_failures
                                            for rid in row["evidence_ids"])),
            reasons=baseline_reasons,
        ))
        rc.check_reasons(result.checks[-1])
    current_names = {entry["target"] for entry in comparison["targets"]}
    removed = [{"target": name, "answer_changes": changes} for name in old_targets if name not in current_names
               and (changes := answer_changes([], baseline_by_target[name], **answer_runs))]
    if removed:
        comparison["baseline_only_answer_changes"] = removed
    baseline_checks = [check for check in result.checks if check.id == "baseline"]
    comparison["status"] = overall_status(baseline_checks)
    comparison["comparability"] = states.worst_baseline_comparability([
        entry["comparability"] for entry in comparison["targets"]])
    if any(row["metric"] in _CACHE_SPLIT_METRICS for entry in comparison["targets"] for row in entry["comparisons"]):
        comparison["method"] += (" First-answer time is also compared separately for requests that reused at least half of their prompt "
                                 "tokens from cache and requests that reused less; requests without usable cache evidence are counted as unknown.")
    result.baseline = comparison
    interrupted = {(item["target"], item["id"]) for item in
                   result.observations.get("resources", {}).get("memory_interrupted_checks", [])}
    result.overall = overall_status(result.checks, result.abort_reason,
        memory_limit_interrupted=any(check.required and (check.target, check.id) in interrupted
                                     for check in result.checks))
    from .performance import refresh_performance
    return refresh_performance(result, force=True)


def retained_check(check: CheckResult, policy: str) -> CheckResult:
    """Apply response retention before publishing a live or saved check."""
    from .answer_evaluation import CORRECTNESS_REASSESSMENT_KEY, correctness_reason_text

    if policy != "none":
        return check
    summary = _without_answer_excerpts(check.summary)
    detail = _without_answer_excerpts(check.detail) if check.detail else check.detail
    scenarios = check.metrics.get("scenarios", {})
    changed = {}
    for name, scenario in scenarios.items():
        cleaned = _without_answer_excerpts(scenario["summary"])
        if cleaned != scenario["summary"]:
            changed[name] = {**scenario, "summary": cleaned}
    finding = check.finding_summary
    if finding and CORRECTNESS_REASSESSMENT_KEY in check.metrics:
        finding = correctness_reason_text(finding, policy)
    if summary == check.summary and detail == check.detail and not changed and finding == check.finding_summary:
        return check
    metrics = {**check.metrics, "scenarios": {**scenarios, **changed}} if changed else check.metrics
    return check.model_copy(update={
        "summary": summary, "detail": detail, "finding_summary": finding, "metrics": metrics,
    })


def _retained(report: RunReport) -> RunReport:
    from .invocation import safe_invocation
    from copy import deepcopy

    result = report.model_copy(update={"observations": {**report.observations,
        **({"request_counts": deepcopy(report.observations["request_counts"])}
           if "request_counts" in report.observations else {})}, "manifest": {**report.manifest,
        **({"invocation": safe_invocation(report.manifest["invocation"])}
           if "invocation" in report.manifest else {}),
        "config": safe_config(report.manifest.get("config", {}))}})
    if result.baseline:
        result.baseline = sanitize(result.baseline, bounded=False)
    policy = result.manifest.get("config", {}).get("retention", "failures")
    if policy == "none":
        result.checks = [retained_check(check, policy) for check in report.checks]
    failed_evidence = {rid for check in result.checks if check.status in {"fail", "blocked", "inconclusive"}
                       for rid in check.evidence_ids}
    result.requests = []
    for record in report.requests:
        # Retention preserves diagnostic bodies by transport state, independently of outcome counting.
        keep = policy == "all" or (policy == "failures" and (
            (record.status in {"failed", "timeout"} and record.scenario not in {"client_cancel", "client_deadline"})
            or (record.status == "completed" and not record.valid) or record.score is False
            or ("multi_user" in record.check_ids and truncated_conversation_turn(record))
            or record.evaluation_error is not None or record.id in failed_evidence
        ))
        if (policy != "all" and "multi_user" in record.check_ids
                and record.workload.get("session_id") and record.workload.get("mode") == "live"
                and record.evaluation and any(message.get("role") == "assistant"
                    for message in record.evaluation.messages)):
            # Prior replies are response bodies even when copied into later inputs.
            record = record.model_copy(update={"evaluation": record.evaluation.model_copy(update={
                "messages": [{**message, "content": ""} if message.get("role") == "assistant" else message
                             for message in record.evaluation.messages]})})
        result.requests.append(record if keep else _without_response(record))
    from .performance import refresh_performance
    return refresh_performance(result)


def _without_response(record: RequestRecord) -> RequestRecord:
    updates: dict[str, Any] = {"output": "", "reasoning": "", "tool_calls": [], "assistant_message": None,
                               "server_message": None}
    if request_outcome(record) == "budget_exhausted":
        # Retain the existence of reasoning after removing its response body.
        updates["reasoning_stripped"] = True
    if record.tool_calls:
        updates["tool_calls_stripped"] = True
    if record.score_message:
        updates["score_message"] = _without_answer_excerpts(record.score_message)
    if record.logprob_evidence and record.logprob_evidence.tokens:
        updates["logprob_evidence"] = record.logprob_evidence.model_copy(update={"tokens": []})
    if record.answer_tokens and record.answer_tokens.sequence is not None:
        updates["answer_tokens"] = record.answer_tokens.model_copy(update={"sequence": None})
    if record.tool_conversation:
        updates["tool_conversation"] = {**record.tool_conversation, "final_content": None,
            "calls": [{**call, "result": None} for call in record.tool_conversation["calls"]]}
        if record.evaluation and record.evaluation.messages:
            updates["evaluation"] = record.evaluation.model_copy(update={"messages": []})
    if record.judgement and any(vote.reason is not None for vote in record.judgement.votes):
        updates["judgement"] = record.judgement.model_copy(update={"votes": [
            vote.model_copy(update={"reason": None}) if vote.reason is not None else vote
            for vote in record.judgement.votes]})
    updates = {name: value for name, value in updates.items() if value != getattr(record, name)}
    return record.model_copy(update=updates) if updates else record


def _has_response(record: RequestRecord) -> bool:
    return bool(record.output or record.reasoning or record.tool_calls or record.assistant_message
                or record.server_message
                or (record.logprob_evidence and record.logprob_evidence.tokens)
                or (record.answer_tokens and record.answer_tokens.sequence)
                or (record.judgement and any(v.reason for v in record.judgement.votes))
                or (record.tool_conversation and (record.tool_conversation.get("final_content")
                    or any(call.get("result") is not None
                           for call in record.tool_conversation.get("calls", [])))))


def _request_json(record: RequestRecord) -> str:
    value = record.model_dump(mode="json")
    if record.evaluation and record.evaluation.messages:
        value["input_ref"] = _input_ref(record.evaluation.messages)
        del value["evaluation"]["messages"]
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _report_json_chunks(report: RunReport):
    # Keep defaults for raw consumers. Only exact input messages move to the table.
    metadata = report.model_copy(update={"schema_version": CURRENT_SCHEMA, "performance": {
        **report.performance, "targets": [{key: value for key, value in target.items() if key != "request_series"}
                                         for target in report.performance.get("targets", [])]
    }}).model_dump_json(exclude={"requests"})
    yield metadata[:-1] + ',"report_format":2,"inputs":{'
    seen = set()
    for record in report.requests:
        if not record.evaluation or not record.evaluation.messages:
            continue
        messages = record.evaluation.messages
        reference = _input_ref(messages)
        if reference in seen:
            continue
        yield "," if seen else ""
        seen.add(reference)
        yield json.dumps(reference) + ":"
        yield from json.JSONEncoder(ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")).iterencode(messages)
    yield '},"requests":['
    for index, record in enumerate(report.requests):
        yield "," if index else ""
        yield _request_json(record)
    yield "]}"


def _portable_json_chunks(report: RunReport):
    metadata = report.model_copy(update={"schema_version": CURRENT_SCHEMA, "performance": {
        **report.performance, "targets": [{key: value for key, value in target.items() if key != "request_series"}
                                         for target in report.performance.get("targets", [])]
    }}).model_dump_json(exclude={"requests"})
    yield metadata[:-1] + ',"requests":['
    for index, record in enumerate(report.requests):
        yield "," if index else ""
        yield record.model_dump_json()
    yield "]}"


def save_baseline_report(source: Path, destination: Path, *, replace: bool = False,
                         report: RunReport | None = None, portable: bool = False) -> None:
    """Publish a private snapshot; portable CLI exports remain mode 0644."""
    source, destination = Path(source), Path(destination)
    if report is None:
        with os.fdopen(open_run_file(source, follow_symlinks=True), encoding="utf-8") as stream:
            report = RunReport.model_validate_json(stream.read())
    retained = _retained(report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                       dir=destination.parent)
    temporary = Path(name)
    try:
        os.close(descriptor)
        temporary.unlink()
        if portable:
            _atomic_write_chunks(temporary, _portable_json_chunks(retained))
            os.chmod(temporary, 0o644)
        elif (source.name == "report.json" and not is_link(source) and retained == report
              and report._source_schema == CURRENT_SCHEMA):
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as outgoing, os.fdopen(open_run_file(source), "rb") as incoming:
                shutil.copyfileobj(incoming, outgoing, length=65536)
                outgoing.flush()
                os.fsync(outgoing.fileno())
        else:
            # Never chmod an inode shared with the source report. Managed
            # baselines are independent mode-0600 snapshots.
            _atomic_write_chunks(temporary, _report_json_chunks(retained))
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        if os.name == "nt":
            from ._windows_files import move_file

            move_file(temporary, destination, replace=replace)
        elif replace:
            temporary.replace(destination)
        else:
            # Exclusive publication keeps the CLI's no-overwrite contract.
            try:
                os.link(temporary, destination)
            except FileExistsError:
                raise
            except OSError:
                with destination.open("xb"):
                    pass
                try:
                    temporary.replace(destination)
                except OSError:
                    destination.unlink(missing_ok=True)
                    raise
        fsync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _json_size(report: RunReport) -> int:
    return sum(len(chunk.encode("utf-8")) for chunk in _report_json_chunks(report))


def _storage_limited(report: RunReport, limit: int) -> None:
    storage = {"limit_bytes": limit, "response_bodies_omitted": 0,
               "reason": "Per-run JSON storage limit on disk.", "limit_exceeded": False}
    report.manifest["storage"] = storage
    if not limit:
        return
    size = _json_size(report)
    if size <= limit:
        return
    evidence = {rid for check in report.checks if check.status in {"fail", "blocked", "inconclusive"}
                for rid in check.evidence_ids}
    # Body eviction priority follows diagnostic transport evidence, independently of error counting.
    ordered = sorted((i for i, r in enumerate(report.requests) if _has_response(r)), key=lambda i: bool(
        report.requests[i].id in evidence or report.requests[i].score is False
        or report.requests[i].evaluation_error
        or (report.requests[i].status in {"failed", "timeout"}
            and report.requests[i].scenario not in {"client_cancel", "client_deadline"})
        or (report.requests[i].status == "completed" and not report.requests[i].valid)))
    previous_reason = storage["reason"]
    storage["reason"] = "Response bodies omitted to fit the per-run JSON limit on disk."
    size += len(storage["reason"]) - len(previous_reason)
    for index in ordered:
        original = report.requests[index]
        before = len(_request_json(original).encode("utf-8"))
        record = report.requests[index] = _without_response(original)
        size -= before - len(_request_json(record).encode("utf-8"))
        previous_count = storage["response_bodies_omitted"]
        storage["response_bodies_omitted"] += 1
        size += len(str(storage["response_bodies_omitted"])) - len(str(previous_count))
        if original.evaluation and record.evaluation and original.evaluation.messages != record.evaluation.messages:
            # Tool-conversation retention can also remove an input-table entry.
            size = _json_size(report)
        if size <= limit:
            return
    storage["limit_exceeded"] = True
    storage["reason"] = ("Request metadata exceeds the per-run JSON limit on disk; "
                         "all request metadata was preserved.")


def _without_answer_excerpts(text: str) -> str:
    from .fixtures import without_answer_excerpts
    return without_answer_excerpts(text)


def connection_summary(records: list[RequestRecord], url: str) -> str | None:
    # Connectivity diagnosis uses observed transport failures, not the server-error denominator.
    attempted = [r for r in records if r.status != "cancelled"]
    classes = rc.CONNECTION_ERROR_CLASSES
    errors = []
    for record in attempted:
        error = next((name for name in classes if name in (record.exception_class or "")), None)
        if record.http_status is not None or record.status != "failed" or error is None:
            return None
        errors.append(error)
    if not errors:
        return None
    return f"Could not connect to {url} ({', '.join(dict.fromkeys(errors))}); no checks could run"


def connection_error_classes(records: list[RequestRecord]) -> list[str]:
    """The transport classes a ``connection_summary`` sentence names, in its order."""
    return list(dict.fromkeys(name for record in records if record.status != "cancelled"
                              for name in [next((name for name in rc.CONNECTION_ERROR_CLASSES
                                                 if name in (record.exception_class or "")), None)]
                              if name is not None))


def _multi_user_scenario_export(window: dict[str, Any]) -> dict[str, Any]:
    result = {}
    if evidence := window.get("recovery"):
        result["recovery"] = {key: evidence[key] for key in
            ("status", "qualified", "control_window_id", "sustained_window_id", "reasons") if key in evidence}
        result["recovery"]["users"] = [{key: user[key] for key in
            ("user_id", "profile", "status", "qualified", "slowdown", "matched_samples", "reasons", "phases",
             "control_request_ids", "lighter_request_ids", "sustained_request_ids") if key in user}
            for user in evidence.get("users", [])]
    if evidence := window.get("interference"):
        fields = ("status", "qualified", "control_window_id", "trigger", "heavy_profile", "heavy_user_ids", "reasons")
        user_fields = ("user_id", "status", "qualified", "reasons", "matched_samples", "control_request_ids",
            "probe_request_ids", "heavy_request_ids", "probe_heavy_request_ids", "slowdown",
            "first_answer_change_ms", "completion_change_ms",
            "stream_gap_change_ms", "output_tokens_change", "control_input_median_tokens", "probe_input_median_tokens",
            "control_output_median_tokens", "probe_output_median_tokens",
            "heavy_input_median_tokens", "heavy_output_median_tokens")
        result["interference"] = {key: evidence[key] for key in fields if key in evidence}
        result["interference"]["users"] = [{key: user[key] for key in user_fields if key in user}
                                             for user in evidence.get("users", [])]
    if evidence := window.get("cancellation"):
        result["cancellation"] = {key: evidence[key] for key in ("status", "selected_user_id", "backend_release") if key in evidence}
        for name in ("cancellation", "peer_continuation", "followup"):
            item = evidence.get(name, {})
            result["cancellation"][name] = {key: item[key] for key in ("status", "request_ids", "reasons") if key in item}
    return result


def _multi_user_export(data: dict[str, Any]) -> dict[str, Any]:
    """Export user plans and compact outcomes, never prompts or response bodies."""
    user_fields = ("user_id", "profile", "status", "reasons", "activated_ms", "ready_count",
        "dispatched_count", "request_ids", "outcomes", "known_output_tokens", "missing_usage_count",
        "output_tokens_per_second", "late_output_tokens", "late_missing_usage_count", "late_completed",
        "partial_output_tokens", "partial_missing_usage_count", "cancelled_output_tokens",
        "cancelled_missing_usage_count", "latency", "lengths", "finish_reasons", "pending_wait",
        "coverage", "criteria", "timing_quality", "stop_reason", "conversations", "think_time_plan",
        "cohort", "activation_seconds", "scheduled_activation_ms", "active_duration_seconds", "offer_accounting")
    window_fields = ("id", "scenario", "population", "phase", "start_ms", "end_ms", "planned_end_ms",
        "duration_seconds", "planned_duration_seconds", "drain_seconds", "cut_short", "reason", "drain_reason", "status", "fairness",
        "role", "trigger", "heavy_profile", "heavy_user_ids", "control_window_id", "selected_user_id",
        "sustained_window_id", "requests_per_second", "planned_requests_per_second", "dispatched_requests_per_second",
        "offer_accounting", "burst_offer_accounting", "peak_in_flight", "scheduler_stalls",
        "max_in_flight", "slot_limit_reached")
    value = {key: data.get(key) for key in ("version", "window_policy", "settings", "population",
                                          "status", "worst_user", "interpretation")}
    value["windows"] = [{**{key: window.get(key) for key in window_fields}, **_multi_user_scenario_export(window),
                         **({"offers": [{key: offer[key] for key in ("index", "user_id", "profile", "cohort", "origin",
                             "offset_seconds", "scheduled_ms", "scheduler_lag_ms", "request_sequence", "work_sequence",
                             "matched_work_sequence", "outcome", "offered", "dispatched", "request_id", "burst_index") if key in offer}
                             for offer in window["offers"]]} if "offers" in window else {}),
                         "users": [{key: user[key] for key in user_fields if key in user}
                                   for user in window.get("users", [])]}
                        for window in data.get("windows", [])]
    return sanitize(value, bounded=False)


def _comparison_load_label(point, values=None):
    """Name a load level; ``values`` replaces its level or rate to name several that share the rest."""
    from .load_test import LOAD_TITLES, workload_title

    shape, pattern = point.get("shape") or point.get("workload"), point.get("pattern")
    mode = point.get("interference_mode")
    short_during_long = mode == "short_during_long"
    kind = point.get("type")
    if short_during_long:
        label = workload_title("interference", mode)
    elif shape in SHAPES:
        label = load_shape_label(shape)
    else:
        label = workload_title(kind) if kind in LOAD_TITLES else str(shape)
    traffic = {"constant": "constant arrivals", "poisson": "Poisson arrivals", "bursts": "bursts",
               "interference": "short-answer comparison"}.get(pattern, str(pattern))
    if pattern == "concurrent":
        traffic = "maintained concurrency" + (f" {values or point['level']}" if point.get("level") is not None else "")
    label += " · " + traffic
    if point.get("rate") is not None:
        label += f" · {values or load_rate_text(point['rate'])} requests/second"
    if point.get("bursts") and pattern != "bursts":
        label += " + bursts"
    if pattern == "interference":
        if short_during_long:
            phase = ("Long-answer background" if point.get("role") == "long_stream" else
                     {"baseline": "Short-only control", "probe": "During a long answer"}.get(point.get("phase")))
        else:
            phase = "Long-input probe" if point.get("role") == "probe" else {"baseline": "Short-only control", "probe": "During long-input probe"}.get(point.get("phase"))
        if phase:
            label += " · " + phase
    return label


def _comparison_cohort(row):
    point = row.get("load_point")
    if point:
        return tuple(point.get(name) for name in
                     ("type", "workload", "shape", "pattern", "level", "rate", "bursts", "phase", "role"))
    return row.get("scenario")


def _comparison_outputs(target):
    if "observed_outputs" in target:
        return target["observed_outputs"]
    outputs, seen = [], set()
    for row in target.get("comparisons", []):
        key = row.get("check"), _comparison_cohort(row)
        work = row.get("output_work")
        if key not in seen and work and work.get("current") and work.get("baseline"):
            seen.add(key)
            observations = _output_observations(row.get("check"), row.get("scenario"), work["current"], work["baseline"])
            if row.get("load_point"):
                for observation in observations:
                    observation["load_point"] = row["load_point"]
            outputs.extend(observations)
    return outputs


def _baseline_verdict(row: dict[str, Any]) -> tuple[str, str]:
    if row.get("descriptive"):
        return "Observed result", "muted"
    if row.get("status") == "fail":
        return "Worse", "fail"
    if row.get("warnings"):
        return "Interpretation limited", "inconclusive"
    if row.get("status") != "pass":
        return "Not comparable", "inconclusive"
    # Recorded only when the comparison established the gain, so a report without it claims nothing.
    if row.get("improved"):
        return "Better", "pass"
    return "No material change", "muted"


def _baseline_display_rows(target: dict[str, Any], *, target_index: int = 0) -> list[dict[str, Any]]:
    rows = [dict(row, _evidence_id=f"comparison-metric-{target_index}-{index}")
            for index, row in enumerate(target.get("comparisons", []))]
    rows.extend(dict(row, _evidence_id=f"comparison-output-{target_index}-{index}")
                for index, row in enumerate(_comparison_outputs(target)))
    load = target.get("load_test")
    if load:
        from .load_test import point_label

        for point_index, point in enumerate(load.get("points", [])):
            before, after = point.get("baseline") or {}, point.get("current") or {}
            rows.append(dict(point, metric="Load acceptance: " + point_label(after or before),
                             _evidence_id=f"comparison-load-{target_index}-{point_index}",
                             baseline=point.get("baseline_acceptance", before.get("status", "Unknown")),
                             current=point.get("current_acceptance", after.get("status", "Unknown")), check="load",
                             baseline_samples=before.get("dispatched"), current_samples=after.get("dispatched"),
                             sample_basis="dispatched",
                             scenario=point_label(after or before)))
        if not load.get("points"):
            rows.append(dict(load, metric="Tested load acceptance", baseline=None, current=None,
                             _evidence_id=f"comparison-load-{target_index}"))
    return rows


def _summary_measurement(row: dict[str, Any], value: Any) -> str:
    if value is None:
        return "Not recorded"
    if isinstance(value, str):
        return value.replace("_", " ").capitalize()
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "Not recorded"
    metric = row.get("metric", "")
    if row.get("change_unit") == "percentage_points" or metric.endswith("_rate"):
        return f"{value * 100:,.1f}%"
    unit = (" ms" if metric.endswith("_ms") else
            " tok/s" if metric.endswith("tokens_per_second") else
            " tokens" if metric == "output_tokens" else
            " chars" if metric == "output_chars" else
            " req/s" if "delta_rps" in row or metric.endswith("(requests/s)") else "")
    return f"{value:,.1f}{unit}"


def _summary_signed(value: float) -> str:
    rounded = Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{rounded:+,f}".removesuffix(".0")


def _summary_change(row: dict[str, Any]) -> str:
    if row.get("change_withheld"):
        return "Not comparable"
    change = row.get("observed_change")
    if isinstance(change, (int, float)) and math.isfinite(change):
        unit = " percentage points" if row.get("change_unit") == "percentage_points" else "%"
        return f"{_summary_signed(change)}{unit}"
    delta = row.get("observed_delta")
    if isinstance(delta, (int, float)) and math.isfinite(delta):
        return ("+" if delta >= 0 else "") + _summary_measurement(row, delta)
    delta = row.get("delta_rps")
    if isinstance(delta, (int, float)) and math.isfinite(delta):
        return f"{delta:+,.1f} req/s"
    change = row.get("acceptance_change")
    if change:
        return str(change).replace("_", " ").capitalize()
    before, after = row.get("baseline"), row.get("current")
    metric = row.get("metric", "")
    if metric == "attribution_outcome" or (metric == "policy_acceptance" and row.get("check") == "gateway_access"):
        return ("Not comparable" if row.get("status") == "inconclusive" else
                "Same outcome" if before == after else "Outcome changed")
    if metric == "policy_acceptance":
        if row.get("status") == "inconclusive":
            return "Not comparable"
        if before is None or after is None:
            return "Not recorded"
        return "Same qualification" if before == after else "Qualification changed"
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (before, after)):
        return "Not recorded"
    delta = after - before
    if delta == 0:
        return "No change"
    if metric.endswith("_rate"):
        return f"{_summary_signed(delta * 100)} percentage points"
    if before == 0:
        unit = _summary_measurement(row, delta).partition(" ")[2]
        return f"{_summary_signed(delta)}{' ' + unit if unit else ''} · from zero"
    return f"{_summary_signed(delta * 100 / before)}%"


_REQUEST_TIMING_EXCLUSION_CODES = (
    "request_work_differs", "prefill_evidence_unavailable", "comparison_settings_differ",
    "endpoint_traffic_unavailable", "endpoint_traffic_differs",
)


def _public_timing_change(value, *, positive=False):
    if not isinstance(value, dict):
        return None
    change = {key: value.get(key) for key in ("baseline", "current", "delta")}
    if any(type(number) not in (int, float) or not -float_info.max <= number <= float_info.max
           for number in change.values()):
        return None
    before, after = change["baseline"], change["current"]
    if min(before, after) < 0 or (positive and min(before, after) == 0):
        return None
    return change if math.isclose(change["delta"], after - before, rel_tol=1e-9) else None


def _public_request_timings(rows):
    if not isinstance(rows, list):
        return []
    projected = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        identity = {key: row.get(key) for key in ("request_id", "baseline_request_id", "scenario", "fixture_id")}
        if any(not isinstance(value, str) or not 0 < len(value) <= MAX_SANITIZE_STRING_CHARS
               for value in identity.values()):
            continue
        if prefill := _public_timing_change(row.get("prefill_ms"), positive=True):
            projected.append({**identity, "prefill_ms": prefill,
                              "first_output_ms": _public_timing_change(row.get("first_output_ms"))})
    return projected


def _public_prefill_rates(rows):
    if not isinstance(rows, list):
        return []
    projected = {}
    duplicates = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        length, matched, planned = (row.get(key) for key in ("input_tokens", "matched", "planned"))
        if (any(type(value) is not int for value in (length, matched, planned))
                or not 1024 <= length <= 262144 or not 0 <= matched <= planned <= 20 or planned == 0):
            continue
        exclusions = row.get("exclusions")
        counts = {}
        if isinstance(exclusions, dict):
            counts = {code: count for code in PREFILL_RATE_EXCLUSION_LABELS
                      if type(count := exclusions.get(code)) is int and 0 < count <= planned}
        if sum(counts.values()) != planned - matched:
            continue
        change = _public_timing_change(row.get("tokens_per_second"), positive=True)
        if change is None and matched == planned:
            continue
        if length in projected:
            duplicates.add(length)
        projected[length] = {"input_tokens": length, "matched": matched, "planned": planned,
                             "tokens_per_second": change if matched == planned else None, "exclusions": counts}
    # Two reports can each contribute eight distinct planned lengths.
    return [projected[length] for length in sorted(projected.keys() - duplicates)] if len(projected) <= 16 else []


def comparison_target_for_display(target: dict) -> dict:
    """Project saved comparison diagnostics and expand a recorded URL reason."""
    if changes := target.get("answer_changes"):
        from .answer_changes import describe_answer_changes

        target = {**target, "answer_changes": describe_answer_changes(changes)}
    if "request_timings" in target or "request_timing_exclusions" in target:
        target = dict(target)
        if timings := _public_request_timings(target.pop("request_timings", None)):
            target["request_timings"] = timings
        exclusions = target.pop("request_timing_exclusions", None)
        if isinstance(exclusions, dict):
            counts = {code: count for code in _REQUEST_TIMING_EXCLUSION_CODES
                      if type(count := exclusions.get(code)) is int and 0 < count < 2**53}
            if counts:
                target["request_timing_exclusions"] = counts
    if "prefill_rates" in target:
        target = dict(target)
        if rates := _public_prefill_rates(target.pop("prefill_rates")):
            target["prefill_rates"] = rates
    if "host_memory" in target:
        target = {**target, "host_memory": public_host_memory_comparison(target["host_memory"])}
    old = "Target url differs or is unknown."
    if old not in target.get("reasons", []):
        return target
    detail = next((item for item in target.get("reason_details", [])
                   if item.get("key") == "url" and item.get("text") == old), None)
    if not detail:
        return target
    current, baseline = (_recorded_url(detail.get(side)) for side in ("current", "baseline"))
    if detail.get("code") == "target_differs" and (current is None or baseline is None):
        # The recorded decision survives redaction, but the changed component may not.
        reason = "The target URL changed."
    else:
        reason = _target_url_reason(current, baseline)
    result = {**target, "reasons": [reason if text == old else text for text in target["reasons"]],
              "reason_details": [{**item, "text": reason} if item is detail else item
                                 for item in target["reason_details"]]}
    if target.get("summary"):
        result["summary"] = target["summary"].replace(old, reason)
    return result


def _comparison_blockers(targets: list[dict]) -> str:
    blockers = []
    for target in targets:
        if target.get("status", "inconclusive") != "inconclusive":
            continue
        target = comparison_target_for_display(target)
        reasons = target.get("reasons") or []
        if reasons:
            reason = next((item["text"] for item in target.get("reason_details", [])
                           if item.get("key") == "url" and item.get("text") in reasons), reasons[0])
        else:
            reason = target.get("summary") or next((row["reason"] for row in target.get("comparisons", [])
                                                    if row.get("status") == "inconclusive" and row.get("reason")), None)
        if reason:
            blockers.append(f"{target['target']}: {reason}" if len(targets) > 1 and target.get("target") else reason)
    return " ".join(dict.fromkeys(blockers))


def load_level_sentences(target: dict[str, Any]) -> list[str]:
    """Which load levels of one compared target the verdict covers, and why it leaves out the others."""
    rows = [row for row in (target.get("load_test") or {}).get("points", []) if row.get("comparison")]
    if rows and not target.get("load_exclusions") and all(
            row["comparison"] == states.LOAD_LEVEL_COMPARED for row in rows):
        return ["The tested load level was compared." if len(rows) == 1
                else f"All {len(rows)} tested load levels were compared."]
    sentences = []
    for comparison, title, ending in (
            (states.LOAD_LEVEL_COMPARED, "Load levels compared", "."),
            (states.LOAD_LEVEL_PARTIAL, "Load levels partly compared", "."),
            (states.LOAD_LEVEL_ACCEPTANCE_ONLY, "Load levels compared on acceptance only", "."),
            (states.LOAD_LEVEL_EXCLUDED, "Load levels not compared", "."),
            (states.LOAD_LEVEL_INSUFFICIENT, "Load levels with too little evidence", "; see comparison details.")):
        groups = defaultdict(list)
        for row in rows:
            if row["comparison"] == comparison:
                point = row["current"] or row["baseline"]
                groups[point.get("type"), _comparison_load_label(point, "*"), row.get("unmatched")].append(point)
        labels = []
        for (kind, _, reason), points in groups.items():
            values = [point["level"] if point["pattern"] == "concurrent" else point["rate"] for point in points]
            label = _comparison_load_label(points[0], ", ".join(load_rate_text(value) for value in values if value is not None))
            if kind == "stress":  # its shapes can also run as input/output combinations
                label = f"Token stress · {label}"
            labels.append(label + (f" ({reason.rstrip('.')})" if reason else ""))
        if labels:
            sentences.append(f"{title}: {'; '.join(labels)}{ending}")
    return sentences


def _improvement_sentence(entries: list[tuple], shown: list[dict]) -> str | None:
    """Name one established improvement, and the drops in delivery or correctness it could distract from.

    ``entries`` are all (display, recorded) rows in priority order; ``shown`` are those left after merging."""
    improved = [(display, row) for display, row in entries if display["verdict"] == "Improvement detected"]
    if not improved:
        return None

    def scope_key(entry):
        display, row = entry
        return display["target"], display["check"], row.get("scenario")

    def dropped(row):
        before, after = row.get("baseline"), row.get("current")
        if row.get("metric") not in {"correctness_rate", "valid_completion_rate", "error_rate"} or None in (before, after):
            return False
        return after > before if row["metric"] == "error_rate" else after < before

    named = improved[0]
    display = named[0]
    text = (f"Improvement: {display['label']} ({display['scope']}): {display['baseline']} → "
            f"{display['current']} ({display['change']}; {display['samples']}).")
    # Timing covers valid responses only, so losing slow requests can look like a speedup.
    scopes = {scope_key(entry) for entry in improved}
    drops = [entry for entry in entries if entry[0]["status"] != "pass" and dropped(entry[1])
             and scope_key(entry) in scopes]
    if drops:
        first = min(drops, key=lambda entry: scope_key(entry) != scope_key(named))
        where = "the same scope" if scope_key(first) == scope_key(named) else first[0]["scope"]
        text += f" In {where}, " + "; ".join(
            f"{entry[0]['label']}: {entry[0]['baseline']} → {entry[0]['current']} ({entry[0]['verdict']})"
            for entry in drops if scope_key(entry) == scope_key(first)) + "."
        # Checks that reuse one request sample record the same drop.
        elsewhere = dict.fromkeys(f"{display['label']} ({display['verdict']})" for display, row in drops
                                  if row.get("evidence_ids") != first[1].get("evidence_ids"))
        if elsewhere:
            text += f" Worse in other scopes: {', '.join(elsewhere)}."
    if sum(row["verdict"] == "Improvement detected" for row in shown) > 1:
        text += " Other measurements also improved."
    return text


def comparison_summary(report: RunReport) -> dict[str, Any]:
    """Project recorded comparison evidence for the app and portable report, without rescoring it."""
    baseline = report.baseline
    result = {"current_acceptance": _acceptance_status(report), "comparison_status": "absent",
              "reference": None, "reason": "No baseline selected.", "rows": [],
              "total_rows": 0, "omitted_rows": 0}
    if not baseline:
        return result
    status = baseline.get("status") or "inconclusive"
    result.update(comparison_status=status, reference={
        "name": baseline.get("saved_baseline_name") or baseline.get("name") or baseline.get("run_id") or "Reference",
        "run_id": baseline.get("run_id"), "started_at": baseline.get("source_started_at"),
        "finished_at": baseline.get("source_finished_at"),
        "acceptance": (baseline.get("acceptance") or {}).get("baseline"),
    })
    reason = {"pass": "No material regression was recorded in the comparable evidence.",
              "fail": "A material regression was recorded in the compared evidence."}.get(
                  status, "The evidence cannot confirm or rule out a regression.")
    if status == "inconclusive":
        reason = _comparison_blockers(baseline.get("targets", [])) or reason
    result["reason"] = reason
    targets = baseline.get("targets", [])
    load_levels = [f"{target['target']}: {sentence}" if len(targets) > 1 and target.get("target") else sentence
                   for target in targets for sentence in load_level_sentences(target)]
    if load_levels:
        result["load_levels"] = load_levels
    labels = {"correctness_rate": "Correct answers", "valid_completion_rate": "Completed valid responses",
              "error_rate": "Request errors", "latency_ms": "Full response time",
              "latency_p95_ms": "Full response time · p95", "first_output_ms": "First useful output",
              "first_output_p95_ms": "First useful output · p95",
              "first_output_uncached_ms": "First useful output · mostly uncached prompt",
              "first_output_cached_ms": "First useful output · mostly cached prompt", "max_stream_gap_ms": "Longest pause per response",
              "max_stream_gap_p95_ms": "Longest pause per response · p95",
              "output_tokens_per_second": "Output rate, including initial wait",
              "generation_tokens_per_second": "Generation pace", "output_tokens": "Answer length · tokens",
              "output_chars": "Answer length · characters", "attribution_outcome": "Attribution outcome"}
    core_metrics = ["correctness_rate", "latency_ms", "first_output_ms", "valid_completion_rate", "error_rate"]
    rows = []
    # Checks that reuse one request sample record the same measurement; merge them like other scopes.
    scope_fields = {"check", "scenario", "scenario_label", "condition_id", "load_point", "evidence_ids", "_evidence_id"}
    # A scope names each part once, and the target only when the run has several.
    configured = [item.get("name") for item in (report.manifest.get("config") or {}).get("targets") or []]
    multi_target = len(set(configured) | {target.get("target") for target in baseline.get("targets", [])} - {None}) > 1
    for target_index, target in enumerate(baseline.get("targets", [])):
        seen = set()
        for row in _baseline_display_rows(target, target_index=target_index):
            fingerprint = json.dumps({name: value for name, value in row.items()
                                      if name != "_evidence_id"}, sort_keys=True)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            check, metric = row.get("check"), row.get("metric", "Metric")
            scope = (row.get("scenario_label") or
                     (_comparison_load_label(row["load_point"]) if row.get("load_point") else
                      _condition_label(row.get("condition_id") or row.get("scenario") or check or "Run comparison",
                                       target=target.get("target"), report=report)))
            section = ("gateway-attribution-outcomes" if metric == "attribution_outcome" else
                       "gateway-access-decisions" if check == "gateway_access" else
                       "gateway-policy-outcomes" if check == "gateway_policy" and metric == "policy_acceptance" else
                       "load-acceptance" if (row["_evidence_id"] or "").startswith("comparison-load-") else
                       "answers" if metric in {"correctness_rate", "output_tokens", "output_chars"} else
                       "delivery" if metric in {"valid_completion_rate", "error_rate"} else
                       "timing" if metric in labels else "comparison")
            row_status = row.get("status") or "inconclusive"
            row_reason = " ".join(dict.fromkeys(filter(None, [row.get("reason"), *(
                warning.get("message") for warning in row.get("warnings", []))])))
            label = labels.get(metric, str(metric).replace("_", " ").capitalize())
            if row.get("aggregation") == "median" and "p95" not in label:
                label += " · median"
            display = {"target": target.get("target"), "check": check, "metric": metric,
                         "scope": " · ".join(dict.fromkeys(str(value) for value in
                             (target.get("target") if multi_target else None, CHECK_NAMES.get(check, check), scope)
                             if value)),
                         "label": label, "baseline": _summary_measurement(row, row.get("baseline")),
                         "current": _summary_measurement(row, row.get("current")),
                         "change": _summary_change(row),
                         "status": row_status,
                         "verdict": {"Observed result": "Observed result", "Worse": "Regression detected",
                             "Interpretation limited": "Interpretation limited", "Better": "Improvement detected",
                             "No material change": "No material regression"}.get(
                                 _baseline_verdict(row)[0], "Inconclusive"),
                         "reason": row_reason, "samples": " · ".join(
                             (f"{side.capitalize()} {row[side + '_samples']} dispatched" if row.get("sample_basis") == "dispatched"
                              else f"{side.capitalize()} n={row[side + '_samples']}"
                              + (f" · {unknown} unknown cache" if (unknown := (row.get("cache_unknown_samples") or {}).get(side)) else ""))
                             if row.get(side + "_samples") is not None
                             else f"{side.capitalize()} samples not recorded" for side in ("baseline", "current")),
                         "evidence_section": section,
                         "evidence_id": row["_evidence_id"]}
            changed = row.get("baseline") is not None and row.get("current") is not None and row["baseline"] != row["current"]
            severity = 1 if display["verdict"] == "Interpretation limited" else {"fail": 0, "inconclusive": 1, "pass": 2 if display["verdict"] == "Improvement detected" else 3}.get(row_status, 1)
            empty = display["baseline"] == display["current"] == "Not recorded"
            # Cached/uncached breakdowns never push out headline rows unless they fail.
            priority = (metric in _CACHE_SPLIT_METRICS and row_status != "fail",
                        display["verdict"] == "Observed result", empty, severity, not changed,
                        core_metrics.index(metric) if metric in core_metrics else len(core_metrics))
            evidence = json.dumps({name: value for name, value in row.items()
                                   if name not in scope_fields}, sort_keys=True)
            rows.append((priority, display, evidence, row))
    groups: dict[tuple, list[dict[str, Any]]] = {}
    unique = {}
    rows.sort(key=lambda entry: entry[0])
    for priority, row, evidence, _ in rows:
        key = row["reason"], evidence
        if key in unique:
            representative = unique[key]
            representative["other_scopes"] = representative.get("other_scopes", 0) + 1
            continue
        unique[key] = row
        groups.setdefault(priority[:4], []).append(row)
    selected = []
    for candidates in groups.values():
        representatives = {}
        for row in candidates:
            representatives.setdefault(row["evidence_section"], row)
        ordered = [*representatives.values(), *(row for row in candidates
                   if row is not representatives[row["evidence_section"]])]
        selected.extend(ordered[:3 - len(selected)])
        if len(selected) == 3:
            break
    shown = len(selected) + sum(row.get("other_scopes", 0) for row in selected)
    result.update(rows=selected, total_rows=len(rows), omitted_rows=max(0, len(rows) - shown))
    if improvement := _improvement_sentence([(display, row) for _, display, _, row in rows], list(unique.values())):
        result["improvement"] = improvement
    from .answer_changes import total_answer_changes

    if changes := total_answer_changes(baseline):
        result["answer_changes"] = changes
    return result


def scenario_measurements(report: RunReport) -> list[dict[str, Any]]:
    """Whole-run measurements per (target, scenario), in first-seen order.

    Latency percentiles use valid completed requests only; failures and timeouts
    are counted alongside them. Missing values are None.
    """
    groups: dict[tuple[str, str], list[RequestRecord]] = defaultdict(list)
    for record in report.requests:
        groups[(record.target, record.scenario)].append(record)
    rows = []
    for (target, scenario), records in groups.items():
        valid = [r for r in records if r.valid and r.status == "completed"]
        times = [r.elapsed_ms for r in valid]
        first = [r.first_output_ms for r in valid if r.first_output_ms is not None]
        generation = [rate for r in valid if (rate := r.generation_tokens_per_second) is not None]
        end_to_end = [rate for r in valid if (rate := _rate(r)) is not None]
        scored = [r for r in records if r.score is not None]

        def finite(value):
            return value if value is not None and math.isfinite(value) else None

        rows.append({"target": target, "scenario": scenario,
                     "label": _condition_label(scenario, target=target, report=report, workload=records[0].workload),
                     "requests": len(records), "valid": len(valid),
                     "errors": sum(r.status == "failed" for r in records),
                     "timeouts": sum(r.status == "timeout" for r in records),
                     "cancelled": sum(r.status == "cancelled" for r in records),
                     "latency_p50_ms": finite(percentile(times, .5)), "latency_p95_ms": finite(percentile(times, .95)),
                     "first_output_p50_ms": finite(percentile(first, .5)),
                     "generation_pace_p50": finite(percentile(generation, .5)), "generation_pace_samples": len(generation),
                     "end_to_end_p50": finite(percentile(end_to_end, .5)),
                     "scored_correct": sum(r.score is True for r in scored), "scored": len(scored)})
    return rows


def _condition_label(scenario: str, *, target: str | None = None,
                     report: RunReport | None = None, workload: dict[str, Any] | None = None) -> str:
    from .conditions import condition_display_name

    summaries = list(report.conditions or []) if report else []
    if report:
        summaries.extend({**row, "target": name} for name, observation in report.observations.get("targets", {}).items()
                         for row in observation.get("conditions", []))
    summary = next((row for row in summaries if (target is None or row.get("target", target) == target)
                    and (row.get("condition_id") or row.get("condition", {}).get("id")) == scenario), {})
    return condition_display_name(scenario, workload, condition=summary.get("condition"), name=summary.get("name"))


def check_timing_violation_ids(check: CheckResult) -> set[str]:
    violations = check.metrics.get("violations", [])
    return {rid for rid in violations if isinstance(rid, str)} if isinstance(violations, list) else set()


def refresh_saved_observations(report: RunReport) -> RunReport:
    """Refresh measurement counts from the records actually retained in the report."""
    raw_counts = report.observations.get("request_counts")
    counts = known_request_counts(raw_counts)
    if counts is None:
        unavailable = unavailable_request_counts(raw_counts)
        if unavailable is not None:
            unavailable["saved_observations"] = sum(
                record.scenario not in states.SETUP_PROBE_SCENARIOS for record in report.requests)
            report.observations["request_counts"] = unavailable
        return report
    targets = counts["targets"]
    for target_counts in targets.values():
        target_counts["saved_observations"] = 0
    saved = 0
    for record in report.requests:
        if record.scenario not in states.SETUP_PROBE_SCENARIOS:
            saved += 1
            if record.target in targets:
                targets[record.target]["saved_observations"] += 1
    counts["saved_observations"] = saved
    report.observations["request_counts"] = counts
    return report


def request_count_lines(report: RunReport, *, grouped: bool = True) -> list[str]:
    """Format recorded inference accounting without inventing missing evidence.

    ``grouped=False`` keeps plain digits (15014), the format the machine-read ``--quiet`` output keeps."""
    format_number = _format_number if grouped else str
    raw_counts = report.observations.get("request_counts")
    counts = known_request_counts(raw_counts)
    if counts is None:
        unavailable = unavailable_request_counts(raw_counts)
        if unavailable is None:
            return ["Requests: not recorded for this report"]
        saved = unavailable["saved_observations"]
        noun = "saved observation" if saved == 1 else "saved observations"
        return [f"Requests: counts unavailable for this recovered run · {format_number(saved)} {noun}"]
    saved = counts["saved_observations"]
    saved_label = "saved observation" if saved == 1 else "saved observations"
    lines = [f"Requests: {format_number(counts['sent'])} sent · {format_number(counts['budget_counted'])} counted toward the limit"
             f" · {format_number(counts['budget_exempt'])} exempt · {format_number(saved)} {saved_label}"]
    if counts.get("budget_counted_unsent", 0):
        lines[0] += f" · {format_number(counts['budget_counted_unsent'])} counted but not sent"
    if counts.get("complete") is False:
        lines[0] += " (recovered; may be incomplete)"
    if counts["budget_exempt"]:
        labels = {states.REQUEST_BUDGET_EXEMPTION_PREFLIGHT: "connection preflight", states.REQUEST_BUDGET_EXEMPTION_RESTART_READINESS: "restart readiness probe"}
        reasons = [f"{format_number(count)} {labels[reason]}{'s' if count != 1 else ''}"
                   for reason, count in counts["budget_exempt_by_reason"].items() if count]
        lines.append("Exempt: " + ", ".join(reasons))
    return lines


def request_count_summary(report: RunReport) -> str:
    """The one request number a reader needs, ``Requests: 1,561 sent`` (``renderRequestCounts`` in run-view.mjs).

    The limit, exempt and saved-observation counts are in ``request_count_breakdown``."""
    counts = known_request_counts(report.observations.get("request_counts"))
    if counts is None:
        return request_count_lines(report)[0]
    return (f"Requests: {_format_number(counts['sent'])} sent"
            + (" (recovered; may be incomplete)" if counts.get("complete") is False else ""))


def request_count_breakdown(report: RunReport) -> list[str]:
    """Each secondary request count with what it means; empty when counts were not recorded."""
    counts = known_request_counts(report.observations.get("request_counts"))
    if counts is None:
        return []
    labels = {states.REQUEST_BUDGET_EXEMPTION_PREFLIGHT: "connection preflight",
              states.REQUEST_BUDGET_EXEMPTION_RESTART_READINESS: "readiness probe after a restart"}
    exempt = ", ".join(f"{_format_number(count)} {labels[reason]}"
                       for reason, count in counts["budget_exempt_by_reason"].items() if count)
    lines = [f"{_format_number(counts['budget_counted'])} counted toward Maximum requests: the requests the limit charges.",
             f"{_format_number(counts['budget_exempt'])} exempt from the limit"
             + (f" ({exempt})" if exempt else "") + ": setup requests the limit does not charge.",
             f"{_format_number(counts['saved_observations'])} saved in report.json: the measurement requests you can inspect; "
             "setup probes are not saved."]
    if counts.get("budget_counted_unsent", 0):
        lines.append(f"{_format_number(counts['budget_counted_unsent'])} counted but not sent: scheduled requests that "
                     "used the limit without reaching the endpoint.")
    targets = counts.get("targets") or {}
    if len(targets) > 1:
        # Several endpoints: each one's own counts (``targetCounts`` in run-view.mjs).
        for name, item in targets.items():
            unsent = (f" · {_format_number(item['budget_counted_unsent'])} counted but not sent"
                      if item.get("budget_counted_unsent") else "")
            lines.append(f"{_format_number(item['sent'])} sent to {name}: {_format_number(item['budget_counted'])} counted · "
                         f"{_format_number(item['budget_exempt'])} exempt · {_format_number(item['saved_observations'])} saved{unsent}.")
    return lines


def _atomic_write_chunks(path: Path, chunks) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", prefix=path.name + ".",
                                         suffix=".tmp", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            for chunk in chunks:
                file.write(chunk)
            file.flush()
            os.fsync(file.fileno())
        replace_run_file(temporary, path)
        temporary = None
        try:
            fsync_directory(path.parent)
        except OSError as error:
            raise PublishedWriteError(error) from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class PublishedWriteError(OSError):
    """A failure after the atomic rename: ``path`` already holds the complete new contents."""

    def __init__(self, error: OSError):
        super().__init__(error.errno, error.strerror, error.filename)


def _atomic_write(path: Path, contents: str) -> None:
    if path.name == ".web.json":
        write_metadata(path.parent, json.loads(contents))
    else:
        _atomic_write_chunks(path, (contents,))


class ReportWriteError(OSError):
    def __init__(self, error: OSError, failed_file: str, *, json_complete: bool):
        super().__init__(error.errno, error.strerror, error.filename)
        self.failed_file = failed_file
        self.json_complete = json_complete


def _write_failure_reason(error: OSError) -> str:
    return {errno.ENOSPC: "disk full", errno.EDQUOT: "disk quota exceeded",
            errno.EROFS: "read-only disk", errno.EACCES: "permission denied",
            errno.EPERM: "permission denied"}.get(error.errno, "disk write error")


def report_write_warning(error: ReportWriteError) -> str:
    """One line for a write_report error that left report.json complete (cleanup after it failed)."""
    return f"Report cleanup could not finish: {_write_failure_reason(error)}; report.json is complete"


def write_comparison_report(report: RunReport, directory: Path, *, max_run_storage: int) -> None:
    """Replace a saved report atomically without reapplying response retention.

    Baseline snapshots may share the original inode. Atomic replacement preserves
    those snapshots, and a comparison never discards existing request evidence.
    """
    report = report.model_copy(update={"baseline": sanitize(report.baseline, bounded=False)})
    if max_run_storage and _json_size(report) > max_run_storage:
        raise OSError(errno.ENOSPC, "Comparison exceeds the per-run storage limit")
    directory = Path(directory)
    with run_folder_lock(directory):
        _atomic_write_chunks(directory / "report.json", _report_json_chunks(report))
        _remove_previous_page(directory)


def _remove_previous_page(directory: Path) -> None:
    # A previous report.html describes a different report.json; never leave it stale.
    # Only a Giraffe page is removed: any other file there is not the run's to delete.
    from .report_html import remove_giraffe_page

    remove_giraffe_page(directory / "report.html")


def write_report(report: RunReport, directory: Path, *, max_run_storage: int = DEFAULT_LIMITS["max_run_storage"],
                 preserve_evidence: bool = False, create_directory: bool = True,
                 expected_evidence_version: tuple[int, ...] | None = None) -> Path:
    """Save compact JSON. report.html is written afterwards by report_html.write_report_html.

    ``create_directory=False`` (and ``preserve_evidence=True``) only update an existing
    run: a directory cleanup deleted meanwhile is never recreated. The latency summary
    goes into ``.web.json`` of any non-``.baselines`` run directory (history readers
    need it even without lifecycle metadata; reconciliation ignores such rows). A
    superseded summary.json is removed by ``storage.reconcile_run_metadata``.
    """
    directory = Path(directory)
    if isinstance(max_run_storage, bool) or not isinstance(max_run_storage, int) or max_run_storage < 0:
        raise ValueError("max_run_storage must be a non-negative integer")
    try:
        if preserve_evidence or not create_directory:
            if not directory.is_dir():
                raise FileNotFoundError(errno.ENOENT, "Run directory no longer exists", str(directory))
        else:
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ReportWriteError(error, "report.json", json_complete=False) from error
    retained = refresh_saved_observations(_retained(report))
    # Retention owns a separate count object; explicitly publish its saved count
    # to the caller so CLI summaries match the report written below.
    if "request_counts" in retained.observations:
        from copy import deepcopy

        report.observations["request_counts"] = deepcopy(retained.observations["request_counts"])
    json_path = directory / "report.json"
    from .latency import latency_summary

    with contextlib.ExitStack() as held:
        if expected_evidence_version is not None:
            from .evidence import created_with_evidence_lock

            # A stream can hold buffered records even when its revision is unchanged.
            held.enter_context(evidence_lock(directory, appending=False))
            if evidence_version(directory) != list(expected_evidence_version):
                raise JournalInUseOrChanged
            preserve_evidence = preserve_evidence or not created_with_evidence_lock(directory)
        try:
            held.enter_context(run_folder_lock(directory))
        except OSError as error:
            raise ReportWriteError(error, "report.json", json_complete=False) from error
        try:
            if not is_baseline_path(directory):
                update_metadata(directory, {"latency_summary": latency_summary(report)})
        except Exception as error:
            logger.exception("Could not save latency summary for %s", report.run_id)
            reason = _write_failure_reason(error) if isinstance(error, OSError) else type(error).__name__
            warning = f"Latency summary could not be saved: {reason}"
            report.warnings.append(warning)
            if retained.warnings is not report.warnings:
                retained.warnings.append(warning)
        _storage_limited(retained, max_run_storage)
        try:
            _atomic_write_chunks(json_path, _report_json_chunks(retained))
        except PublishedWriteError as error:
            # report.json is durably renamed into place; only the directory fsync failed.
            raise ReportWriteError(error, "report.json", json_complete=True) from error
        except OSError as error:
            raise ReportWriteError(error, "report.json", json_complete=False) from error
        # The completed, durably published report now owns the evidence. A crash
        # before this point must leave the journal available for recovery. A preserved
        # journal needs no second fsync: _atomic_write_chunks already synced the rename.
        # An older writer that does not participate in the lease can still have
        # changed the journal during serialization. Leave those bytes available.
        if not preserve_evidence and (expected_evidence_version is None
                                      or evidence_version(directory) == list(expected_evidence_version)):
            try:
                (directory / "evidence.jsonl").unlink(missing_ok=True)
                fsync_directory(directory)
            except OSError as error:
                raise ReportWriteError(error, "evidence.jsonl", json_complete=True) from error
        _remove_previous_page(directory)
    return json_path


def save_failure_summary(report: RunReport, directory: Path, error: OSError) -> str:
    if is_baseline_path(directory):
        # Baselines are never modified: no report removal, no summary.json.
        return f"Report could not be saved ({_write_failure_reason(error)}); baselines are left untouched."
    if getattr(error, "json_complete", False):
        return report_write_warning(error)
    from .runner import cause_of, finished_fields

    reason = _write_failure_reason(error)
    directory = Path(directory)
    # An intact journal still holds the evidence; recovery rebuilds the report from it.
    try:
        kept = journal_intact(directory)
    except OSError:
        kept = True  # unreadable now, not gone: recovery retries it
    prefix = (f"Report could not be saved ({reason}). Request evidence for "
              f"{len(report.requests)} requests was {'kept for recovery' if kept else 'lost'}; ")
    for name in ("report.json", "report.html"):
        try:
            (directory / name).unlink(missing_ok=True)
        except OSError:
            pass
    message = prefix + "a summary was saved."
    summary = {**finished_fields(cause_of(report), report.abort_reason), "run_id": report.run_id, "overall": report.overall, "state": states.RUN_ERROR,
               "started_at": report.started_at, "finished_at": report.finished_at,
               "request_counts": report.observations.get("request_counts"), "summary_saved": True, "error": message,
               "checks": [{"id": check.id, "target": check.target, "title": check.title[:MAX_FAILURE_SUMMARY_TITLE_CHARS],
                           "status": check.status, "summary": (
                               text if len(text := _without_answer_excerpts(check.summary)) <= MAX_FAILURE_SUMMARY_CHARS
                               else text[:MAX_FAILURE_SUMMARY_CHARS] + " … [truncated]"),
                           **({"reasons": [item.model_dump(mode="json") for item in check.reasons]}
                              if check.reasons else {})}
                          for check in report.checks]}
    try:
        _atomic_write(directory / "summary.json", json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    except PublishedWriteError:
        return message  # summary.json is in place; only the directory fsync failed
    except OSError:
        return prefix + "no summary could be saved."
    return message


def reproduction_export(report: RunReport) -> dict:
    from .invocation import safe_invocation
    retained = _retained(report)
    return {"schema_version": "1", "source_run_id": report.run_id,
            "source_outcome": report.overall,
            "invocation": safe_invocation(retained.manifest.get("invocation")),
            "config": retained.manifest.get("config", {}),
            "fixture_pack": retained.manifest.get("fixture_pack", {}),
            **({"gateway_access": {check.target: check.metrics["gateway_access"]
                                   for check in retained.checks
                                   if check.id == "gateway_access" and check.metrics.get("gateway_access")}}
               if any(check.id == "gateway_access" and check.metrics.get("gateway_access") for check in retained.checks) else {}),
            **({"gateway_policy": {check.target: check.metrics["gateway_policy"] for check in retained.checks
                                   if check.id == "gateway_policy" and check.metrics.get("gateway_policy")}}
               if any(check.id == "gateway_policy" for check in retained.checks) else {}),
            **({"gateway_attribution": {check.target: check.metrics for check in retained.checks
                                         if check.id == "gateway_attribution"}}
               if any(check.id == "gateway_attribution" for check in retained.checks) else {}),
            **({"multi_user": {check.target: _multi_user_export(check.metrics["multi_user"])
                               for check in retained.checks
                               if check.id == "multi_user" and check.metrics.get("multi_user")}}
               if any(check.id == "multi_user" and check.metrics.get("multi_user") for check in retained.checks) else {}),
            "deployments": {name: obs.get("deployment") for name, obs in retained.observations.get("targets", {}).items()},
            "scale_down_history": {name: obs["scale_down"] for name, obs in retained.observations.get("targets", {}).items() if "scale_down" in obs},
            "deployment_history": {name: obs.get("deployment_history", []) for name, obs in retained.observations.get("targets", {}).items()},
            "instructions": ["Supply secret environment-variable references locally.",
                "Match suite and fixture hashes; supply any local fixture/metadata files.",
                "Verify unknown server settings manually. This export cannot recreate inaccessible server state.",
                "Imported launch arguments describe intent and are never executed by this export.",
                "A saved failed run is a reference, not an approved deployment."] +
                (["Scale-down history is evidence only. A new run creates a fresh nonce and requires a new external removal marker."]
                 if any("scale_down" in obs for obs in retained.observations.get("targets", {}).values()) else [])}
