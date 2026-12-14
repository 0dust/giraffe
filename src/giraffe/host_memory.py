"""Collect host-memory evidence for sent inference requests."""

import logging
from collections import Counter, defaultdict
from itertools import combinations
from urllib.parse import urlsplit

from .client import completion_url
from .resources import HostMemoryTracker, is_loopback_url, not_measured_host_memory, spans_intersect
from .run_evidence import cancelled_by_stop
from .telemetry import host_memory_from_snapshots
from .transport import inference_header_bindings

logger = logging.getLogger(__name__)


def start(targets, origin, *, interval):
    # A configured exporter takes precedence, including for forwarded ports.
    local = [target.name for target in targets
             if not target.host_metrics_url and is_loopback_url(target.url)]
    return HostMemoryTracker(local, origin, interval=interval).start()


def note_activity(tracker, name, *, started):
    """Track inference spans without performing memory reads on the request loop."""
    if tracker is not None:
        try:
            (tracker.request_started if started else tracker.request_finished)(name)
        except Exception:
            logger.debug("Host memory hook failed", exc_info=True)


def _host_workload(observation, config, sent_by_condition):
    """Match timed windows by planned length and shortened windows by actual sends too."""
    windows = {window["id"]: window for window in (observation.get("multi_user") or {}).get("windows", [])}
    conditions = {row["condition"]["id"]: row for row in observation["conditions"]}
    workload = {}
    for name, sent in sent_by_condition.items():
        row = conditions.get(name, {})
        if name in windows:
            duration = windows[name]["planned_duration_seconds"]
            limited = windows[name]["cut_short"] or row.get("planned_kind") == "exact"
        elif row.get("planned_kind") == "duration":
            point = row.get("load_point_result") or {}
            duration = point.get("configured_window_seconds", config.load_test.schedule.duration_seconds)
            limited = point.get("cut_short", True)
        elif name == "sustained":
            duration = config.effective_check("recovery")["sustained_seconds"]
            # A missing result also leaves the timed window unconfirmed.
            limited = observation.get("sustained_budget", {}).get("allowance_exhausted") is not False
        else:
            workload[name] = sent
            continue
        workload[name] = {"duration_seconds": duration, "requests": sent if limited else None}
    return workload


def _endpoint(parts):
    try:
        port = parts.port
    except ValueError:
        return None
    if port is None:
        port = {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, parts.hostname, port, parts.path, parts.query


def _host_identity(target, record):
    """Use the sampled node for aliases. A loopback exporter can be an SSH tunnel."""
    if not target.host_metrics_url:
        return None, ("local",)
    node = record["host"].pop("reported_node", None)
    parts = urlsplit(target.host_metrics_url.strip())
    endpoint = _endpoint(parts._replace(path=parts.path.rstrip("/")))
    return node.casefold().rstrip(".") if node else None, endpoint


def _same_host(left, right):
    left_node, left_endpoint = left
    right_node, right_endpoint = right
    if left_node and right_node:
        return left_node == right_node
    return left_endpoint is not None and left_endpoint == right_endpoint


def _inference_route(target):
    endpoint = _endpoint(urlsplit(completion_url(target.url)))
    if endpoint is None:
        return None
    key, headers = inference_header_bindings(target.api_key_env, target.headers_env)
    bindings = [(name.lower(), ref) for name, ref in headers.items()]
    bindings.sort(key=lambda binding: binding[0])
    return endpoint, target.model, key, bindings, target._api_key


def record(config, tracker, observations, records, *, externally_cut):
    sent_by_target = defaultdict(Counter)
    cut_by_target = Counter(externally_cut)
    for request in records:
        if request.sent is True:
            sent_by_target[request.target][request.condition_id] += 1
            if cancelled_by_stop(request):
                cut_by_target[request.target] += 1

    measured_hosts = {}
    for target in config.targets:
        name = target.name
        observation = observations[name]
        sends = sent_by_target[name]
        if not sends:
            evidence = not_measured_host_memory("No requests were sent for this target.")
        elif target.host_metrics_url:
            evidence = host_memory_from_snapshots(
                observation.get("serving_telemetry"), tracker.spans.get(name, []))
        elif name in tracker.local:
            evidence = tracker.record(name)
        else:
            evidence = not_measured_host_memory(
                "Remote target without a host exporter; this machine's memory is not the inference host's.")
        if "window" in evidence:
            measured_hosts[name] = _host_identity(target, evidence)
            evidence["window"].update(
                requests=sum(sends.values()),
                cut_requests=cut_by_target[name],
                workload=_host_workload(observation, config, sends),
            )
        observation["host_memory"] = evidence
    routes = {target.name: _inference_route(target) for target in config.targets}
    for left, right in combinations(routes, 2):
        if left in measured_hosts and right in measured_hosts:
            same_host = _same_host(measured_hosts[left], measured_hosts[right])
        elif left in measured_hosts or right in measured_hosts:
            # A peer on the same inference route can affect the measured host
            # even when it has no exporter of its own.
            same_host = routes[left] is not None and routes[left] == routes[right]
        else:
            continue
        if same_host and spans_intersect(tracker.spans.get(left, []), tracker.spans.get(right, [])):
            for name in (left, right):
                if name in measured_hosts:
                    observations[name]["host_memory"]["window"]["overlapping_targets"] = True
