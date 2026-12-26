"""Compare the observed model placement with the placement a target declares."""

from __future__ import annotations

import re
from datetime import datetime
from itertools import combinations

from . import reason_codes as rc, states
from .deployment import SERVER_ID_HEADERS, _same_ollama_model, sanitize, unknown_placement
from .models import CheckResult
from .summary_text import _placement_time, placement_memory, placement_text, titled

EXPECTED = {"gpu": "full GPU placement", "partial": "at least partial GPU placement", "cpu": "CPU-only placement"}
OBSERVED = {"gpu": "full GPU", "mixed": "a CPU/GPU split", "cpu": "CPU"}
ACCEPTED = {"gpu": {"gpu"}, "partial": {"gpu", "mixed"}, "cpu": {"cpu"}}


def _normalized(digest) -> str:
    """Comparable digest text; blank means not declared or not reported."""
    return "" if digest is None else str(digest).strip().lower().removeprefix("sha256:")


def _same_digest(declared: str, loaded: str) -> bool:
    return declared == loaded or (re.fullmatch(r"[0-9a-f]{12,}", declared) is not None and loaded.startswith(declared))


def _runtime_fact(snapshot: dict, path: str) -> dict:
    """The runtime's own report of a field; a collector's value never identifies the loaded model."""
    return snapshot.get("runtime_reported", {}).get(path) or {}


def _collected_after(fact: dict, record: dict) -> bool:
    try:
        return datetime.fromisoformat(fact["collected_at"]) > datetime.fromisoformat(record["collected_at"])
    except (KeyError, TypeError, ValueError):
        return False


def _server_ids(named: dict) -> frozenset:
    return frozenset((source, name) for source in (*SERVER_ID_HEADERS, "backend_id") for name in named.get(source, ()))


def _several_servers(config, target, answers, read) -> bool:
    if (target.route == "gateway" or target.gateway is not None
            or any(other.parent == target.name for other in config.targets)):
        return True
    seen = {ids for ids in map(_server_ids, answers) if ids} | {_server_ids(read)}
    sources = [source for source, _ in frozenset().union(*seen)]
    # One server keeps one name per source, and every reply that names a server shares a name with the others and
    # with the reading: once replies name servers, a reading that names none may describe any of them.
    return len(sources) > len(set(sources)) or any(
        {name for _, name in one}.isdisjoint(name for _, name in other) for one, other in combinations(seen, 2))


def _other_models(target, runtime, answers, read) -> list[str]:
    """Models named by responses that are neither the requested one nor the one whose placement was read."""
    known = {target.model, *read.get("model", ())}
    names = set().union(*(named.get("model", ()) for named in answers)) - known
    return sorted(name for name in names if not (runtime == "ollama" and _same_ollama_model(name, target.model)))


def evaluate_placement(config, target, observation: dict, records, read: dict) -> CheckResult:
    """The verdict on ``deployment.expected_placement``, from the target's one placement reading.

    ``read`` holds the model and server names behind that reading, as ``RequestRecord._named`` does for a reply.
    """
    expected = target.deployment.expected_placement
    deployment = observation.get("deployment") or {}
    end = (observation.get("deployment_history") or [{}])[-1]
    record = deployment.get("model_placement") or unknown_placement(target, "Placement was not read for this target.")
    observed = record.get("placement")
    loaded = _normalized(record.get("digest"))
    declared = _normalized(deployment.get("fields", {}).get("model.digest", {}).get("configured", {}).get("value"))
    later_fact = _runtime_fact(end, "model.digest")
    later = _normalized(later_fact.get("value")) if _collected_after(later_fact, record) else ""
    # The end reading names a server restarted during the run; a run out of time never takes it.
    version = (_runtime_fact(end, "runtime.version") or _runtime_fact(deployment, "runtime.version")).get("value")

    answers = [r._named for r in records if r.target == target.name]
    others = _other_models(target, record.get("runtime"), answers, read)
    cause = why = None
    if record.get("state") != "observed":
        cause, why = "not_observed", record.get("reason")
    elif _several_servers(config, target, answers, read):
        cause, why = "replicas_unresolved", ("the placement reading cannot be tied to the server that answered. "
                                             "Test each server as its own target.")
    elif others:
        cause, why = "identity_mismatch", "responses named a different model than the one whose placement was read."
    elif loaded and declared and not _same_digest(declared, loaded):
        cause, why = "identity_mismatch", "the loaded model's digest differs from the declared one."
    elif loaded and later and later != loaded:
        cause, why = "identity_mismatch", "the model was replaced after placement was read."
    elif record.get("share_basis") == "weights" and expected == "gpu" and observed == "mixed":
        cause, why = "split_not_conclusive", ("llama.cpp keeps some weights in host memory even with every layer on "
                                              "the GPU. Use partial for this runtime.")
    elif (record.get("share_basis") == "weights" and expected == "cpu" and observed == "cpu"
          and any(row["location"] == "gpu" and row["bytes"] for row in record.get("memory") or [])):
        cause, why = "split_not_conclusive", ("llama.cpp keeps the weights in host memory but also allocated GPU "
                                              "memory for this model.")

    wanted = f"Expected {EXPECTED[expected]}"
    if cause:
        status, summary = "inconclusive", f"{wanted}; not verified: {why}"
        reasons = [rc.reason("placement_unverified", expected=expected, cause=cause)]
    elif observed in ACCEPTED[expected]:
        status, summary, reasons = "pass", f"{wanted}; the runtime reported {OBSERVED[observed]}.", []
    else:
        status, summary = "fail", (f"{wanted}; the runtime reported {OBSERVED[observed]}. "
                                   "This shows a mismatch, not its cause.")
        reasons = [rc.reason("placement_mismatch", expected=expected, observed=observed)]

    requested, model = record.get("requested_model"), record.get("model")
    name = f"{model} (requested {requested})" if model and model != requested else requested
    memory = placement_memory(record)
    detail = [
        f"Expected: {EXPECTED[expected]}",
        f"Observed: {placement_text({**record, 'source': None, 'collected_at': None})}",
        f"Model: {name}, " + (f"digest {record['digest']}" if loaded else "digest not reported"),
        *([f"Model named in responses: {', '.join(repr(sanitize(other)[:256]) for other in others[:8])}"] if others else []),
        *([f"Declared digest: {declared}"] if declared else []),
        *([f"Digest after the reading: {later}"] if later and later != loaded else []),
        f"Runtime: {record.get('runtime')}, " + (f"version {version}" if version else "version not reported"),
        *([f"Source: {titled(record['source'], _placement_time(record.get('collected_at')))}"]
          if record.get("source") else []),
        *([f"Memory: {memory}"] if memory else []),
        f"Scope: {record.get('scope')}",
    ]
    facts = {"expected": expected, "observed": observed, "runtime_version": version,
             **{key: record.get(key) for key in
                ("gpu_share", "share_basis", "model", "digest", "runtime", "source", "collected_at")}}
    return CheckResult(id=states.CHECK_ID_PLACEMENT, target=target.name, title="Expected placement", status=status,
                       summary=summary, detail="\n".join(detail), reasons=reasons,
                       metrics={key: value for key, value in facts.items() if value is not None})
