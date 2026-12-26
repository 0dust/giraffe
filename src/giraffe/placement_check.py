"""Compare the observed model placement with the placement a target declares."""

from __future__ import annotations

import re
from datetime import datetime

from . import reason_codes as rc, states
from .deployment import SERVER_ID_HEADERS, _same_ollama_model, sanitize, unknown_placement
from .models import PLACEMENT_TITLE, CheckResult
from .summary_text import _placement_time, placement_memory, placement_text, titled

EXPECTED = {"gpu": "full GPU placement", "partial": "at least partial GPU placement", "cpu": "CPU-only placement"}
OBSERVED = {"gpu": "full GPU", "mixed": "a CPU/GPU split", "cpu": "CPU"}
ACCEPTED = {"gpu": {"gpu"}, "partial": {"gpu", "mixed"}, "cpu": {"cpu"}}


def _normalized(digest) -> str:
    """Comparable digest text; blank means not declared or not reported."""
    return "" if digest is None else str(digest).strip().lower().removeprefix("sha256:")


def _same_digest(declared: str, loaded: str) -> bool:
    return declared == loaded or (re.fullmatch(r"[0-9a-f]{12,}", declared) is not None and loaded.startswith(declared))


def _collected_after(fact: dict, record: dict) -> bool:
    try:
        return datetime.fromisoformat(fact["collected_at"]) > datetime.fromisoformat(record["collected_at"])
    except (KeyError, TypeError, ValueError):
        return False


def _server_ids(named: dict) -> set:
    return {(source, name) for source in SERVER_ID_HEADERS for name in named.get(source, ())}


def _another_server(config, target, records, read) -> bool:
    """Whether some reply may come from a server other than the one behind the reading.

    Every reply must carry exactly the server IDs of the reading, none included: an ID on one side alone, such as a
    worker's beside a shared proxy's, leaves the other side's server open. Only an error without IDs is passed over,
    because a proxy can write that itself. ``backend_id``, which a response body can also set, is shown as the
    server that answered: no reading can confirm it, but two of them mean two servers.
    """
    if (target.route == "gateway" or target.gateway is not None
            or any(other.parent == target.name for other in config.targets)
            or len({record.backend_id for record in records if record.backend_id}) > 1):
        return True
    expected = _server_ids(read)
    return any(ids != expected and (ids or record.http_status is not None and record.http_status < 300)
               for record in records for ids in [_server_ids(record._named)])


def _other_models(target, runtime, replies, read) -> list[str]:
    """Models named by responses that are neither the requested one nor the one whose placement was read."""
    known = {target.model, *read.get("model", ())}
    names = set().union(*(reply._named.get("model", ()) for reply in replies)) - known
    return sorted(name for name in names if not (runtime == "ollama" and _same_ollama_model(name, target.model)))


def evaluate_placement(config, target, observation: dict, records, read: dict, runtime_facts) -> CheckResult:
    """The verdict on ``deployment.expected_placement``, from the target's one placement reading.

    ``read`` holds the model and server names behind that reading, as ``RequestRecord._named`` does for a reply.
    ``runtime_facts`` are the versions and loaded digests the runtime reported, oldest first; see
    ``deployment.snapshot``.
    """
    expected = target.deployment.expected_placement
    deployment = observation.get("deployment") or {}
    record = deployment.get("model_placement") or unknown_placement(target, "Placement was not read for this target.")
    observed = record.get("placement")
    loaded = _normalized(record.get("digest"))
    declared = _normalized(deployment.get("fields", {}).get("model.digest", {}).get("configured", {}).get("value"))
    # Another server's version or digest says nothing about this one. The last value counts: the server can restart
    # or replace the model during the run, and a run out of time never takes the end reading.
    own = [fact for fact in runtime_facts if _server_ids(fact["named"]) == _server_ids(read)]
    version = next((fact["value"] for fact in reversed(own) if fact["path"] == "runtime.version"), None)
    later = next((fact["value"] for fact in reversed(own)
                  if fact["path"] == "model.digest" and _collected_after(fact, record)), [])
    # Any other digest means the tag moved: Ollama can keep the replaced model loaded beside the new one.
    replaced = sorted({_normalized(digest) for digest in later} - {loaded, ""}) if loaded else []

    replies = [r for r in records if r.target == target.name]
    others = _other_models(target, record.get("runtime"), replies, read)
    cause = why = None
    if record.get("state") != "observed":
        cause, why = "not_observed", record.get("reason")
    elif _another_server(config, target, replies, read):
        cause, why = "replicas_unresolved", ("the placement reading cannot be tied to the server that answered. "
                                             "Test each server as its own target.")
    elif others:
        cause, why = "identity_mismatch", "responses named a different model than the one whose placement was read."
    elif loaded and declared and not _same_digest(declared, loaded):
        cause, why = "identity_mismatch", "the loaded model's digest differs from the declared one."
    elif replaced:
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
        *([f"Digest after the reading: {', '.join(replaced)}"] if replaced else []),
        f"Runtime: {record.get('runtime')}, " + (f"version {version}" if version else "version not reported"),
        *([f"Source: {titled(record['source'], _placement_time(record.get('collected_at')))}"]
          if record.get("source") else []),
        *([f"Memory: {memory}"] if memory else []),
        f"Scope: {record.get('scope')}",
    ]
    facts = {"expected": expected, "observed": observed, "runtime_version": version,
             **{key: record.get(key) for key in
                ("gpu_share", "share_basis", "model", "digest", "runtime", "source", "collected_at")}}
    return CheckResult(id=states.CHECK_ID_PLACEMENT, target=target.name, title=PLACEMENT_TITLE, status=status,
                       summary=summary, detail="\n".join(detail), reasons=reasons,
                       metrics={key: value for key, value in facts.items() if value is not None})
