"""Compare the speculative decoding requested at launch with what the server's metrics show."""

from .launch_settings import LAUNCH_FIELD, SETTING_FIELDS, SPECULATIVE_METHODS, requested_speculation
from .telemetry import OPTIONAL_SPEC_DECODE, _families_truncated, _fresh_families, _whole_counters, derive_server_metrics

SCOPE_NOTE = "Server-wide; attribution to the selected request window is not established."
NOT_COMPARED = "Speculative decoding could not be compared with the launch request."
SHARED_TRAFFIC = "Server-wide metrics can include other traffic."
RECORD_REQUEST = ('targets[].deployment.extension.requested_speculative_config: '
                  '{"method": "eagle3", "num_speculative_tokens": 3}')
_FAMILIES = {family for family, _, _ in OPTIONAL_SPEC_DECODE.values()}
_DRAFTS, _SGLANG = "spec_decode_drafts", "spec_decode_sglang_acceptance_length"
# The sources read again during a run: where their facts are kept, and the name recorded when they answer.
_REREAD = {"configured": "local metadata file", "reported": "configured-collector"}


def _text(value, digits=2):
    text = f"{value:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _tokens(value):
    return f"{_text(value)} token{'' if _text(value) == '1' else 's'}"


def _result(reason, *, value=None, cause=None, action=None, detail=None, state=None, samples=0, eligible=0,
            unit="metrics scrapes", note=SCOPE_NOTE, partial=False, coverage=None, summary=True):
    if value is not None:
        reason = f"{reason} {SHARED_TRAFFIC}"
    text = reason if value is not None else " ".join(
        filter(None, (NOT_COMPARED, reason, action and f"Next: {action}")))
    return {"value": value, "state": state or ("measured" if value is not None else "insufficient_evidence"),
            "cause": cause, "reason": reason, "action": action, "detail": detail,
            "sample_count": samples, "eligible_count": eligible, "sample_unit": unit,
            "display_note": note, "partial": partial, "coverage": coverage, "summary": text if summary else None}


def _activity_changed(snapshots):
    """Whether any speculative counter moved between fresh scrapes, including outside the usable intervals."""
    seen = {}
    for snap in snapshots:
        fresh = {(sample["family"], str(sorted(sample.get("labels", {}).items()))): sample.get("value")
                 for sample in snap.get("samples", []) if sample.get("family") in _FAMILIES and not sample.get("stale")}
        # An engine that first appears after the others started from zero.
        if seen and any(seen.get(series, 0) != value for series, value in fresh.items()):
            return True
        seen.update(fresh)
    return False


def _proposals(request, derived):
    """The observed proposal length and acceptance rate as a value and its sentences."""
    asked, ngram = request["num_speculative_tokens"], request["method"] == "ngram"
    length = derived["spec_decode_proposal_length"]["value"]
    acceptance = derived["spec_decode_acceptance_ratio"]["value"]
    matches = _text(length) == _text(asked)
    differs = length - asked >= .5 or (not ngram and asked - length >= .5)
    text = f"The server proposed {_tokens(length)} per draft on average"
    text += (", which matches the request." if matches else ", which does not match the request." if differs else ".")
    if length < asked and not matches:
        text += (" A short n-gram match, structured output and token limits can shorten proposals." if ngram
                 else " Structured output and token limits can shorten proposals.")
    if acceptance is not None:
        text += (f" It accepted {_text(100 * acceptance, 1)}% of proposed tokens."
                 " A low acceptance rate limits any speed-up.")
    return "Proposal length differs" if differs else "Active", text


def _request_varies(request, snapshots):
    """Whether a source changed what it records about speculation between its answers, or all answers together differ."""
    fields = (SETTING_FIELDS["--speculative-config"], LAUNCH_FIELD)
    for source, name in _REREAD.items():
        answered = [snap for snap in snapshots
                    if {"status": "available", "source": name} in snap.get("discovery", [])]
        for field in fields:
            said = [requested_speculation({"fields": {field: {source: snap["fields"].get(field, {}).get(source)}}})
                    for snap in answered]
            if any(one != said[0] for one in said):
                return True
    together = {field: {(index, source): fact for index, snap in enumerate(snapshots)
                        for source, fact in snap["fields"].get(field, {}).items()} for field in fields}
    return requested_speculation({"fields": together})[0] != request


def observe_speculation(observation, derived=None):
    """Judge one target's recorded request against its saved telemetry, without inferring a cause."""
    request, unreadable = requested_speculation(observation.get("deployment"))
    if request is None:
        return _result(
            "A speculative-decoding option is recorded for this server, but it has no single readable value, so the request is unknown. "
            f"Giraffe reads the methods {', '.join(sorted(SPECULATIVE_METHODS))}."
            if unreadable else "No readable speculative-decoding request is recorded for this server.",
            state="not_collected", cause="not_configured", summary=unreadable,
            action=f"{'Record' if unreadable else 'If speculation is on, record'} the request as {RECORD_REQUEST}")
    if _request_varies(request, [observation["deployment"], *observation.get("deployment_history", [])]):
        return _result("The recorded speculative-decoding request changed during the run or differs between sources, so Giraffe "
                       "cannot tell which request the metrics describe.", cause="data_missing",
                       action="Rerun with unchanged launch settings, and keep the speculative request in the metadata file and "
                              "collector the same throughout the run.")
    telemetry = observation.get("serving_telemetry") or {}
    snapshots = telemetry.get("snapshots", [])
    derived = derived or telemetry.get("derived") or {}
    if not {_DRAFTS, _SGLANG, "spec_decode_proposal_length", "spec_decode_acceptance_ratio"} <= derived.keys():
        derived = {**derive_server_metrics(telemetry), **derived}
    drafts, gauge = derived[_DRAFTS], derived[_SGLANG]
    setup = f"{request['method']}, {_tokens(request['num_speculative_tokens'])} per draft"
    requested = f"Speculative decoding was requested at launch ({setup}), but the server"

    # Without a note, the caller words the interval coverage exactly as on the other counter rows.
    intervals = dict(samples=drafts["sample_count"], eligible=drafts["eligible_count"], unit="telemetry intervals",
                     note=None, partial=bool(drafts["details"].get("partial_coverage")))
    latest = dict(eligible=min(1, len(snapshots)), note=f"Latest metrics scrape · {SCOPE_NOTE}")

    if drafts["value"] is not None:
        if any(sample.get("inexact_labels") for snap in snapshots for sample in snap.get("samples", [])):
            return _result("Labels on the server's counters were redacted or could not be read exactly, so Giraffe cannot tell "
                           "whether the counters describe the same engine.", cause="data_missing",
                           action="Rerun with a served model name that does not look like a secret, and without labels such as env on these counters.")
        if drafts["value"]:
            value, text = _proposals(request, derived)
            return _result(f"Requested at launch: {setup}. {text}", value=value, **intervals)
        if _activity_changed(snapshots):
            return _result("No drafts were counted in the usable intervals, but speculative counters changed outside them, "
                           "so Giraffe cannot tell whether speculation was idle.", cause="data_missing",
                           action="Rerun with uninterrupted metrics collection and no server restart.", **intervals)
        generated = drafts["details"].get("generated_tokens")
        if not generated:
            # This result rests on the token intervals. Derivations saved without their coverage prove none.
            coverage = drafts["details"].get("generation_coverage") or {
                "observed_intervals": 0, "excluded_intervals": drafts["eligible_count"], "partial_coverage": True}
            intervals.update(samples=coverage["observed_intervals"], partial=coverage["partial_coverage"], coverage=coverage)
            return _result("No drafts were counted, but Giraffe has no usable record of the same engines generating tokens in "
                           "the same intervals, so it cannot tell whether speculation was idle.", cause="data_missing",
                           action="Rerun with traffic, uninterrupted metrics collection and no server restart.", **intervals)
        return _result(f"{requested} proposed no drafts while it generated {_tokens(generated)}.",
                       value="No drafts proposed", **intervals)

    if gauge["value"] is not None:
        lengths = [series["acceptance_length"] for series in gauge["details"]["series"]]
        if not any(lengths):
            return _result("SGLang reported an acceptance length of zero, which does not distinguish speculation that is off "
                           "from speculation that has not reported yet.", cause="data_missing",
                           action="Rerun with longer answers so SGLang reports during metrics collection.", samples=1, **latest)
        return _result(f"Requested at launch: {setup}. SGLang reported an acceptance length of "
                       f"{'up to ' if len(lengths) > 1 else ''}{_tokens(max(lengths))} per forward pass, including the bonus token. "
                       "This latest value may predate this run.", value="Activity reported", samples=1, **latest)

    # vLLM creates these counters at startup only when speculation is configured, so their absence beside the engine's
    # own token counter is evidence. A router can publish running requests without any engine counters.
    tokens = ["generated_tokens"]
    readable = sum(snap.get("profile") == "vllm-v1" and bool(_fresh_families(snap, tokens))
                   and _whole_counters([snap], tokens) for snap in snapshots)
    if readable and not any(
            _families_truncated(snap, _FAMILIES) or _FAMILIES.intersection(snap.get("invalid_families", []))
            or any(sample.get("family") in _FAMILIES for sample in snap.get("samples", [])) for snap in snapshots):
        return _result(f"{requested} reported no speculative activity.", value="No activity reported",
                       samples=readable, eligible=len(snapshots), partial=readable < len(snapshots),
                       note=f"{readable} / {len(snapshots)} metrics scrapes · {SCOPE_NOTE}")

    sglang = any(snap.get("profile") == "sglang" for snap in snapshots)
    row, counts = (gauge, latest) if sglang else (drafts, intervals)
    return _result(row["reason"], cause=row["cause"], action=row["action"], detail=row["detail"], state=row["state"],
                   **counts)
