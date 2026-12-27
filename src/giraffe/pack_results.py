"""Display the request schedules used for answer correctness without changing recorded evidence."""

from copy import deepcopy

SERIAL_PASS = "One request at a time"
CONCURRENT_PASS = "Concurrent requests"
SERIAL_REPEAT = "One request at a time (repeat)"
LOAD_PASS = "Load test traffic"
CACHE_NOTE = "Repeated, warmed workload: repeated requests may benefit from caching."


def repeat_pass_label(concurrency: int | None) -> str:
    if concurrency is None:
        return "Repeat requests"
    return SERIAL_REPEAT if concurrency == 1 else CONCURRENT_PASS


def pack_schedule_note(repeat):
    return (f"Request-pack correctness checks each case {SERIAL_PASS.lower()}, then scores "
            f"the second pass ({repeat.lower()}). Global samples does not select the case count.")


def describe_pack_passes(pack, records, *, use_load, concurrency):
    """Label the two passes from the schedule and attach only traffic recorded for each case."""
    from .load_test import point_traffic_label

    pack["repeat_label"] = LOAD_PASS if use_load else repeat_pass_label(concurrency)
    if not use_load:
        return
    traffic = {}
    for record in records:
        point = record.load_point or {}
        if not point or record.not_dispatched or record.sent is False or not isinstance(point.get("pattern"), str):
            continue
        label = point_traffic_label(point)
        traffic.setdefault(record.fixture_id, {})[label] = None
    for case in pack["cases"]:
        case["load_traffic"] = list(traffic.get(f"pack:{case['case_id']}", ()))


def pack_overlap_missing(pack):
    return any(
        row.get("status") == "inconclusive" and row.get("concurrency_reason") and
        isinstance(row.get("scored"), int) and row["scored"] > 0 and row["scored"] == row.get("attempted")
        for case in pack.get("cases", []) if isinstance(row := case.get("loaded"), dict)
    )


def pack_error_sentence(pack):
    """The error count, or nothing. Reports saved before the count was recorded have no key."""
    errors = pack.get("errors", 0)
    return f" {errors} {'error' if errors == 1 else 'errors'}, not counted as wrong answers." if errors else ""


def pack_verdict_text(pack, outcome):
    """The verdict, with the error count second so that short views show it."""
    repeat, errors = pack["repeat_label"], pack_error_sentence(pack)
    if outcome == "control_fail":
        return f"{SERIAL_PASS}: request-pack answers failed.{errors} See {repeat.lower()} for the second pass."
    if outcome == "control_incomplete":
        return f"{SERIAL_PASS}: request-pack coverage is incomplete or includes unscored cases.{errors}"
    if outcome == "repeat_fail":
        return f"{repeat}: answers failed the per-case correctness limit.{errors}"
    if outcome == "repeat_incomplete":
        if pack_overlap_missing(pack):
            return f"{repeat}: some scored cases lack evidence of overlapping responses.{errors}"
        return f"{repeat}: some cases lack complete scored evidence.{errors}"
    if outcome == "pass":
        return f"Every request-pack case passed both checks: {SERIAL_PASS.lower()} and {repeat.lower()}.{errors}"
    raise ValueError(f"Unknown request-pack verdict: {outcome}")


def observed_pack_traffic(pack):
    labels = dict.fromkeys(label for case in pack["cases"] for label in case.get("load_traffic", ()))
    return f" Recorded Load test traffic: {', '.join(labels)}." if labels else ""


def _refresh_condition_row(row, repeat):
    if not isinstance(row, dict) or not isinstance(condition := row.get("condition"), dict):
        return row
    if condition.get("id") == "pack_control":
        old, new = "Quiet baseline", SERIAL_PASS
    elif condition.get("id") == "pack_loaded":
        old, new = "Your questions under load", repeat
    else:
        return row
    if condition.get("label") != old:
        return row
    return {**row, "condition": {**condition, "label": new},
            **({"name": new} if row.get("name") == old else {})}


def refresh_saved_pack_labels(report):
    """Refresh generated prose from current-schema reports written before pass labels."""
    config = report.manifest.get("config")
    checks = config.get("checks") if isinstance(config, dict) else None
    for index, check in enumerate(report.checks):
        pack = check.metrics.get("request_pack")
        if check.id != "correctness" or not isinstance(pack, dict):
            continue
        cases = pack.get("cases")
        if not isinstance(cases, list) or not all(isinstance(c, dict) and isinstance(c.get("case_id"), str) for c in cases):
            continue
        had_labels = "repeat_label" in pack
        if had_labels and pack["repeat_label"] != LOAD_PASS:
            continue
        if had_labels and not all(isinstance(c.get("load_traffic", []), list)
                                  and all(isinstance(label, str) for label in c.get("load_traffic", []))
                                  for c in cases):
            continue
        old_traffic = observed_pack_traffic(pack) if had_labels else ""
        pack = deepcopy(pack)
        check = check.model_copy(update={"metrics": {**check.metrics, "request_pack": pack}})
        report.checks[index] = check
        records = [r for r in report.requests if r.target == check.target]
        use_load = (pack.get("repeat_label") == LOAD_PASS
                    or isinstance(checks, list) and "load" in checks
                    or any(r.load_point for r in records) or any(c.get("stages") for c in cases))
        concurrency = next((c["loaded"]["configured_concurrency"] for c in cases
                            if isinstance(c.get("loaded"), dict) and type(c["loaded"].get("configured_concurrency")) is int
                            and c["loaded"]["configured_concurrency"] > 0), None)
        describe_pack_passes(pack, records, use_load=use_load, concurrency=concurrency)
        repeat = pack["repeat_label"]
        if had_labels:
            attempts, interference_cases = {}, set()
            for record in records:
                if record.load_point or record.scenario == "pack_loaded":
                    fixture_id = record.fixture_id
                    attempts[fixture_id] = attempts.get(fixture_id, 0) + 1
                    if (record.load_point or {}).get("pattern") == "interference":
                        interference_cases.add(fixture_id)
            for original_case, refreshed_case in zip(cases, pack["cases"], strict=True):
                fixture_id = f"pack:{original_case['case_id']}"
                loaded = original_case.get("loaded")
                attempted = loaded.get("attempted") if isinstance(loaded, dict) else None
                # Sparse snapshots cannot reconstruct a case's recorded traffic.
                # Only replace existing labels when all its attempts are retained.
                if (type(attempted) is not int or attempted != attempts.get(fixture_id, 0)
                        or fixture_id not in interference_cases):
                    if "load_traffic" in original_case:
                        refreshed_case["load_traffic"] = original_case["load_traffic"]
                    else:
                        refreshed_case.pop("load_traffic", None)
            # Refresh only the traffic suffix attached to known generated verdicts.
            # Operator-authored prose and the recorded requests remain untouched.
            for field in ("summary", "finding_summary"):
                original = getattr(check, field)
                for outcome in ("control_fail", "control_incomplete", "repeat_fail", "repeat_incomplete", "pass"):
                    prefix = pack_verdict_text(pack, outcome) + old_traffic
                    if old_traffic and original and original.startswith(prefix):
                        setattr(check, field, pack_verdict_text(pack, outcome) + observed_pack_traffic(pack)
                                + original[len(prefix):])
                        break
            continue
        if pack.get("workload_note") == "Repeated, warmed workload; quiet controls and traffic repeat requests and may benefit caches.":
            pack["workload_note"] = CACHE_NOTE
        warnings = {
            "Repeated, warmed workload: quiet controls and traffic repeat the same requests and may benefit caches.": CACHE_NOTE,
            "Request-pack correctness covers every case; global samples does not select case count. "
            "With Load test, the selected traffic supplies the loaded pass. Otherwise one quiet pass and a concurrent pass of at least default concurrency run. "
            "Legacy request previews omit this extra concurrent pass.": pack_schedule_note(repeat),
        }
        report.warnings = [warnings.get(warning, warning) for warning in report.warnings]
        phrases = {
            "Every request-pack case passed quiet and loaded scoring.": "pass",
            "Every request-pack case passed quiet and serial scoring.": "pass",
            "Quiet request-pack checks failed; loaded-stage outcomes are reported separately.": "control_fail",
            "Quiet request-pack coverage is incomplete or includes unscored cases.": "control_incomplete",
            "Loaded request-pack answers failed the per-case correctness limit.": "repeat_fail",
            "Request-pack cases lack complete scored concurrent evidence.": "repeat_incomplete",
        }
        for field in ("summary", "finding_summary"):
            original = getattr(check, field)
            if original:
                first, stop, rest = original.partition(". ")
                phrase = first + "." if stop else first
                if phrase in phrases:
                    text = pack_verdict_text(pack, phrases[phrase]) + observed_pack_traffic(pack)
                    original = text + (" " + rest if stop else "")
                if field == "summary":
                    original = original.replace(
                        ". To conclude, finish quiet and loaded scoring for every request-pack case and inspect any AI judge errors or unfinished answers;",
                        ". To conclude, finish scoring both passes for every request-pack case and inspect any AI judge errors or unfinished answers;",
                    ).replace(
                        ". To conclude, configure an answer scorer for each unscored request-pack case, then complete its quiet and loaded passes;",
                        ". To conclude, configure an answer scorer for each unscored request-pack case, then complete both passes;",
                    )
                setattr(check, field, original)

        targets = report.observations.get("targets")
        target = targets.get(check.target) if isinstance(targets, dict) else None
        observed = target.get("conditions") if isinstance(target, dict) else None
        report.conditions = [_refresh_condition_row(row, repeat) if row.get("target") == check.target else row
                             for row in report.conditions]
        if isinstance(observed, list):
            target = {**target, "conditions": [_refresh_condition_row(row, repeat) for row in observed]}
            report.observations = {**report.observations, "targets": {**targets, check.target: target}}
