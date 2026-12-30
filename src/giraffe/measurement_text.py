"""Text views of standalone measurements, saved-run reassessments and paired load measurements."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone

from .launch_settings import setting_change_text
from .models import SHAPES, load_shape_label
from .performance import SPEC_DECODE_ROWS


def _value(value: object) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def idle_unload_lines(result: dict) -> list[str]:
    def timestamp(ms: int | None) -> str:
        if ms is None:
            return "unknown"
        return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(timespec="milliseconds")

    elapsed = result["elapsed_seconds"]
    lines = [
        f"{result['outcome'].upper()} {result['model']!a} - {result['reason']}",
        f"Source: {result['source']}",
        f"Idle start: {timestamp(result['idle_since_ms'])}",
        f"Timeout: {result['idle_timeout']}s   Window: {result['observe_for']}s",
        f"Elapsed: {str(elapsed) + 's' if elapsed is not None else 'unknown'}",
        f"Unloaded at: {timestamp(result['unloaded_at_ms'])}",
    ]
    if result["min_release_bytes"] is not None:
        released = result["released_bytes"]
        lines.append(f"Process GPU release (bytes): {released if released is not None else 'unknown'}"
                     f"   Minimum: {result['min_release_bytes']}")
    return lines


def reply_plan_lines(plan: dict) -> list[str]:
    return [
        "Fixed reply preview. No traffic was sent.",
        "Target order: " + " then ".join(plan["target_order"]),
        f"Up to {plan['planned_total']} requests total, {plan['repeats']} replays per target.",
        f"Request timeout: {plan['request_timeout_seconds']:g} seconds.",
    ]


def reply_score_lines(report: dict) -> list[str]:
    def display(value, spec=""):
        return "unavailable" if value is None else format(value, spec)

    lines = [f"Fixed reply score drift ({report['status']})", report["method"]]
    for name in ("baseline", "candidate", "between"):
        if name not in report:
            continue
        section = report[name]
        if name == "between":
            lines.append("Between targets (mean shift = candidate minus baseline)")
        else:
            label = f"Within {name} {section['model']!a}"
            if section["adapter"]:
                label += f" (declared adapter {section['adapter']!a})"
            lines.append(f"{label}, {section['completed_replays']}/{report['repeats']} replays")
        lines.append(f"  {section['status']}, {section['comparable_positions']} comparable positions, "
                     f"{display(section['missing_positions'])} missing, "
                     f"maximum absolute difference {display(section['max_absolute_delta'], '.12g')}")
        if section["reason"]:
            lines.append(f"  {section['reason']}")
        for p in section["positions"]:
            detail = (f"mean shift {display(p['mean_shift'], '.12g')}" if name == "between"
                      else "log probabilities " + ", ".join(map(display, p["scores"])))
            lines.append(f"  [{p['position']}] token {p['token_id']}  {detail}  "
                         f"absolute difference {display(p['absolute_delta'], '.12g')}")
    return lines


def _correctness_measurements(side: dict) -> dict:
    scored, completed = side["scored"], side["completed"]
    return {**side, "accuracy": side["correct"] / scored if scored else None,
            "coverage": f"{scored}/{completed}" if completed else None}


def recheck_lines(result: dict) -> list[str]:
    original, revised = result["original"], result["revised"]
    if result.get("check_id") == "correctness":
        check = "Answer correctness"
        original, revised = _correctness_measurements(original), _correctness_measurements(revised)
        fields = (
            ("min_correctness", "Minimum accuracy"), ("accuracy", "Measured accuracy"),
            ("attempted", "Attempted"), ("completed", "Completed"), ("scored", "Scored"),
            ("correct", "Correct"), ("coverage", "Scored / completed"), ("status", "Verdict"),
        )
    else:
        check = "First answer"
        fields = (
            ("limit_ms", "Limit (ms)"), ("p95_ms", "Measured p95 (ms)"),
            ("eligible_count", "Eligible samples"), ("status", "Verdict"),
        )
    lines = [
        f"{check} for {result['target']} (run {result['run_id']})",
        f"{'':25}  {'Original':>20}  {'Revised':>20}",
    ]
    for key, label in fields:
        left, right = original[key], revised[key]
        lines.append(f"{label:25}  {str(left) if left is not None else 'unavailable':>20}  "
                     f"{str(right) if right is not None else 'unavailable':>20}")
    lines.append(f"Original reason: {_value(original['reason'])}")
    lines.append(f"Revised reason:  {_value(revised['reason'])}")
    if caveat := result.get("caveat"):
        lines.append(f"Caveat: {caveat}")
    return lines


def _fields(values: dict, names: tuple[tuple[str, str], ...]) -> str:
    return ", ".join(f"{label} {_value(values.get(key))}" for key, label in names)


def _delta(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:+.6g}"


def _generation_heading(observation: dict, heading: str = "Generation pace (tokens/s)") -> str:
    count = observation["generation"]["count"]
    reasons = []
    if count != observation["counts"]["valid"]:
        reasons.append("missing samples")
    if observation["timing"]["generation_status"] == "client_delayed":
        reasons.append("client scheduling delay")
    elif observation["timing"]["generation_status"] != "qualified":
        reasons.append("timing evidence unavailable")
    if not observation["coverage"]["request_records_complete"]:
        reasons.append("incomplete request records")
    if reasons:
        heading += " (" + ("raw only, " if count else "") + ", ".join(reasons) + ")"
    return heading


def _side_lines(label: str, side: dict) -> Iterator[str]:
    yield f"  {label} report: {side['path']} (run {_value(side['run_id'])})"
    yield f"    Run acceptance: {_value(side['acceptance'])}"
    observation = side["observation"]
    if observation is None:
        return
    acceptance = f"    Load acceptance: {_value(observation.get('status'))}"
    if reason := observation.get("reason"):
        acceptance += f". {reason}"
    yield acceptance
    delivery = observation["delivery"]
    reason = delivery.get("reason")
    yield f"    Delivery: {delivery['state']}" + (f" ({reason})" if reason else "")
    yield "    Requests: " + _fields(observation["counts"], tuple(
        (key, key) for key in ("scheduled", "dispatched", "sent", "completed", "valid", "scored", "correct", "recorded")
    ))
    yield "    Window: " + _fields(observation["window"], (
        ("sending_seconds", "sending seconds"), ("drain_seconds", "drain seconds"),
        ("observation_seconds", "observation seconds"), ("completed_during_drain", "completed during drain"),
    ))
    yield "    Total completed output tokens: " + _value(observation["lengths"]["total_output_tokens"])
    yield "    Rates: " + _fields(observation["rates"], (
        ("completed_requests_per_second", "completed requests/s"),
        ("aggregate_output_tokens_per_second", "output tokens/s"),
    ))
    goodput = observation["goodput"]
    qualification = goodput["state"].replace("_", " ")
    if (timely := goodput.get("timely_correct")) is not None:
        qualification += f", {timely} correct answers met the limits"
    reason = goodput.get("reason")
    yield f"    Correct, timely answers/s: {_value(goodput['value'])} ({qualification})" + (
        f". {reason}" if reason else ""
    )
    yield "    Scoring: " + _fields(observation["coverage"], (
        ("score_fraction", "scored fraction"), ("correct_fraction", "correct fraction of scored"),
    ))
    yield "    Errors: " + _fields(observation["outcomes"], (
        ("errors", "errors"), ("evaluated", "evaluated"), ("error_rate", "error rate"),
    ))
    yield "    Timing: " + _fields(observation["timing"], (
        ("first_answer_p95_ms", "first answer p95 (ms)"), ("completion_p95_ms", "completion p95 (ms)"),
        ("clock", "clock"),
    ))
    coverage, valid = observation["coverage"], observation["counts"]["valid"]
    yield (f"    Known timing samples among valid responses: first answer {coverage['first_answer_known']}/{valid}, "
           f"completion {coverage['completion_known']}/{valid}.")
    for heading, distribution, total in (
        (_generation_heading(observation), observation["generation"], valid),
        ("Answer length (tokens)", observation["lengths"]["output_tokens"], observation["counts"]["completed"]),
    ):
        yield f"    {heading}: {distribution['count']}/{total} samples, " + _fields(distribution, (
            ("mean", "mean"), ("p50", "p50"), ("p95", "p95"),
        ))

    telemetry = side.get("serving_telemetry") or {}
    metrics = telemetry.get("metrics") or {}
    measured = [f"{name} {_value(row['value'])} {unit}" for key, name, unit in SPEC_DECODE_ROWS
                if (row := metrics.get(key)) and row.get("value") is not None]
    if measured:
        yield "    Speculation telemetry (server-wide): " + ", ".join(measured)
        if attribution := telemetry.get("attribution"):
            yield f"    {attribution}"


def _deployment_lines(diff: dict) -> Iterator[str]:
    launch = diff.get("launch_comparison") or {}
    changed = [row for row in diff.get("fields", []) if row["change"] != "no_observed_change"]
    if changed:
        yield "  Deployment fields: " + ", ".join(f"{row['field']} ({row['change']})" for row in changed)
    if continuity := diff.get("continuity"):
        yield "  Deployment continuity: " + _fields(continuity, (("baseline", "A"), ("current", "B")))
    if diff.get("confounded"):
        yield "  Additional deployment changes accompanied the intended change."
    for row in launch.get("settings", []):
        yield f"  Launch setting {setting_change_text(row)}"
    for warning in launch.get("warnings", []):
        yield f"  {warning}"
    if unknown := diff.get("unknown_fields"):
        yield f"  Unknown deployment fields: {len(unknown)} (listed in --json)."


def _difference_lines(deltas: dict, *, group: bool = False) -> Iterator[str]:
    rates = (
        ("correct_work_per_second", "correct, timely answers/s"),
        ("completed_requests_per_second", "completed requests/s"),
        ("aggregate_output_tokens_per_second", "output tokens/s"),
    )
    performance = (
        ("first_answer_p95_ms", "first answer p95 (ms)"),
        ("completion_p95_ms", "completion p95 (ms)"),
        ("generation_p50_tokens_per_second", "median generation pace (tokens/s)"),
        ("correct_fraction", "correct fraction"), ("error_rate", "error rate"),
    )

    def differences(fields):
        return ", ".join(f"{label} {_delta(deltas.get(key))}" for key, label in fields)

    if group:
        yield "      Rates: " + differences(rates)
        yield "      Performance: " + differences(performance)
        yield "      Other percentiles: " + differences((
            ("first_answer_p50_ms", "first answer p50 (ms)"),
            ("completion_p50_ms", "completion p50 (ms)"),
            ("generation_p95_tokens_per_second", "generation p95 (tokens/s)"),
        ))
    else:
        yield "  Observed rate differences (B minus A): " + differences(rates)
        yield "  Other performance differences (positive favors B): " + differences(performance)


def _group_lines(pair: dict) -> Iterator[str]:
    sides = {side: {group["shape"]: group for group in pair[side]["observation"]["groups"]}
             for side in ("a", "b")}
    for shape, deltas in pair["group_deltas"].items():
        yield f"    {load_shape_label(shape) if shape in SHAPES else shape}"
        for side, groups in sides.items():
            group = groups[shape]
            counts = group["counts"]
            goodput = group["goodput"]["state"].replace("_", " ")
            samples = f"{group['generation']['count']}/{counts['valid']} generation samples"
            yield (f"      {side.upper()}: {counts['valid']} valid, {counts['scored']} scored, goodput {goodput}, "
                   f"{_generation_heading(group, samples)}")
        yield from _difference_lines(deltas, group=True)


def experiment_lines(result: dict) -> list[str]:
    summary = result["summary"]
    lines = [
        f"Load point {result['point_id']} for {result['target']}",
        f"Pairs: {summary['attempted']} attempted, {summary['matched']} matched, {summary['invalid']} invalid",
        "Positive performance differences favor B.",
        result["interpretation"],
    ]
    for order, counts in summary["orders"].items():
        lines.append(f"  {order}: {counts['matched']}/{counts['attempted']} matched")
    for index, pair in enumerate(result["pairs"], start=1):
        order = "A then B" if pair["order"] == "AB" else "B then A"
        lines.extend(("", f"Pair {index} ({order}): {pair['status']}"))
        lines.extend(f"  {reason}" for reason in pair["reasons"])
        deltas = pair["deltas"]
        if deltas is not None:
            lines.extend(_difference_lines(deltas))
            if len(pair["group_deltas"]) > 1:
                lines.append(f"  Differences by Load group. {result['delta_direction']}")
                lines.extend(_group_lines(pair))
        lines.extend(f"  {warning}" for warning in pair.get("warnings", []))
        if pair.get("identity_changes"):
            lines.append("  Observed identity changes: " + ", ".join(pair["identity_changes"]))
        if pair.get("baseline"):
            baseline = pair["baseline"]
            lines.append(f"  Target baseline comparison: {_value(baseline.get('status'))}.")
            if point := baseline.get("point"):
                reason = point.get("reason")
                lines.append(f"  Selected Load point baseline comparison: {_value(point.get('status'))}."
                             + (f" {reason}" if reason else ""))
        if pair.get("deployment_differences"):
            lines.extend(_deployment_lines(pair["deployment_differences"]))
        lines.extend(_side_lines("A", pair["a"]))
        lines.extend(_side_lines("B", pair["b"]))
    if not summary["matched"]:
        lines.extend(("", "Comparative differences unavailable. Review the reasons for each pair."))
    return lines


_PAIR_OUTCOMES = {"ok": "answered", "timeout": "timed out", "budget_exhausted": "reached max_output_tokens before answering",
                  "warmup_failed": "skipped after a failed warm-up", "not_sent": "not sent",
                  "not_dispatched": "could not be prepared"}


def _pair_sides(report: dict) -> list[str]:
    return [f"{side.upper()}: {report[side]['target']} ({report[side]['model']})" for side in ("a", "b")]


def _count(value: int, singular: str, plural: str | None = None) -> str:
    return f"{value} {singular if value == 1 else plural or singular + 's'}"


def paired_plan_lines(plan: dict) -> list[str]:
    cases = plan["cases"]
    return [
        "Model comparison preview. No traffic was sent.", *_pair_sides(plan),
        f"{_count(plan['planned_total'], 'request')}: {_count(len(cases), 'case')} x {_count(plan['rounds'], 'round')} "
        "x 2 models, each with a warm-up request first.",
        "One request at a time. The model that goes first alternates by round and by case.",
        "Cases: " + ", ".join(cases),
        *(f"Warning: {warning}" for warning in plan["warnings"]),
    ]


def paired_model_lines(report: dict) -> list[str]:
    requests = report["requests"]
    lines = [
        f"Model comparison: {report['status']}", *_pair_sides(report),
        f"{_count(report['rounds'], 'round')} planned, {requests['sent']} of {requests['planned']} requests sent "
        "(half are warm-ups, never measured).",
        *report["reasons"], *(f"Warning: {warning}" for warning in report["warnings"]),
    ]
    for case in report["cases"]:
        wins = case["wins"]
        lines.extend(("", f"{case['case']}: {case['status']}"))
        if case["median_ratio"] is None:
            lines.append(f"  No complete pair in {_count(report['rounds'], 'round')}.")
        else:
            lines.append(f"  Median ratio {case['median_ratio']:.3g} over {_count(case['complete_pairs'], 'complete pair')} "
                         f"({report['minimum_pairs']} needed)")
            lines.append(f"  Faster: A {wins['a']}, B {wins['b']}" + (f", tied {wins['ties']}" if wins["ties"] else ""))
        if count := case["same_model_pairs"]:
            lines.append(f"  {_count(count, 'pair')} left out: the server reported the same model for both requests.")
        if count := case["warmup_model_differs"]:
            lines.append(f"  {_count(count, 'pair')} left out: the server reported another model for the warm-up.")
        if count := case["one_reply_cut"]:
            lines.append(f"  {_count(count, 'pair')} left out: only one reply was cut at the output limit.")
        if count := case["both_replies_cut"]:
            lines.append(f"  {_count(count, 'pair')} had both replies cut, so those times are to the output limit.")
        lines.extend(f"  {side.upper()}: {_pair_side(case[side])}" for side in ("a", "b"))
    lines.extend(("", f"Ratio is {report['ratio']}. Rounds repeat the same questions, so a prompt cache may serve later ones."))
    return lines


def _pair_side(side: dict) -> str:
    parts = []
    if side["median_ms"] is not None:
        tokens = side["median_completion_tokens"]
        parts = [f"{side['median_ms']:,.0f} ms median",
                 "output tokens not reported" if tokens is None else f"{tokens:g} output tokens"]
        if side["median_cached_prompt_tokens"] is not None:
            parts.append(f"{side['median_cached_prompt_tokens']:g} cached prompt tokens")
    if side["scored"] or side["outcomes"].get("ok"):
        parts.append(f"{side['correct']} of {side['scored']} correct" if side["scored"] else "not scored")
    parts.extend(f"{count} {_PAIR_OUTCOMES.get(outcome, outcome)}" for outcome, count in side["outcomes"].items()
                 if outcome != "ok")
    return ", ".join(parts)
