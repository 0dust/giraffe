"""The rule every report must keep: advice names a Measurement window only when opening it answers the question."""
import re

from giraffe.availability import LIMITS, window_action
from giraffe.performance import build_performance

NAMED = re.compile(r'Choose "(.+)" in the Measurement menu\.')
# Advice that sends the user to a window in any other words, in a reason or an action.
UNNAMED = re.compile(r"\b(?:choose|pick|select|open)\b[^.\"]*\bwindow\b|Measurement menu", re.I)


def shown(text):
    """Text as a browser displays it, with each run of whitespace as one space."""
    return " ".join(text.split())


def menu(target, selected):
    """The other windows ``performanceWindowOptions`` (run-view.mjs) lists while ``selected`` is open."""
    hidden = {cohort["id"] for cohort in target["cohorts"] if cohort["measurement_scope"] is False}
    return [window for window in target["windows"] if window["id"] != selected
            and (window["cohort_id"] not in hidden or window["id"] == target["default_window"])]


def assert_window_advice(value):
    """Check every measure of every window; returns {(window id, measure): the window id its advice names}."""
    named = {}
    for name in [entry["target"] for entry in build_performance(value)["available_targets"]]:
        default = build_performance(value, target=name)["targets"][0]
        opened = {window["id"]: build_performance(value, target=name, window=window["id"])["targets"][0]
                  for window in default["windows"]}
        labels = [shown(window["selection_label"]) for window in default["windows"]]
        prepared = {cohort["id"] for cohort in default["cohorts"] if cohort["preparation"]}
        for wid, target in opened.items():
            others = [window["id"] for window in menu(target, wid) if window["kind"] == "full"
                      and window["cohort_id"] not in prepared and labels.count(shown(window["selection_label"])) == 1
                      and len(window_action(window["selection_label"])) <= LIMITS["action"]]
            summary = target["summaries"][wid]
            availability = summary["availability"] or {}
            rows = [(key, row) for group in ("metrics", "distributions") for key, row in summary[group].items()]
            rows += [(None, availability)] if availability else []
            for key, row in rows:
                if key is not None and row["value"] is not None:
                    continue
                action = row.get("action") or ""
                match = NAMED.fullmatch(action)
                assert not UNNAMED.search(row["reason"] or ""), (wid, key, row["reason"])
                assert match or not UNNAMED.search(action), (wid, key, action)
                if key is not None:
                    assert bool(match) is bool(row.get("action_window")), (wid, key, row)
                    if not match and row["cause"] in {"not_applicable", "check_not_selected"}:
                        has = [other for other in others
                               if opened[other]["summaries"][other]["metrics"].get(key, {}).get("value") is not None]
                        assert not has, (wid, key, action, "the report has this value in", has)
                if not match or key is None:
                    continue  # The shared line only stands for rows with the same action, checked here themselves.
                assert len(action) <= LIMITS["action"], action
                found = [window for window in menu(target, wid) if shown(window["selection_label"]) == shown(match[1])]
                assert [window["id"] for window in found] == [row["action_window"]], (wid, key, action, "not one menu entry")
                window = found[0]
                other = opened[window["id"]]["summaries"][window["id"]]["metrics"][key]
                assert other["value"] is not None, (wid, key, action, "has no value there")
                named[wid, key] = window["id"]
            if NAMED.fullmatch(availability.get("action") or ""):
                assert any(row["action"] == availability["action"] for _, row in rows[:-1]), (wid, availability)
    return named
