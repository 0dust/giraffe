"""Explanation snapshot gate: every unavailable row of every scenario, window and target, against a golden.

The golden records ``[state, cause, reason, action]`` for each metric row whose value is None, grouped per
scenario and ``target|window`` as ``[row, [metric keys sharing it]]`` to keep the file small. A change to
any explanation shows up here as a per-row diff, so it can be compared with what the base branch said.
Regenerate with ``GIRAFFE_UPDATE_SNAPSHOT=1``.
"""

import json
import os
from pathlib import Path

import pytest

from tests.explanation_corpus import snapshot

GOLDEN = Path(__file__).parent / "data" / "explanation_snapshot.json"
FIELDS = ("state", "cause", "reason", "action")


def _grouped(flat):
    out = {}
    for scenario, rows in flat.items():
        windows = out.setdefault(scenario, {})
        for key, row in rows.items():
            place, metric = key.rsplit("|", 1)
            windows.setdefault(place, {}).setdefault(json.dumps(row, ensure_ascii=False), []).append(metric)
    return {scenario: {place: [[json.loads(row), sorted(metrics)] for row, metrics in sorted(groups.items())]
                       for place, groups in sorted(windows.items())} for scenario, windows in out.items()}


def _dumps(grouped):
    """One line per shared row, so a review diff shows each changed explanation on its own line."""
    def line(value):
        return json.dumps(value, ensure_ascii=False)
    scenarios = []
    for scenario, windows in sorted(grouped.items()):
        places = []
        for place, groups in sorted(windows.items()):
            rows = ",\n".join(f"   {line(group)}" for group in groups)
            places.append(f"  {line(place)}: [\n{rows}\n  ]")
        scenarios.append(f" {line(scenario)}: {{\n" + ",\n".join(places) + "\n }")
    return "{\n" + ",\n".join(scenarios) + "\n}\n"


def _flat(grouped):
    return {scenario: {f"{place}|{metric}": row for place, groups in windows.items() for row, metrics in groups for metric in metrics}
            for scenario, windows in grouped.items()}


def _diff(expected, actual):
    lines = []
    for scenario in sorted(set(expected) | set(actual)):
        if scenario not in actual:
            lines.append(f"- scenario {scenario} missing")
            continue
        if scenario not in expected:
            lines.append(f"+ scenario {scenario} new ({len(actual[scenario])} rows)")
            continue
        old, new = expected[scenario], actual[scenario]
        for key in sorted(set(old) | set(new)):
            if old.get(key) == new.get(key):
                continue
            lines.append(f"{scenario} | {key}")
            if key not in new:
                lines.append("    now has a value (row gone)")
            elif key not in old:
                lines.append("    newly unavailable: " + " | ".join(f"{f}={v!r}" for f, v in zip(FIELDS, new[key])))
            else:
                for field, a, b in zip(FIELDS, old[key], new[key]):
                    if a != b:
                        lines.append(f"    {field}: {a!r}\n      -> {b!r}")
    return "\n".join(lines)


@pytest.mark.usefixtures("local_tokenizer")
def test_explanations_match_snapshot():
    actual = snapshot()
    if os.environ.get("GIRAFFE_UPDATE_SNAPSHOT") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(_dumps(_grouped(actual)))
    expected = _flat(json.loads(GOLDEN.read_text()))
    diff = _diff(expected, actual)
    assert not diff, "Explanation snapshot changed (GIRAFFE_UPDATE_SNAPSHOT=1 regenerates):\n" + diff
