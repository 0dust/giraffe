"""Every unavailable Performance explanation, grouped by shared text across windows.

Replay the same two test modules on the base and head with GIRAFFE_UPDATE_SNAPSHOT=1
to review changes. The gate compares individual metric rows even when groups split.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import pytest

from tests.explanation_corpus import snapshot


GOLDEN = Path(__file__).parent / "data" / "explanation_snapshot.jsonl"


def grouped(rows):
    # One line per unique explanation. Keep metric names together for windows
    # with the same gaps, e.g. every stage in a multi-stage Load run.
    by_row = defaultdict(lambda: defaultdict(list))
    for key, row in sorted(rows.items()):
        window, metric = key.rsplit("|", 1)
        by_row[tuple(row)][window].append(metric)
    for row, windows in by_row.items():
        groups = defaultdict(list)
        for window, metrics in windows.items():
            groups[" ".join(metrics)].append(window)
        yield json.dumps([row, groups], ensure_ascii=False) + "\n"


@pytest.mark.usefixtures("local_tokenizer")
def test_explanations_match_snapshot(tmp_path):
    actual = snapshot(tmp_path)
    if os.environ.get("GIRAFFE_UPDATE_SNAPSHOT") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text("".join(grouped(actual)), encoding="utf-8")
    expected = {f"{window}|{metric}": row
                for row, groups in map(json.loads, GOLDEN.read_text(encoding="utf-8").splitlines())
                for metrics, windows in groups.items() for window in windows for metric in metrics.split()}
    changes = [f"{key}\n  - {expected.get(key)}\n  + {actual.get(key)}"
               for key in sorted(expected.keys() | actual.keys()) if expected.get(key) != actual.get(key)]
    assert not changes, "Unavailable explanations changed:\n" + "\n".join(changes)
