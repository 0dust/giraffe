"""A valid config's plan never carries duration errors.

The estimator reports an error only when max_duration_seconds is at or before
the first non-wait item's start. That start is 0 as long as the row ordering
never puts a wait with a positive lower bound ahead of all real work, so
config validation does not consult the plan. This fuzz guards that ordering.
"""

import random

from pydantic import ValidationError

from giraffe.models import CHECK_NAMES, ConfigDraft, RunConfig
from giraffe.planning import request_plan

SEED = 20261210
CONFIGS = 400
WAITS = {"recovery_wait", "cancellation_wait", "sessions_wait"}


def load_settings(rng):
    patterns = {"concurrent": {"enabled": False, "levels": [1]}, "constant": {"enabled": False},
                "rates": [rng.choice([1, 2, 4])]}
    pattern = rng.choice(["constant", "concurrent", "bursts", "mixed"])
    if pattern in {"constant", "mixed"}:
        patterns["constant"]["enabled"] = True
    if pattern in {"concurrent", "mixed"}:
        patterns["concurrent"] = {"enabled": True, "levels": rng.choice([[1], [1, 2]])}
    if pattern in {"bursts", "mixed"}:
        patterns["bursts"] = {"enabled": True, "size": 2, "first_seconds": 0, "gap_seconds": 1}
    return {"workloads": {"combinations": {"selected": ["short_short"]}}, "patterns": patterns,
            "schedule": {"duration_seconds": rng.choice([1, 2])}, "request_timeout_seconds": 2}


def generate(rng):
    names = list(CHECK_NAMES)
    checks = rng.sample(names, rng.randint(1, len(names)))
    targets = [{"name": "a", "model": "m", "url": "http://localhost:1234/v1"}]
    values = {"checks": checks, "targets": targets,
              "max_duration_seconds": rng.choice([.001, .01, .5, 1, 5, 60, 3600, None]),
              "max_requests": rng.choice([None, 3, 20, 100_000]),
              "request_timeout_seconds": rng.choice([.5, 5, 30]),
              "overlap_models": rng.random() < .5}
    if rng.random() < .5:
        targets.append({"name": "b", "model": "m", "url": "http://localhost:1235/v1"})
    if rng.random() < .5:
        targets[-1]["restart_command"] = ["true"]
        values["restart_target"] = targets[-1]["name"]
    if "load" in checks:
        values["load_test"] = load_settings(rng)
    if "scale_down" in checks:
        values["scale_down"] = {"target": "a"}
    if "sessions" in checks:
        values["sessions"] = {"delay_seconds": rng.choice([0, 1, 5])}
    if "cancellation" in checks:
        values["test_options"] = {"cancellation": {
            "samples": rng.randint(1, 3), "backend_verification": rng.choice(["off", "required"]),
            "trace_wait_seconds": rng.choice([.5, 5]), "cleanup_seconds": rng.choice([.5, 5])}}
    if "recovery" in checks:
        values.setdefault("test_options", {})["recovery"] = {"sustained_seconds": rng.choice([0, .5, 10])}
    return values


def test_valid_configs_plan_without_errors():
    rng = random.Random(SEED)
    valid = loads = cancel_recovery = tiny = positive_waits = 0
    for _ in range(CONFIGS):
        values = generate(rng)
        model = rng.choice([RunConfig, ConfigDraft])
        try:
            config = model.model_validate(values)
        except ValidationError:
            continue
        valid += 1
        loads += "load" in config.checks
        cancel_recovery += {"cancellation", "recovery"} <= set(config.checks)
        tiny += config.max_duration_seconds is not None and config.max_duration_seconds < .1
        plan = request_plan(config)
        assert plan["errors"] == [], (values, plan["errors"])
        timeline = plan["time_timeline"]
        positive_waits += any(item["id"] in WAITS and item["low_seconds"] > 0 for item in timeline)
        # Nothing ahead of the first real work, overall or per target, may take time.
        for items in [timeline, *([item for item in timeline if item["target"] == target.name]
                                  for target in config.targets)]:
            first = next((index for index, item in enumerate(items) if not item.get("wait")), len(items))
            assert all(item["low_seconds"] == 0 for item in items[:first]), (values, items[:first])
    assert valid >= CONFIGS * 3 // 4
    assert loads >= 100 and cancel_recovery >= 60 and tiny >= 60 and positive_waits >= 60, (
        valid, loads, cancel_recovery, tiny, positive_waits)
