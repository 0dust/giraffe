"""Fixed continuation scores and coverage, independent of the scoring transport."""

from dataclasses import replace
import hashlib
import json
from unittest.mock import AsyncMock, call

import pytest
from pydantic import ValidationError

from giraffe import reply_scoring as scoring
from giraffe.reply_scoring_vllm import Evidence, ScoreTarget


BASELINE = ScoreTarget(url="http://private.test/v1", model="model-a", adapter="first")
CANDIDATE = ScoreTarget(url="http://private.test/v1", model="model-b")
SAME = Evidence((10, 11, 12), ("private-prompt", " Paris", "."), 1, ((-.10, -.50),) * 3)


def config(**values):
    return scoring.ScoreConfig(**{"prompt": "private-prompt", "continuation": " Paris.",
                                  "baseline": BASELINE, **values})


@pytest.mark.parametrize("values", [
    {"prompt": ""}, {"continuation": ""}, {"repeats": True}, {"repeats": "2"}, {"repeats": 1},
    {"repeats": 101}, {"prompt": "é" * 8192}, {"continuation": "a" * 3000, "repeats": 100},
    {"request_timeout_seconds": float("inf")}, {"request_timeout_seconds": False},
    {"request_timeout_seconds": 0}, {"request_timeout_seconds": 601}, {"temperature": 0},
])
def test_invalid_input(values):
    with pytest.raises(ValidationError):
        config(**values)


async def run(monkeypatch, baseline, candidate=None):
    collect = AsyncMock(side_effect=[baseline, candidate])
    monkeypatch.setattr(scoring, "collect", collect)
    options = config(candidate=CANDIDATE if candidate else None)
    report = await scoring.score_reply(options)
    targets = [BASELINE, CANDIDATE] if candidate else [BASELINE]
    assert collect.await_args_list == [call(t, "private-prompt", " Paris.", 3, 60) for t in targets]
    return report


async def test_complete_exact_single_target(monkeypatch):
    report = await run(monkeypatch, SAME)
    assert report["status"] == "measured"
    assert "candidate" not in report and "between" not in report
    assert report["continuation_sha256"] == hashlib.sha256(b" Paris.").hexdigest()
    baseline = report["baseline"]
    assert baseline["model"] == baseline["observed_model"] == BASELINE.model
    assert baseline["adapter"] == BASELINE.adapter
    assert baseline["prompt_tokens"] == 1
    assert baseline["max_absolute_delta"] == baseline["missing_positions"] == 0
    assert baseline["comparable_positions"] == 2
    assert baseline["positions"][0] == {"position": 0, "token_id": 11, "scores": [-.1]*3, "absolute_delta": 0}
    output = json.dumps(report, allow_nan=False) + scoring.format_report(report)
    for private in ("private-prompt", "Paris", "private.test"):
        assert private not in output


async def test_within_range_and_between_extrema_are_distinct_from_signed_shift(monkeypatch):
    a = replace(SAME, samples=((-.10, -.25), (-.14, -.25), (-.12, -.25)))
    b = replace(SAME, samples=((-.25, -.20), (-.20, -.30), (-.20, -.25)))
    report = await run(monkeypatch, a, b)
    assert report["status"] == "measured"
    assert report["baseline"]["max_absolute_delta"] == pytest.approx(.04)
    assert report["candidate"]["max_absolute_delta"] == pytest.approx(.1)
    between = report["between"]
    assert between["comparable_positions"] == 2
    assert between["max_absolute_delta"] == pytest.approx(.15)
    for i, position in enumerate(between["positions"]):
        assert position["absolute_delta"] == pytest.approx(
            max(abs(x[i] - y[i]) for x in a.samples for y in b.samples))
    assert between["positions"][0]["mean_shift"] == pytest.approx(-.65/3 + .12)
    assert between["positions"][1]["mean_shift"] == 0
    assert "mean shift" in scoring.format_report(report)


async def test_compact_drift_text_preserves_small_shifts_and_exact_replay_scores(monkeypatch):
    adjacent = -.10000000000000002
    a = replace(SAME, samples=((-.1, -.1),) * 3)
    b = replace(SAME, samples=((-.14, adjacent),) * 3)
    report = await run(monkeypatch, a, b)
    first, second = report["between"]["positions"]
    assert first["absolute_delta"] == .14 - .1
    assert second["mean_shift"] == adjacent - (-.1)
    text = scoring.format_report(report)
    assert "maximum absolute difference 0.04\n" in text
    assert "mean shift -0.04  absolute difference 0.04\n" in text
    assert f"mean shift {adjacent + .1:.12g}" in text
    assert str(adjacent) in text


async def test_missing_score_excludes_only_that_position(monkeypatch):
    missing = replace(SAME, samples=((-.1, -.5), (None, -.5), (-.2, -.75)))
    report = await run(monkeypatch, SAME, missing)
    assert report["status"] == "inconclusive"
    assert report["baseline"]["status"] == "measured"
    for part in (report["candidate"], report["between"]):
        assert part["status"] == "inconclusive"
        assert part["comparable_positions"] == part["missing_positions"] == 1
        assert part["max_absolute_delta"] == .25
        assert part["positions"][0]["absolute_delta"] is None
    assert report["between"]["positions"][0]["mean_shift"] is None


async def test_incomplete_replays_do_not_qualify_even_with_two_identical_scores(monkeypatch):
    report = await run(monkeypatch, replace(SAME, samples=SAME.samples[:2], error="timeout"), SAME)
    assert report["baseline"]["positions"][0]["scores"] == [-.1, -.1, None]
    assert report["baseline"]["reason"] == "timeout"
    assert report["candidate"]["status"] == "measured"
    for part in (report["baseline"], report["between"]):
        assert part["missing_positions"] == 2 and part["comparable_positions"] == 0
        assert part["max_absolute_delta"] is None


@pytest.mark.parametrize("candidate", [
    replace(SAME, ids=(99, 11, 12)), replace(SAME, pieces=("other", " Paris", ".")),
    replace(SAME, split=2, samples=((-0.5,),)*3), replace(SAME, ids=(10, 42, 12)),
])
async def test_context_tokenization_and_boundary_must_all_match(monkeypatch, candidate):
    report = await run(monkeypatch, SAME, candidate)
    assert report["status"] == "inconclusive"
    assert report["baseline"]["status"] == report["candidate"]["status"] == "measured"
    between = report["between"]
    assert "Incompatible" in between["reason"]
    assert between["comparable_positions"] == 0 and between["missing_positions"] == 2
    assert between["max_absolute_delta"] is None


async def test_unknown_token_count_is_not_zero(monkeypatch):
    report = await run(monkeypatch, Evidence(error="unsupported"), SAME)
    assert report["baseline"]["observed_model"] is None
    assert report["baseline"]["missing_positions"] is report["between"]["missing_positions"] is None
    assert "unsupported" in scoring.format_report(report)


async def test_missing_candidate_credentials_fail_before_any_request(monkeypatch):
    monkeypatch.delenv("CANDIDATE_KEY", raising=False)
    collect = AsyncMock()
    monkeypatch.setattr(scoring, "collect", collect)
    bad = CANDIDATE.model_copy(update={"api_key_env": "CANDIDATE_KEY"})
    with pytest.raises(ValueError, match="credentials"):
        await scoring.score_reply(config(candidate=bad))
    collect.assert_not_awaited()
