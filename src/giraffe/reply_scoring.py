"""Score repeatability for one raw, fixed continuation. No answer-quality verdict."""

from __future__ import annotations

import hashlib
import json
from math import fsum

from pydantic import Field, StrictFloat, StrictInt, model_validator

from .identities import credential_headers
from .models import Model
from .reply_scoring_vllm import Evidence, ScoreTarget, collect


class ScoreConfig(Model):
    prompt: str = Field(min_length=1)
    continuation: str = Field(min_length=1)
    baseline: ScoreTarget
    candidate: ScoreTarget | None = None
    repeats: StrictInt = Field(default=3, ge=2, le=100)
    request_timeout_seconds: StrictFloat = Field(default=60.0, gt=0, le=600)

    @model_validator(mode="after")
    def check_work(self) -> ScoreConfig:
        size = len(self.prompt.encode()) + len(self.continuation.encode())
        if size > 16_384 or self.repeats * size > 262_144:
            raise ValueError("Prompt and continuation must fit 16,384 UTF-8 bytes "
                             "and 262,144 bytes across repeats per target")
        return self


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _summary(positions: list[dict], count: int | None, reason: str | None = None) -> dict:
    deltas = [p["absolute_delta"] for p in positions if p["absolute_delta"] is not None]
    if not reason and (not deltas or len(deltas) != count):
        reason = "Missing supplied-token scores on one or more replays."
    return {
        "status": "inconclusive" if reason else "measured",
        "reason": reason,
        "comparable_positions": len(deltas),
        "missing_positions": None if count is None else count - len(deltas),
        "max_absolute_delta": max(deltas, default=None),
        "positions": positions,
    }


def _within(target: ScoreTarget, evidence: Evidence, repeats: int) -> dict:
    positions = []
    for i, token_id in enumerate(evidence.ids[evidence.split:]):
        scores = [row[i] for row in evidence.samples]
        scores.extend([None] * (repeats - len(scores)))
        positions.append({
            "position": i, "token_id": token_id, "scores": scores,
            "absolute_delta": None if None in scores else max(scores) - min(scores),
        })
    # Bind the entire preceding context, vocabulary pieces and split, without printing prompt tokens.
    tokenization = (evidence.ids, evidence.pieces, evidence.split)
    return {
        "model": target.model,
        "adapter": target.adapter,
        "observed_model": target.model if evidence.samples else None,
        "completed_replays": len(evidence.samples),
        "prompt_tokens": evidence.split or None,
        "tokenization_sha256": _digest(json.dumps(tokenization)) if evidence.ids else None,
        **_summary(positions, len(positions) or None, evidence.error),
    }


def _between(baseline: dict, candidate: dict) -> dict:
    count = len(baseline["positions"]) or None
    if not baseline["tokenization_sha256"] or not candidate["tokenization_sha256"]:
        return _summary([], count, "Tokenization unavailable for one or both targets.")
    if baseline["tokenization_sha256"] != candidate["tokenization_sha256"]:
        return _summary([], count, "Incompatible tokenization or prompt boundary.")
    positions = []
    for a, b in zip(baseline["positions"], candidate["positions"], strict=True):
        left, right = a["scores"], b["scores"]
        delta = shift = None
        if None not in left and None not in right:
            # The furthest pair spans opposite extrema. Means distinguish a shift from replay spread.
            delta = max(max(right) - min(left), max(left) - min(right))
            # Subtract before rounding the two means, preserving even adjacent float scores.
            shift = fsum([*right, *(-score for score in left)]) / len(left)
        positions.append({
            "position": a["position"], "token_id": a["token_id"],
            "absolute_delta": delta, "mean_shift": shift,
        })
    return _summary(positions, count)


async def score_reply(config: ScoreConfig) -> dict:
    targets = {"baseline": config.baseline}
    if config.candidate is not None:
        targets["candidate"] = config.candidate
    for target in targets.values():
        credential_headers(target)  # Validate both sets of environment references before sending input.

    results = {}
    for name, target in targets.items():
        evidence = await collect(target, config.prompt, config.continuation, config.repeats,
                                 config.request_timeout_seconds)
        results[name] = _within(target, evidence, config.repeats)
    if "candidate" in results:
        results["between"] = _between(results["baseline"], results["candidate"])
    complete = all(section["status"] == "measured" for section in results.values())
    return {
        "status": "measured" if complete else "inconclusive",
        "method": "vLLM /v1/completions prompt_logprobs, raw text without chat template or added special tokens",
        "prompt_sha256": _digest(config.prompt),
        "continuation_sha256": _digest(config.continuation),
        "repeats": config.repeats,
        **results,
    }


def format_report(report: dict) -> str:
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
    return "\n".join(lines)
