"""Collect log probabilities for supplied text through vLLM's echo-only completions API."""

from dataclasses import dataclass, replace

import httpx
from pydantic import Field, field_validator, model_validator

from . import reason_codes as rc
from .client import _ProtocolError, json_probe_client, post_bounded_json
from .models import TestIdentity, parse_target_url
from .transport import inference_header_bindings


class ScoreTarget(TestIdentity):
    api_key_env: str | None = Field(default=None, min_length=1, max_length=128)
    url: str
    model: str = Field(min_length=1)
    adapter: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_references(self):
        key, custom = inference_header_bindings(self.api_key_env, self.headers_env)
        # Canonicalization of an override must not silently collapse duplicate header names.
        if len(custom) != len(self.headers_env):
            raise ValueError("Duplicate credential headers")
        self.api_key_env, self.headers_env = key, custom
        return super().validate_references()

    @field_validator("url")
    @classmethod
    def validate_url(cls, url: str) -> str:
        hint = "Use a vLLM server origin or API base ending in /v1 without a query"
        try:
            parsed = parse_target_url(url)
            port = parsed.port
            httpx.URL(url)
        except (ValueError, httpx.InvalidURL):
            raise ValueError(hint) from None
        path = parsed.path.rstrip("/")
        if (port == 0 or "?" in url or "#" in url or "\\" in url
                or any(c.isspace() or ord(c) < 32 for c in url)
                or (path and not path.endswith("/v1"))):
            raise ValueError(hint)
        return url

    @field_validator("model", "adapter")
    @classmethod
    def validate_label(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or not value.isprintable()):
            raise ValueError("Use a nonblank, printable model or adapter name")
        return value


@dataclass(frozen=True)
class Evidence:
    ids: tuple[int, ...] = ()
    pieces: tuple[str, ...] = ()
    split: int = 0
    samples: tuple[tuple[float | None, ...], ...] = ()
    error: str | None = None
    error_code: str | None = None


class _Unavailable(Exception):
    """A fixed diagnostic safe to include in a report."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def scoring_steps(repeats: int) -> tuple[str, ...]:
    """Maximum per-target request sequence shared by the preview and the live diagnostic."""
    return ("tokenize_prompt", "tokenize_joined") + ("score",) * repeats


def _ids(value) -> tuple[int, ...]:
    if (not isinstance(value, list) or not 0 < len(value) <= 16_384
            or any(type(i) is not int or not 0 <= i < 2**31 for i in value)):
        raise _Unavailable("invalid_token_ids", "Missing or invalid token IDs")
    return tuple(value)


def _tokenization(data: dict) -> tuple[tuple[int, ...], tuple[str, ...]]:
    ids = _ids(data.get("tokens"))
    pieces = data.get("token_strs")
    if (type(data.get("count")) is not int or data["count"] != len(ids)
            or not isinstance(pieces, list) or len(pieces) != len(ids)
            or not all(isinstance(piece, str) and piece for piece in pieces)):
        raise _Unavailable("invalid_tokenization", "Missing or inconsistent tokenizer evidence")
    vocabulary = {}
    for token, piece in zip(ids, pieces, strict=True):
        # Unpaired surrogates in JSON escapes cannot identify UTF-8 vocabulary pieces.
        piece.encode("utf-8")
        if vocabulary.setdefault(token, piece) != piece:
            raise _Unavailable("invalid_tokenization", "Tokenizer returned conflicting pieces for the same token ID")
    return ids, tuple(pieces)


def _score(row, token: int) -> float | None:
    item = row.get(str(token)) if isinstance(row, dict) else None
    value = item.get("logprob") if isinstance(item, dict) else None
    # vLLM clamps -inf to -9999. A top candidate is no substitute for a missing ID.
    return float(value) if type(value) in (int, float) and -9999 < value <= 0 else None


def _scores(data: dict, model: str, tokens: Evidence) -> tuple[float | None, ...]:
    if data.get("model") != model:
        raise _Unavailable("model_mismatch", "Scoring response does not identify the requested model")
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise _Unavailable(rc.INVALID_CHOICES, "Expected one scoring choice")
    choice = choices[0]
    # vLLM 0.30 can report one discarded token in token_ids and usage even with
    # max_tokens=0. Only the echoed prompt IDs and their scores describe our text.
    if choice.get("text") != "" or choice.get("finish_reason") not in (None, "length", "stop"):
        raise _Unavailable("unexpected_generation", "Expected an echo-only scoring response")
    if _ids(choice.get("prompt_token_ids")) != tokens.ids:
        raise _Unavailable("tokenization_mismatch", "Scored token IDs differ from the supplied tokenization")
    rows = choice.get("prompt_logprobs")
    if not isinstance(rows, list) or len(rows) != len(tokens.ids) or rows[0] is not None:
        raise _Unavailable("invalid_prompt_logprobs", "Prompt log probabilities are unsupported, missing or misaligned")
    return tuple(_score(rows[i], tokens.ids[i]) for i in range(tokens.split, len(rows)))


async def collect(target: ScoreTarget, prompt: str, continuation: str, repeats: int,
                  timeout: float, headers: dict[str, str]) -> Evidence:
    """Preserve validated replays if the endpoint later stops supplying evidence."""
    parsed = parse_target_url(target.url)
    base = parsed._replace(path=parsed.path.rstrip("/").removesuffix("/v1")).geturl()
    common = {"model": target.model, "add_special_tokens": False}
    joined = prompt + continuation
    evidence = Evidence()
    samples = []
    error = error_code = None
    try:
        async with json_probe_client(headers) as client:
            for step in scoring_steps(repeats):
                if step == "score":
                    payload = {**common, "prompt": joined, "echo": True, "max_tokens": 0,
                               "stream": False, "return_token_ids": True, "prompt_logprobs": 1}
                    response = await post_bounded_json(client, base + "/v1/completions", payload, timeout)
                    samples.append(_scores(response, target.model, evidence))
                    continue
                text = prompt if step == "tokenize_prompt" else joined
                payload = {**common, "prompt": text, "return_token_strs": True}
                response = await post_bounded_json(client, base + "/tokenize", payload, timeout)
                ids, pieces = _tokenization(response)
                if step == "tokenize_prompt":
                    prefix, prefix_pieces = ids, pieces
                    continue
                split = len(prefix)
                if len(ids) <= split or ids[:split] != prefix or pieces[:split] != prefix_pieces:
                    raise _Unavailable("boundary_mismatch",
                                       "Tokenization does not preserve the prompt/continuation boundary")
                evidence = Evidence(ids, pieces, split)
    except (_Unavailable, _ProtocolError) as exc:
        error, error_code = str(exc), exc.code
    except (TimeoutError, httpx.TimeoutException):
        error, error_code = "Scoring request timed out", rc.TRANSPORT_TIMEOUT
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError):
        error, error_code = "Scoring request failed", rc.REQUEST_FAILED
    return replace(evidence, samples=tuple(samples), error=error, error_code=error_code)
