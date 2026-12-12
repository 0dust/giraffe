"""Collect log probabilities for supplied text through vLLM's echo-only completions API."""

import asyncio
from dataclasses import dataclass, replace

import httpx
from pydantic import Field, field_validator

from . import outbound
from .client import _limited_body, _object, _ProtocolError
from .identities import credential_headers, IdentityCookieJar, identity_scope
from .models import TestIdentity, parse_target_url


class ScoreTarget(TestIdentity):
    api_key_env: str | None = Field(default=None, min_length=1, max_length=128)
    url: str
    model: str = Field(min_length=1)
    adapter: str | None = Field(default=None, min_length=1)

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


class _Unavailable(Exception):
    """A fixed diagnostic safe to include in a report."""


async def _post(client: httpx.AsyncClient, url: str, payload: dict, timeout: float) -> dict:
    async with asyncio.timeout(timeout):
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code != 200:
                raise _Unavailable(f"Scoring unavailable (HTTP {response.status_code})")
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise _Unavailable("Compressed scoring response is unsupported")
            return _object(await _limited_body(response), strict_gateway_json=True)


def _ids(value) -> tuple[int, ...]:
    if (not isinstance(value, list) or not 0 < len(value) <= 16_384
            or any(type(i) is not int or not 0 <= i < 2**31 for i in value)):
        raise _Unavailable("Missing or invalid token IDs")
    return tuple(value)


def _tokenization(data: dict) -> tuple[tuple[int, ...], tuple[str, ...]]:
    ids = _ids(data.get("tokens"))
    pieces = data.get("token_strs")
    if (type(data.get("count")) is not int or data["count"] != len(ids)
            or not isinstance(pieces, list) or len(pieces) != len(ids)
            or not all(isinstance(piece, str) and piece for piece in pieces)):
        raise _Unavailable("Missing or inconsistent tokenizer evidence")
    vocabulary = {}
    for token, piece in zip(ids, pieces, strict=True):
        # Unpaired surrogates in JSON escapes cannot identify UTF-8 vocabulary pieces.
        piece.encode("utf-8")
        if vocabulary.setdefault(token, piece) != piece:
            raise _Unavailable("Tokenizer returned conflicting pieces for the same token ID")
    return ids, tuple(pieces)


def _score(row, token: int) -> float | None:
    item = row.get(str(token)) if isinstance(row, dict) else None
    value = item.get("logprob") if isinstance(item, dict) else None
    # vLLM clamps -inf to -9999. A top candidate is no substitute for a missing ID.
    return float(value) if type(value) in (int, float) and -9999 < value <= 0 else None


def _scores(data: dict, model: str, tokens: Evidence) -> tuple[float | None, ...]:
    if data.get("model") != model:
        raise _Unavailable("Scoring response does not identify the requested model")
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise _Unavailable("Expected one scoring choice")
    choice = choices[0]
    # vLLM 0.30 can report one discarded token in token_ids and usage even with
    # max_tokens=0. Only the echoed prompt IDs and their scores describe our text.
    if choice.get("text") != "" or choice.get("finish_reason") not in (None, "length", "stop"):
        raise _Unavailable("Expected an echo-only scoring response")
    if _ids(choice.get("prompt_token_ids")) != tokens.ids:
        raise _Unavailable("Scored token IDs differ from the supplied tokenization")
    rows = choice.get("prompt_logprobs")
    if not isinstance(rows, list) or len(rows) != len(tokens.ids) or rows[0] is not None:
        raise _Unavailable("Prompt log probabilities are unsupported, missing or misaligned")
    return tuple(_score(rows[i], tokens.ids[i]) for i in range(tokens.split, len(rows)))


async def collect(target: ScoreTarget, prompt: str, continuation: str, repeats: int,
                  timeout: float) -> Evidence:
    """Preserve validated replays if the endpoint later stops supplying evidence."""
    parsed = parse_target_url(target.url)
    base = parsed._replace(path=parsed.path.rstrip("/").removesuffix("/v1")).geturl()
    headers = credential_headers(target)
    headers.update({"Accept": "application/json", "Accept-Encoding": "identity"})
    common = {"model": target.model, "add_special_tokens": False}
    joined = prompt + continuation
    evidence = Evidence()
    samples = []
    error = None
    try:
        with identity_scope(True):
            async with outbound.attach(httpx.AsyncClient(
                headers=headers, cookies=IdentityCookieJar(), follow_redirects=False, timeout=timeout,
            )) as client:
                async def tokenize(text: str):
                    payload = {**common, "prompt": text, "return_token_strs": True}
                    return _tokenization(await _post(client, base + "/tokenize", payload, timeout))

                prefix, prefix_pieces = await tokenize(prompt)
                ids, pieces = await tokenize(joined)
                split = len(prefix)
                if len(ids) <= split or ids[:split] != prefix or pieces[:split] != prefix_pieces:
                    raise _Unavailable("Tokenization does not preserve the prompt/continuation boundary")
                evidence = Evidence(ids, pieces, split)
                payload = {**common, "prompt": joined, "echo": True, "max_tokens": 0,
                           "stream": False, "return_token_ids": True, "prompt_logprobs": 1}
                for _ in range(repeats):
                    response = await _post(client, base + "/v1/completions", payload, timeout)
                    samples.append(_scores(response, target.model, evidence))
    except (_Unavailable, _ProtocolError) as exc:
        error = str(exc)
    except (TimeoutError, httpx.TimeoutException):
        error = "Scoring request timed out"
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError):
        error = "Scoring request failed"
    return replace(evidence, samples=tuple(samples), error=error)
