"""Load the benchmark content bundled with Giraffe."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from functools import cache
from importlib import resources
from typing import TYPE_CHECKING, Any, BinaryIO

from .caps import MAX_REQUEST_PACK_BYTES

if TYPE_CHECKING:
    from .models import RequestPack, RequestPackCase


def read_question_bytes(handle: BinaryIO, description: str) -> bytes:
    """Read a question file up to the request-pack byte limit."""
    content = handle.read(MAX_REQUEST_PACK_BYTES + 1)
    if len(content) > MAX_REQUEST_PACK_BYTES:
        raise ValueError(f"{description} exceeds 1 MiB")
    return content


def parse_request_pack(content: str | bytes) -> RequestPack:
    """Parse JSON and validate the shared version 1 pack contract."""
    from .models import RequestPack

    return RequestPack.model_validate(json.loads(content))


@cache
def _text(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:json|txt)", name):
        raise ValueError(f"Invalid built-in question file name {name!r}")
    resource = resources.files("giraffe").joinpath("data", "questions", name)
    description = f"built-in question file {name!r}"
    try:
        with resource.open("rb") as handle:
            return read_question_bytes(handle, description).decode("utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Cannot read {description}: expected a bundled UTF-8 file") from error


def text(name: str) -> str:
    """Read a bundled UTF-8 file without normalizing its line endings."""
    return _text(name)


@cache
def _data(name: str) -> Any:
    try:
        return json.loads(text(name))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in built-in question file {name!r}: {error}") from error


def data(name: str) -> Any:
    """Return an independent copy of a bundled JSON value."""
    return deepcopy(_data(name))


@cache
def _pack(name: str) -> RequestPack:
    content = text(name)
    try:
        return parse_request_pack(content)
    except ValueError as error:
        raise ValueError(f"Invalid request pack in built-in question file {name!r}: {error}") from error


def pack(name: str) -> RequestPack:
    """Return a validated, independently mutable pack in file order."""
    return _pack(name).model_copy(deep=True)


def case(name: str, fixture_id: str) -> RequestPackCase:
    """Copy the requested case without copying the rest of its pack."""
    for question in _pack(name).cases:
        if question.fixture_id == fixture_id:
            return question.model_copy(deep=True)
    raise ValueError(f"Built-in question file {name!r} has no case {fixture_id!r}")
