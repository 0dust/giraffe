"""The read format of ``evidence.jsonl``: one model per line type and one way to read them.

``EvidenceWriter`` appends the lines. Recovery, the recoverability probe, the live view of a
CLI run and the run list's stop reason all read them here, so they accept the same lines.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import re
from typing import Annotated, Any, BinaryIO, Literal

from pydantic import (BaseModel, Field, PrivateAttr, StrictBool, StrictInt, TypeAdapter, ValidationError, WrapValidator,
                      field_validator, model_validator)

from .models import CURRENT_SCHEMA, RequestRecord, known_request_counts
from .stop_cause import cause_of
from .timeout_warning import format_timeout_warning

# Written at offset zero only by the writer that exclusively creates the journal.
# A later writer can append a header to an old journal without claiming its inode.
LOCKED_HEADER = {"type": "header", "journal_lock": 1}


def _line_start(value: dict) -> bytes:
    """The bytes EvidenceWriter starts a line with when ``value`` holds its first keys."""
    return json.dumps(value, separators=(",", ":"))[:-1].encode() + b","


LOCKED_HEADER_PREFIX = _line_start(LOCKED_HEADER)
# How a current header line starts (EvidenceWriter key order), for lines too long to parse.
CURRENT_HEADER_PREFIXES = tuple(_line_start({**start, "schema_version": CURRENT_SCHEMA})
                                for start in (LOCKED_HEADER, {"type": "header"}))
# ``type`` is a line's first field, so every reader identifies a line from its start: listing
# runs finds stop causes and rejects a missing header without parsing request rows.
_SPACE = rb"[ \t]{0,16}"
_TYPE_FIELD = _SPACE + rb"\{" + _SPACE + rb'"type"' + _SPACE + b":" + _SPACE
_LINE_TYPE = re.compile(_TYPE_FIELD + rb'"([a-z_]+)"')
_STOP_CAUSE_START = re.compile(rb"\n" + _TYPE_FIELD + rb'"stop_cause"')
_MAX_STOP_CAUSE_START = len(b'\n{"type":"stop_cause"') + 4 * 16
_NEWLINE = re.compile(rb"\n")
# Bound on a stop-cause line the run list's lookup holds in memory. The text can name
# every unresponsive target, so this is far above any line the writer produces.
MAX_STOP_CAUSE_LOOKUP_BYTES = 1024 * 1024
# Bound on the header line the probe holds in memory.
MAX_HEADER_PROBE_BYTES = 1024 * 1024
_HEADER_SCAN_CHUNK = 64 * 1024
STOP_SEARCH_CHUNK = 256 * 1024


class InvalidJournalHeader(ValueError):
    """The first complete line is not a header of the current report schema.

    Such a journal is unusable as a whole: an older journal's records would be
    counted by rules they were not written for.
    """


def _none_if_invalid(value, handler):
    # An invalid optional field must not discard the request's measurements.
    try:
        return handler(value)
    except ValidationError:
        return None


_Count = Annotated[StrictInt, Field(ge=0)]
_OptionalBool = Annotated[StrictBool | None, WrapValidator(_none_if_invalid)]
_OptionalSlot = Annotated[_Count | None, WrapValidator(_none_if_invalid)]
_OptionalText = Annotated[str | None, WrapValidator(_none_if_invalid)]


class HeaderLine(BaseModel):
    """The run. Fields the line lacks stay unset: recovery then uses the run's metadata."""

    type: Literal["header"]
    schema_version: Literal[CURRENT_SCHEMA]
    run_id: str = ""
    started_at: str = ""
    manifest: dict[str, Any] = {}

    @field_validator("manifest")
    @classmethod
    def usable_config(cls, manifest: dict) -> dict:
        config = manifest.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("Invalid config")
        targets, checks = config.get("targets", []), config.get("checks", [])
        if not (isinstance(targets, list) and isinstance(checks, list)
                and all(isinstance(target, dict) and isinstance(target.get("name"), str) for target in targets)
                and all(isinstance(check, str) for check in checks)):
            raise ValueError("Invalid targets or checks")
        return manifest


class RecordLine(BaseModel):
    type: Literal["record"]
    record: RequestRecord
    request_slot: _OptionalSlot = None
    sent: _OptionalBool = None
    budget_exempt: _OptionalBool = None
    budget_exemption: _OptionalText = None
    budget_request_slot: _OptionalSlot = None
    # The answer check could not be read back: ``record`` holds the measurements without it.
    _evaluation_rejected: bool = PrivateAttr(default=False)

    @model_validator(mode="wrap")
    @classmethod
    def keep_measurements(cls, value, handler):
        # Timing validation needs the journal's final send flag. Preserve malformed
        # nested flags so RequestRecord still rejects them.
        if isinstance(value, dict) and isinstance(record := value.get("record"), dict):
            if type(value.get("sent")) is bool and (record.get("sent") is None or type(record["sent"]) is bool):
                value = {**value, "record": {**record, "sent": value["sent"]}}
        # An accepted YAML tool schema with a numeric key fails its own check once saved as JSON.
        try:
            return handler(value)
        except ValidationError as error:
            if any(item["loc"][:2] != ("record", "evaluation") for item in error.errors(include_input=False)):
                raise
        record = {key: child for key, child in value["record"].items() if key != "evaluation"}
        line = handler({**value, "record": record})
        line._evaluation_rejected = True
        return line


class RequestCountsStartLine(BaseModel):
    type: Literal["request_counts_start"]
    preflight: dict[str, _Count]


class RequestCountsLine(BaseModel):
    """Counters are written beside ``type``; ``counts`` holds them once validated."""

    type: Literal["request_counts"]
    counts: dict[str, Any]

    @model_validator(mode="before")
    @classmethod
    def known_counts(cls, value: dict) -> dict:
        counts = known_request_counts({key: child for key, child in value.items() if key != "type"})
        if counts is None:
            raise ValueError("Invalid request counts")
        return {"type": value["type"], "counts": counts}


class DroppedLine(BaseModel):
    type: Literal["dropped"]
    count: _Count


class StopCauseLine(BaseModel):
    """The latched stop cause; null clears an earlier one."""

    type: Literal["stop_cause"]
    stop_cause: dict[str, Any] | None

    @field_validator("stop_cause")
    @classmethod
    def known_cause(cls, cause: dict | None) -> dict | None:
        if cause is not None and (cause_of({"stop_cause": cause}) is None
                                  or cause.get("scope") not in (None, "gateway")):
            raise ValueError("Invalid stop cause")
        return cause


class ProgressLine(BaseModel):
    """A progress event. Its check, condition and scale-down payloads are recovery's to interpret."""

    type: Literal["progress"]
    progress: dict[str, Any]

    @field_validator("progress")
    @classmethod
    def usable_timeout_warning(cls, event: dict) -> dict:
        if event.get("event") == "timeout_warning":
            warning = event.get("timeout_warning")
            try:
                format_timeout_warning(warning)
                usable = isinstance(warning["key"], str) and isinstance(warning["target"], str)
            except (TypeError, KeyError, AttributeError, OverflowError) as error:
                raise ValueError("Invalid timeout warning") from error
            if not usable:
                raise ValueError("Invalid timeout warning")
        return event


JournalLine = (HeaderLine | RecordLine | RequestCountsStartLine | RequestCountsLine | DroppedLine
               | StopCauseLine | ProgressLine)
_LINE = TypeAdapter(Annotated[JournalLine, Field(discriminator="type")])


def _line_type(raw: bytes) -> bytes | None:
    match = _LINE_TYPE.match(raw)
    return match[1] if match else None


def _parse(raw: bytes) -> JournalLine | None:
    """One complete line, or None when it matches no line type. Invalid UTF-8 is replaced."""
    kind = _line_type(raw)
    if kind is None:
        return None
    try:
        line = _LINE.validate_python(json.loads(raw.decode("utf-8", errors="replace")))
    except ValueError:  # includes ValidationError
        return None
    # A repeated ``type`` key decodes to its last value.
    return line if line.type.encode() == kind else None


def read_lines(stream: BinaryIO, offset: int = 0) -> Iterator[tuple[JournalLine | None, int]]:
    """Yield each complete line from ``offset`` with the offset after it; None for an invalid line.

    Stops before an unfinished last line, so a reader can resume from the last offset it
    got. From offset 0, raises InvalidJournalHeader unless the first complete line is a
    usable header. OSError propagates.
    """
    stream.seek(offset)
    while (raw := stream.readline()).endswith(b"\n"):
        line = _parse(raw)
        if offset == 0 and not isinstance(line, HeaderLine):
            raise InvalidJournalHeader("The evidence journal has no current header")
        offset += len(raw)
        yield line, offset


def header_usable(stream: BinaryIO) -> bool:
    """Whether ``read_lines`` accepts the journal's first line, holding a bounded part of it.

    A line longer than the bound is judged by its prefix (the one approximation).
    """
    stream.seek(0)
    raw = stream.readline(MAX_HEADER_PROBE_BYTES)
    if _line_type(raw) != b"header":
        return False
    if raw.endswith(b"\n"):
        return isinstance(_parse(raw), HeaderLine)
    # Shorter than the bound: empty, or an interrupted first append.
    if len(raw) == MAX_HEADER_PROBE_BYTES and raw.startswith(CURRENT_HEADER_PREFIXES):
        while chunk := stream.read(_HEADER_SCAN_CHUNK):
            if b"\n" in chunk:
                return True
    return False


def last_stop_cause(stream: BinaryIO, offset: int, size: int) -> tuple[StopCauseLine | None, int]:
    """The last valid stop-cause line from ``offset`` and the offset after the last complete line.

    Searches backwards for how such a line starts, so no other line is parsed. A
    newline inside a JSON string is escaped: a match is always the start of a line. From
    offset 0, raises InvalidJournalHeader as ``read_lines`` does. A line longer than the
    bound is skipped (the one difference from ``read_lines``).
    """
    end = next(_find_backwards(stream, _NEWLINE, 1, offset, size), offset - 1) + 1
    if end == offset:
        return None, end
    if offset == 0 and not header_usable(stream):
        raise InvalidJournalHeader("The evidence journal has no current header")
    # Start at the newline before ``offset`` and stop before the last one, which starts no complete line.
    for newline in _find_backwards(stream, _STOP_CAUSE_START, _MAX_STOP_CAUSE_START,
                                   max(0, offset - 1), end - 1):
        stream.seek(newline + 1)
        raw = stream.readline(MAX_STOP_CAUSE_LOOKUP_BYTES)
        line = _parse(raw) if raw.endswith(b"\n") else None
        if isinstance(line, StopCauseLine):
            return line, end
    return None, end


def _find_backwards(stream: BinaryIO, pattern: re.Pattern, longest: int, start: int, end: int) -> Iterator[int]:
    """Offsets in [start, end) where ``pattern`` begins, last first, reading bounded chunks.

    ``longest`` is the length of its longest match.
    """
    while end > start:
        low = max(start, end - STOP_SEARCH_CHUNK)
        stream.seek(low)
        # A match can begin in this chunk and finish in the next.
        chunk = stream.read(end - low + longest - 1)
        found = [match.start() for match in pattern.finditer(chunk)]
        yield from (low + index for index in reversed(found) if index < end - low)
        end = low
