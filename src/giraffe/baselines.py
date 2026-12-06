"""Named reference snapshots shared by the CLI and the Runs UI."""

import errno
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import reporting
from .caps import MAX_BASELINE_NAME_CHARS, MAX_WEB_IDENTIFIER_CHARS
from .models import RunReport, parse_target_url
from .storage import (BASELINES_DIRECTORY, MAX_METADATA_BYTES, NAMED_REFERENCE_PREFIX, fsync_directory,
                      is_link, is_reserved_run_name, named_reference_summary, open_run_file,
                      read_json_object, run_folder_lock)

RUN_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0," + str(MAX_WEB_IDENTIFIER_CHARS - 1) + r"}\Z")


def valid_identifier(identifier: str) -> bool:
    return RUN_IDENTIFIER.fullmatch(identifier) is not None and not is_reserved_run_name(identifier)


class NamedBaselineExists(ValueError):
    pass


def baseline_directory(runs_dir: Path) -> Path:
    directory = runs_dir / BASELINES_DIRECTORY
    if is_link(directory):
        raise ValueError("Baseline directory cannot be a symlink")
    return directory


def saved_baselines(runs_dir: Path, *, for_save: bool = False) -> list[dict]:
    root = baseline_directory(runs_dir)
    if not root.exists():
        return []
    rows = []
    for entry in root.iterdir():
        if not valid_identifier(entry.name) or is_link(entry) or not entry.is_dir():
            continue
        try:
            row = named_reference_summary(entry / "report.json")
            if row is None:  # Earlier named snapshots stored their metadata in this sidecar.
                row = read_json_object(entry / "baseline.json")
            if (row.get("id") == entry.name and isinstance(row.get("name"), str)
                    and isinstance(row.get("saved_at", ""), str)):
                rows.append(row)
        except (FileNotFoundError, NotADirectoryError, ValueError):
            continue
        except OSError:
            if for_save:  # An unreadable reference may already reserve the requested name.
                raise
    return sorted(rows, key=lambda row: row.get("saved_at", ""), reverse=True)


def resolve_reference(reference: str | None, name: str | None, runs_dir: Path) -> tuple[Path, dict | None]:
    """Existing report paths keep their meaning. --baseline-name selects a name unconditionally."""
    from .cli_parser import report_file

    value = name if name is not None else reference
    if not value:
        raise ValueError("Choose a baseline name or report path")
    path = Path(value)
    if name is None:
        if path.anchor or value.startswith(("./", "../", "." + os.sep, ".." + os.sep)):
            return report_file(path), None
        try:
            path_exists = path.is_symlink() or path.exists()
        except OSError as error:
            if error.errno != errno.ENAMETOOLONG:
                raise
            # Saved names can fit the character limit while exceeding a filename's byte limit.
            path_exists = False
        if path_exists:
            return report_file(path), None
    for item in saved_baselines(runs_dir):
        if item["name"] == value:
            return baseline_directory(runs_dir) / item["id"] / "report.json", item
    if name is None and path.parent != Path("."):
        return report_file(path), None
    raise ValueError(f"No saved baseline named {value!r} in {runs_dir}. "
                     "Check the name or select its Runs directory with --runs-dir.")


def _snapshot_chunks(report: RunReport, summary: dict):
    encoded = json.dumps(summary, separators=(",", ":"), allow_nan=False)
    if len(encoded) + 2 > MAX_METADATA_BYTES:  # json.dumps escapes non-ASCII by default
        raise ValueError("Saved reference metadata exceeds its byte limit")
    yield NAMED_REFERENCE_PREFIX.decode() + encoded + ",\n"
    chunks = reporting._report_json_chunks(report)
    yield next(chunks)[1:]  # the opening brace was emitted with the reference
    yield from chunks


def save_named_baseline(runs_dir: Path, source: Path, name: str, *, replace: bool = False,
                        follow_symlinks: bool = False) -> dict:
    name = name.strip()
    if not name or len(name) > MAX_BASELINE_NAME_CHARS:
        raise ValueError(f"Choose a baseline name between 1 and {MAX_BASELINE_NAME_CHARS} characters")
    root = baseline_directory(runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    with os.fdopen(open_run_file(source, follow_symlinks=follow_symlinks), "rb") as stream:
        report = RunReport.model_validate_json(stream.read())
    if report.observations.get("interrupted"):
        raise ValueError("Choose a completed run before saving a named baseline")
    from .compare_variant import refuse_baseline
    refuse_baseline(report)
    config = report.manifest.get("config", {})
    targets = config.get("targets", []) if isinstance(config, dict) else None
    if not isinstance(targets, list) or any(not isinstance(target, dict) for target in targets):
        raise ValueError("Saved reference has invalid target configuration")
    for target in targets:
        url = target.get("url")
        if url is not None and not isinstance(url, str):
            raise ValueError("Saved reference has an invalid target URL")
        if url:
            try:
                parse_target_url(url)
            except ValueError:
                raise ValueError("Saved reference contains an invalid target URL. "
                                 "Only an api-version query is allowed.") from None
    report = reporting._retained(report)
    # Serialize name reservation across UI and CLI processes. Metadata and evidence
    # publish in the same rename, so a crash during replacement leaves one entire snapshot.
    with run_folder_lock(runs_dir):
        existing = next((row for row in saved_baselines(runs_dir, for_save=True) if row["name"] == name), None)
        if existing and not replace:
            raise NamedBaselineExists("That baseline name exists; use --replace or choose another name")
        identifier = existing["id"] if existing else uuid.uuid4().hex
        directory = root / identifier
        source_run = (source.parent.resolve().name if source.name == "report.json"
                      and source.parent.resolve().parent == runs_dir.resolve() else report.run_id)
        summary = {"id": identifier, "name": name, "run_id": source_run,
                   "saved_at": datetime.now(timezone.utc).isoformat(), "overall": report.overall,
                   "targets": [{key: target.get(key, "") for key in ("name", "model", "url")}
                               for target in targets]}
        if not existing:
            directory.mkdir()
        try:
            reporting._atomic_write_chunks(directory / "report.json", _snapshot_chunks(report, summary))
            fsync_directory(root)
        except BaseException:
            if not existing and not (directory / "report.json").exists():
                directory.rmdir()
            raise
    return summary
