"""A local CLI: configure an endpoint, run the suite, keep a report/baseline."""

from __future__ import annotations

import argparse
import asyncio
import errno
import os
import socket
import json
import logging
import signal
import secrets
import ipaddress
import importlib.util
import sys
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .live_progress import LiveProgress
    from .summary_model import TaskResult

from . import reason_codes as rc, states

REQUIRED_MODULES = ("httpx", "pydantic", "yaml", "jsonschema", "fastapi", "uvicorn", "tiktoken", "rich")


def _required_modules_available() -> bool:
    for module in REQUIRED_MODULES:
        if importlib.util.find_spec(module) is None:
            print(f"giraffe: missing required module '{module}'; run pip install --upgrade giraffe-llm",
                  file=sys.stderr)
            return False
    return True


# Check before imports that themselves require installed dependencies.
if _required_modules_available():
    import yaml
    from pydantic import ValidationError

    from giraffe.stop_cause import StopSignal, cause_of, finished_fields, stopping_fields
    from giraffe.configuration_errors import configuration_errors
    from giraffe.diagnostics import configure_logging, run_logging
    from giraffe.models import ConfigDraft, RunConfig, RunReport, known_request_counts
    from giraffe.message_content import without_pack_images
    from giraffe.storage import DEFAULT_LIMITS, Heartbeat, format_size as _disk_size
    from giraffe.resources import PhaseSampler, SAMPLING
    from giraffe.cli_parser import (ModelSelectionError, UsageError, configuration, embed_request_pack_file,
                                    load_configuration, load_report, parser, reject_removed_command, report_file)
else:
    raise SystemExit(states.EXIT_CODE_USAGE)


logger = logging.getLogger(__name__)
_HEARTBEAT_SECONDS = 5
_stop_cause_observer = ContextVar("giraffe_cli_stop_cause_observer", default=lambda cause, **kwargs: None)


@contextmanager
def _heartbeat(path: Path):
    heartbeat = Heartbeat(path.parent, interval=_HEARTBEAT_SECONDS).start()
    try:
        yield heartbeat.close
    finally:
        heartbeat.close()


def _auto_cleanup_policy(args: argparse.Namespace) -> dict:
    names = {"keep_latest": "auto_cleanup_keep_latest", "older_than_days": "auto_cleanup_older_than",
             "max_total_bytes": "auto_cleanup_max_total"}
    return {key: value for key, name in names.items() if (value := getattr(args, name, None)) is not None}


def _storage_limits(args: argparse.Namespace) -> dict:
    return {name: getattr(args, name) for name in DEFAULT_LIMITS}


def _reconcile(path: Path, **options) -> None:
    """Commit the metadata the files on disk imply; OSError propagates (exit 4)."""
    if path.is_dir():
        from giraffe.storage import reconcile_run_metadata

        try:
            reconcile_run_metadata(path, **options)
        except OSError as error:
            # One clear line naming the file, whichever render path failed.
            clear = OSError(f"Could not update run metadata {path / '.web.json'}: "
                            f"{error.strerror or error}")
            clear.errno = error.errno
            raise clear from error


def _report_published(directory: Path | None, report: RunReport) -> bool:
    """Whether this run's report.json is already durable (an interrupt hit after its rename)."""
    try:
        return directory is not None and load_report(directory).run_id == report.run_id
    except (OSError, ValueError):
        return False


def _report_for_render(path: Path, deferred: list[OSError] | None = None, *,
                       task_results: tuple[TaskResult, ...] = ()) -> RunReport:
    """Load (or recover) a run's report for rendering. A failed .web.json update is
    appended to ``deferred`` rather than raised, so the caller still renders and prints
    every output it wrote before exiting 4 with that one error. Without a list it raises."""
    def check_targets(report: RunReport) -> None:
        if task_results:
            from .summary_model import target_names

            targets = target_names(report)
            for index, task in enumerate(task_results, 1):
                if targets.count(task.target) != 1:
                    raise ValueError(f"--task-result #{index} TARGET must match exactly one target in the report.")

    def loaded(report: RunReport) -> RunReport:
        check_targets(report)
        _defer(deferred, _reconcile, path)
        return report

    try:
        report = load_report(path)
    except ValueError as error:
        # An existing report.json is a final artifact and is never replaced here, even when
        # corrupt. With an intact journal kept, name the manual step (recovery given_up).
        if _corrupt_report_with_journal(path):
            raise ValueError(f"{error}. Its evidence journal is intact: move report.json aside, then run "
                             f"giraffe report {path} again to rebuild the report from the journal.") from None
        raise
    except FileNotFoundError as error:
        # An intact journal outranks summary.json: it is rebuilt into a report (F14).
        from giraffe.storage import is_baseline_path, journal_intact

        if not path.is_dir() or is_baseline_path(path) or not journal_intact(path):
            if path.is_dir() and not is_baseline_path(path):
                # A publisher renames report.json in before removing the journal, so a
                # journal gone after the first read may mean the report is now there.
                try:
                    report = load_report(path)
                except FileNotFoundError:
                    pass
                else:
                    return loaded(report)
                try:
                    _reconcile(path)  # e.g. a summary.json run left running (R-e)
                except OSError:
                    pass
            raise
        from giraffe.evidence import recover_evidence
        from giraffe.reporting import write_report
        from giraffe.storage import pid_alive, read_metadata, run_alive

        meta = read_metadata(path)
        pid = meta.get("owner_pid")
        if meta and meta.get("state") not in states.RUN_OWNED_STATES:
            alive = False  # A finished run has no writer, whatever its owner PID is doing now.
        elif (meta.get("owner_host") == socket.gethostname()
                and isinstance(pid, int) and not isinstance(pid, bool) and pid > 0):
            # Stricter than run_alive: recovery reads a journal a live writer may
            # still append to, so an indeterminate probe counts as alive here.
            alive = pid_alive(pid, uncertain=True)
        else:
            alive = run_alive(path, meta)
        if alive:
            raise ValueError("Run may still be running; wait until its writer stops before recovering evidence") from None
        from giraffe.storage import publish_recovered_report, run_folder_lock

        try:
            recovered = recover_evidence(path, meta)
        except FileNotFoundError:
            recovered = None  # another publisher removed the journal after publishing
        if recovered is None:
            try:
                report = load_report(path)  # e.g. the web sweep recovered it meanwhile
            except FileNotFoundError:
                raise error from None
            return loaded(report)
        # Publishing changes cleanup eligibility and consumes the automatic HTML render.
        check_targets(recovered)
        # The single recovery publisher (C1): under the run's lock it backs off when a
        # valid report.json was published (by the web sweep) after the journal read.
        with run_folder_lock(path):
            if not publish_recovered_report(path, recovered, preserve_evidence=True, writer=write_report):
                return loaded(load_report(path))
            _defer(deferred, _reconcile, path, alive=False, published=True)
        print(f"Recovered {len(recovered.requests)} recorded requests from an interrupted run; "
              "results are incomplete.", file=sys.stderr)
        recovered._recovered_now = True
        return recovered
    return loaded(report)


def _corrupt_report_with_journal(path: Path) -> bool:
    from giraffe.storage import REPORT_NOT_OWNS, is_baseline_path, journal_intact, report_ownership

    if not path.is_dir() or is_baseline_path(path):
        return False
    try:
        return report_ownership(path) == REPORT_NOT_OWNS and journal_intact(path)
    except OSError:
        return False  # the journal is unreadable now


def _defer(deferred: list[OSError] | None, function, *args, **kwargs) -> None:
    try:
        function(*args, **kwargs)
    except OSError as error:
        if deferred is None:
            raise
        deferred.append(error)


def _run_records(path: Path) -> dict[str, Path]:
    """A run folder's other records (its status and journal), which reading it may recover from or into."""
    from giraffe.cli_parser import RUN_RECORDS

    if not path.is_dir():
        return {}
    return {f"a record of the run being read ({name})": path / name for name in RUN_RECORDS if name != "report.json"}


def _saved_run_storage_limit(report) -> int:
    """The per-run storage limit a run was saved with (its manifest's storage record), else the default."""
    value = (report.manifest.get("storage") or {}).get("limit_bytes")
    return value if type(value) is int and value >= 0 else DEFAULT_LIMITS["max_run_storage"]


def _write_report_html(directory: Path, *, max_run_storage: int, output: Path | None = None,
                       source: Path | None = None, chosen: bool = False, progress_at: float | None = None):
    """Write report.html; Ctrl-C during the render skips only the page. Returns the writer's HTMLResult.

    ``progress_at``: seconds since the run started, for the "Writing report.html" stage line; no line when None."""
    from giraffe.report_html import INTERRUPTED, HTMLInterrupted, HTMLResult, html_warning, write_report_html

    if progress_at is not None:
        from .terminal_summary import progress_line

        _console().write([progress_line(progress_at, "Writing report.html")])

    def stop(signum, frame):
        raise HTMLInterrupted

    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous[sig] = signal.signal(sig, stop)
            except ValueError:  # Not on the main thread: the render cannot be interrupted separately.
                break
        return write_report_html(directory, max_run_storage=max_run_storage, output=output, source=source,
                                 chosen=chosen)
    except HTMLInterrupted:
        warning = html_warning(INTERRUPTED, directory=directory)
        return HTMLResult(INTERRUPTED, warning=warning, detail=warning)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _export_failure(result, destination: Path) -> str | None:
    """Why an explicit `giraffe report --html` did not write its page (exit 4), naming the file; None when it
    wrote it, was skipped (a warning) or was interrupted (the caller exits as cancelled)."""
    from giraffe.report_html import DISCARDED, FAILED, REFUSED

    if result.status == REFUSED:
        return f"{result.detail}; pass a different --output."
    if result.status not in {FAILED, DISCARDED}:
        return None
    error = result.error
    reason = error.strerror if isinstance(error, OSError) and error.strerror else result.detail
    return f"HTML report not written to {destination}: {reason}"


async def _run(config: RunConfig, *, json_progress: bool = False, verbose: bool = False, quiet: bool = False,
               directory: Path | None = None, preflight_counts: dict[str, int] | None = None,
               live_progress: LiveProgress | None = None) -> RunReport:
    from giraffe.runner import run_suite, stop_cause_sink

    stop = StopSignal()
    interrupted = False

    def request_stop(kind):
        nonlocal interrupted
        if interrupted:
            raise KeyboardInterrupt
        interrupted = True
        stop.request(kind)

    loop = asyncio.get_running_loop()
    handlers = ExitStack()
    # A process manager sends SIGTERM; only Ctrl-C is the user's own stop.
    for sig, kind in ((signal.SIGINT, states.STOP_KIND_USER), (signal.SIGTERM, states.STOP_KIND_SHUTDOWN)):
        handler = partial(request_stop, kind)
        try:
            previous = signal.getsignal(sig)
            loop.add_signal_handler(sig, handler)
        except NotImplementedError:
            if sys.platform != "win32":
                continue
            # The Windows event loop has no signal handlers. A console interrupt
            # must still wake the loop and take the same partial-report path.
            try:
                previous = signal.signal(sig, lambda *_, handler=handler: loop.call_soon_threadsafe(handler))
            except ValueError:  # Embedded CLI running outside the main thread.
                continue
            handlers.callback(signal.signal, sig, previous)
        except RuntimeError:  # A Unix loop outside the main thread.
            continue
        else:
            handlers.callback(signal.signal, sig, previous)
            handlers.callback(loop.remove_signal_handler, sig)
    timeout_warning_counts: dict[str, int] = {}
    timeout_warning_lines: dict[str, str] = {}
    latest_timeout_warnings: dict[str, dict] = {}
    writer = adapter = sink_token = stop_cause_token = counts_token = report = None
    observe_cause = _stop_cause_observer.get()

    def record_cause(cause):
        observe_cause(cause)
        if writer is not None:
            writer.record_stop_cause(cause)

    stage_lines = None
    live = live_progress
    if live is None and not (quiet or json_progress):
        from .terminal_summary import ProgressLines

        stage_lines = ProgressLines(_console(), config, verbose=verbose)

    def progress(event: dict) -> None:
        if "request_counts" in event:
            event = {**event, "request_counts": known_request_counts(event["request_counts"])}
        if writer is not None:
            writer.progress(event)
        if event.get("event") == "run_finished":
            observe_cause(None, finished=event)
        if quiet:
            return
        if json_progress:
            _progress_print(json.dumps(event, allow_nan=False))
            return
        if event.get("event") == "timeout_warning":
            from giraffe.timeout_warning import format_timeout_warning

            payload = event["timeout_warning"]
            key, count = payload["key"], payload["timed_out"]
            latest_timeout_warnings[key] = payload
            previous = timeout_warning_counts.get(key)
            if previous is None or count >= previous * 2:
                line = format_timeout_warning(payload)
                _warn(line)
                timeout_warning_lines[key] = line
                if not timeout_warning_counts:
                    _progress_print("  Press Ctrl+C to stop; completed results are kept.")
                timeout_warning_counts[key] = count
            return
        if live is not None:
            live(event)
        else:
            stage_lines(event)

    try:
        stop_cause_token = stop_cause_sink.set(record_cause)
        options = {}
        if preflight_counts:
            options["preflight_counts"] = preflight_counts
        if directory is not None:
            from giraffe.deployment import safe_config
            from giraffe.evidence import EvidenceWriter
            from giraffe.runner import record_sink, request_counts_sink

            writer = EvidenceWriter(directory, manifest={
                "config": safe_config(config.model_dump(mode="json")), "outcome_counting_version": states.OUTCOME_COUNTING_VERSION})
            writer.request_counts_start(preflight_counts or {})
            sink_token = record_sink.set(writer.record_finished)
            counts_token = request_counts_sink.set(writer.request_counts_snapshot)
            if "scale_down" in config.checks:
                from giraffe.scale_down_control import ScaleDownFileControl
                adapter = ScaleDownFileControl(directory)
                options["on_scale_down_control"] = adapter.bind
        try:
            with ExitStack() as screen:
                if live is not None:
                    from giraffe.runner import record_sink

                    persist_record = record_sink.get()

                    def on_record(record):
                        persist_record(record)
                        live.observe_record(record)

                    screen.callback(record_sink.reset, record_sink.set(on_record))
                    screen.enter_context(live.display(sys.stdin))
                    screen.enter_context(live.keyboard(sys.stdin))
                report = await run_suite(config, progress=progress, stop_event=stop, **options)
                if live is not None:
                    live.finish(report)
        except asyncio.CancelledError as error:
            report = getattr(error, "giraffe_report", None)
            if report is not None and (counts := known_request_counts(report.observations.get("request_counts"))) is not None:
                counts["complete"] = False
                report.observations["request_counts"] = counts
            raise
        except Exception:
            if live is None or report is None:
                raise
            live.scored = False
            logger.warning("Live display could not finish. Saving the completed report.", exc_info=True)
    finally:
        if stage_lines is not None:
            stage_lines.close()
        try:
            try:
                if adapter is not None:
                    await adapter.close()
            except Exception:
                logger.exception("Scale-down status file could not be saved")
                if report is not None:
                    report.warnings.append("Scale-down control status file could not be saved; inspect report evidence.")
            finally:
                if writer is not None:
                    from giraffe.runner import record_sink, request_counts_sink
                    record_sink.reset(sink_token)
                    request_counts_sink.reset(counts_token)
                    try:
                        await asyncio.to_thread(writer.close)
                    except Exception:
                        logger.exception("CLI evidence writer could not finish")
                        if report is not None:
                            report.warnings.append("Live evidence journal could not finish; final report uses completed run state.")
                    if report is not None:
                        from giraffe.reporting import refresh_saved_observations

                        report.observations["evidence_dropped_count"] = writer.dropped_count
                        refresh_saved_observations(report)
                        if writer.dropped_count:
                            report.warnings.append(f"{writer.dropped_count} evidence records not written to evidence.jsonl")
        finally:
            stop_cause_sink.reset(stop_cause_token)
            handlers.close()
    if not quiet and not json_progress:
        from giraffe.timeout_warning import format_timeout_warning

        for target in (report.observations.get("targets", {}) if report is not None else {}).values():
            for payload in target.get("timeout_warnings", []):
                latest_timeout_warnings[payload["key"]] = payload
        for key, payload in latest_timeout_warnings.items():
            line = format_timeout_warning(payload)
            if line != timeout_warning_lines.get(key):
                _warn(line)
    if interrupted:
        # Include stops during journal finalization on the partial-report export path.
        error = asyncio.CancelledError()
        error.giraffe_report = report
        raise error
    return report


def _print_memory(resources: dict) -> None:
    def size(value):
        if value is None:
            return ("not measured on this platform" if resources.get("memory_measurement") in {"unavailable", "not measured on this platform"}
                    or resources.get("measurement_available") is False else "not recorded")
        return f"{value / 1024**3:.2f} GiB" if value >= 1024**3 else f"{value / 1024**2:.1f} MiB"

    phases = resources.get("sampled_peak_rss_bytes", {})
    growth = resources.get("sampled_peak_growth_bytes", {})
    print("Peak memory (RAM), process RSS: " + " · ".join(f"{phase}: {size(phases.get(phase))}" for phase in ("traffic", "scoring", "export")))
    print("RAM at run start: " + size(resources.get("rss_at_start_bytes")))
    print("Peak RAM growth during this run: " + " · ".join(f"{phase}: {size(growth.get(phase))}" for phase in ("traffic", "scoring")))
    limit = resources.get("memory_limit_bytes")
    print("Maximum memory (RAM growth during this run): " + ("Off (0 = off)" if limit == 0 else size(limit)))
    if resources.get("memory_limit_reached"):
        print("Memory limit exceeded; " + ("unfinished work stopped with partial results; completed checks keep their results."
              if resources.get("memory_limit_stopped_run") else "completed checks keep their results; no work was stopped."))
    print("Process lifetime peak memory (RAM): " + size(resources.get("process_peak_rss_bytes")))
    print(resources.get("sampling", "Sampling details not recorded."))


@contextmanager
def _defer_interrupts(*, already_stopped=False, restore_handlers=None, finalizing=False):
    interrupted = {"requested": False, "output_started": False}
    previous = {}
    received = int(already_stopped)

    def stop(signum, frame):
        nonlocal received
        received += 1
        if received > 1 and not finalizing:
            raise KeyboardInterrupt
        if not interrupted["output_started"]:
            interrupted["requested"] = True

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                previous[sig] = signal.signal(sig, stop)
            except ValueError:  # CLI invoked outside the main thread.
                break
        yield interrupted
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, (restore_handlers or {}).get(sig, handler))


def _main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    json_output = (bool(arguments) and arguments[0] in {"preview", "import-dataset"}) or "--json" in arguments or any(value == "--output-format=json" or (
        value == "--output-format" and index + 1 < len(arguments) and arguments[index + 1] == "json"
    ) for index, value in enumerate(arguments))
    if arguments and arguments[0] == "preview" and any(value == "--output-format=text" or (
        value == "--output-format" and index + 1 < len(arguments) and arguments[index + 1] == "text"
    ) for index, value in enumerate(arguments)):
        json_output = False
    kind = arguments[0] if arguments else "usage"
    validation_input = {}
    interrupted = None
    cancelled = None
    save_state = None
    last_saved_state = None
    directory = report = None
    latest_cause = None
    live_stop_fields = stopping_fields(None)
    interruption_finalized = False
    published = False  # report.json is durable; an interruption must not mark it interrupted (F7).
    # The report-export warning finish_interruption persists as error/error_kind. Not
    # named `warning`: _main rebinds that name in plain warning loops (planning etc.).
    export_warning = export_warning_kind = None

    def remember_cause(cause, *, finished=None):
        nonlocal latest_cause, live_stop_fields
        if finished is None:
            latest_cause = cause
            fields = stopping_fields(cause_of({"stop_cause": cause}))
        else:
            fields = {key: finished.get(key) for key in stopping_fields(None)}
        if fields != live_stop_fields or finished is not None:
            live_stop_fields = fields
            if save_state is not None and last_saved_state == states.RUN_RUNNING:
                try:
                    save_state(states.RUN_RUNNING, **fields)
                except OSError:
                    pass

    def emit(outcome: str, exit_code: int, **details) -> None:
        if directory is not None and kind in {"run", "cold-start", "try-example"} and "stop_kind" not in details:
            cause = cause_of(report) or cause_of({"stop_cause": latest_cause})
            reason = report.abort_reason if report is not None else cause.text if cause else None
            details = {**finished_fields(cause, reason), **details}

        if "request_counts" in details:
            details["request_counts"] = known_request_counts(details["request_counts"])

        def write():
            print(json.dumps({"kind": kind, "outcome": outcome, "exit_code": exit_code, **details},
                             allow_nan=False))

        if exit_code != states.EXIT_CODE_CANCELLED:
            write()
            return
        with _defer_interrupts(finalizing=True):
            for _ in range(2):
                try:
                    write()
                    break
                except (KeyboardInterrupt, asyncio.CancelledError):
                    continue
                except OSError:
                    break
            try:
                sys.stdout.flush()
            except (OSError, KeyboardInterrupt, asyncio.CancelledError):
                pass

    def finish_interruption(stop_heartbeat=None):
        nonlocal interruption_finalized
        with _defer_interrupts(finalizing=True):
            if interruption_finalized:
                return states.EXIT_CODE_CANCELLED
            interruption_finalized = True
            cause = cause_of(report) or cause_of({"stop_cause": latest_cause})
            reason = report.abort_reason if report is not None else cause.text if cause else None
            fields = finished_fields(cause, reason)
            try:
                logger.exception("CLI run stopped", extra={"giraffe_file_only": True})
            except (OSError, KeyboardInterrupt, asyncio.CancelledError):
                pass
            if stop_heartbeat is not None:
                try:
                    stop_heartbeat()
                except (OSError, KeyboardInterrupt, asyncio.CancelledError):
                    pass
            if save_state is not None and last_saved_state not in states.RUN_TERMINAL_STATES:
                try:
                    if report is not None and (published or _report_published(directory, report)):
                        recovered = bool(report.observations.get("interrupted"))
                        save_state(states.RUN_INTERRUPTED if recovered
                                   else states.RUN_COMPLETED, preserve_terminal=True,
                                   run_id=report.run_id, finished_at=report.finished_at, **fields,
                                   **({"error": export_warning, "error_kind": export_warning_kind} if export_warning else {}))
                    else:
                        save_state(states.RUN_INTERRUPTED, preserve_terminal=True,
                                   finished_at=datetime.now(timezone.utc).isoformat(), **fields)
                except (OSError, KeyboardInterrupt, asyncio.CancelledError):
                    pass
            try:
                print("Stopped.", file=sys.stderr)
            except (OSError, KeyboardInterrupt, asyncio.CancelledError):
                pass
            if json_output and not (interrupted and interrupted["output_started"]):
                emit("interrupted", states.EXIT_CODE_CANCELLED, message="Stopped.", **fields)
            return states.EXIT_CODE_CANCELLED

    def failure(errors: list[dict]) -> int:
        errors = [{**error, "message": error["message"].removeprefix("Value error, ").removeprefix("Assertion failed, ")}
                  for error in errors]
        if json_output:
            emit("error", states.EXIT_CODE_USAGE, errors=errors)
        else:
            for error in errors:
                location = ".".join(map(str, error["loc"]))
                if len(error["loc"]) == 2 and error["loc"][0] == "targets" and error["message"].startswith(
                    ("target url ", "metrics_url ", "host_metrics_url ")
                ):
                    location = ""
                _say(f"giraffe: {location + ': ' if location else ''}{error['message']}")
        return states.EXIT_CODE_USAGE

    try:
        reject_removed_command(arguments)
        args = parser().parse_args(arguments)
        if hasattr(args, "output_format"):
            json_output = args.output_format == "json"
        kind = "baseline.save" if args.command == "baseline" else args.command
        if args.command == "idle-unload":
            from giraffe.idle_unload import observe
            from giraffe.measurement_text import idle_unload_lines
            from giraffe.terminal_summary import Terminal

            result = observe(args.state_file, model=args.model, idle_timeout=args.idle_timeout,
                             observe_for=args.observe_for, min_release_bytes=args.min_release_bytes)
            exit_code = states.EXIT_CODES[result["outcome"]]
            if json_output:
                emit(result["outcome"], exit_code, result=result)
            else:
                print(Terminal(sys.stdout).render(idle_unload_lines(result)))
            return exit_code
        if args.command == "score-reply":
            from giraffe.measurement_text import reply_plan_lines, reply_score_lines
            from giraffe.reply_scoring import ScoreConfig, score_plan, score_reply
            from giraffe.terminal_summary import Terminal

            validation_input = load_configuration(args.config, preserve_json_text=True)
            scoring = ScoreConfig.model_validate(validation_input)
            if args.preview:
                plan = score_plan(scoring)
                if json_output:
                    emit("preview", 0, request_plan=plan)
                else:
                    print(Terminal(sys.stdout).render(reply_plan_lines(plan)))
                return 0
            result = asyncio.run(score_reply(scoring))
            exit_code = 0 if result["status"] == "measured" else states.EXIT_CODES["inconclusive"]
            if json_output:
                emit(result["status"], exit_code, report=result)
            else:
                print(Terminal(sys.stdout).render(reply_score_lines(result)))
            return exit_code
        if args.command == "compare-models":
            from giraffe.measurement_text import paired_model_lines, paired_plan_lines
            from giraffe.paired_models import MAX_ROUNDS, compare_models, comparison_config, comparison_plan

            if not 1 <= args.rounds <= MAX_ROUNDS:
                raise UsageError(f"--rounds must be from 1 to {MAX_ROUNDS} (got {args.rounds}).")
            validation_input = load_configuration(args.config)
            if args.request_pack_file is not None:
                embed_request_pack_file(validation_input, args.request_pack_file)
            config = comparison_config(validation_input)
            if args.preview:
                plan = comparison_plan(config, args.rounds)
                if json_output:
                    emit("preview", 0, request_plan=plan)
                else:
                    _print_wrapped(paired_plan_lines(plan))
                return 0
            result = asyncio.run(compare_models(
                config, args.rounds, on_round=lambda number: _say(f"Round {number} of {args.rounds} finished."),
                on_server_message=_target_server_said))
            exit_code = (states.EXIT_CODE_CANCELLED if result["interrupted"]
                         else 0 if result["status"] == "measured" else states.EXIT_CODES["inconclusive"])
            if json_output:
                emit("interrupted" if result["interrupted"] else result["status"], exit_code, report=result)
            else:
                _print_wrapped(paired_model_lines(result))
            return exit_code
        if args.command == "mark-scale-down":
            from giraffe.scale_down_control import submit_marker
            result = submit_marker(args.run_dir, event_id=args.event_id, replica_id=args.replica_id,
                                   source=args.source, operator_at=args.operator_at, wait_seconds=args.wait_seconds)
            exit_code = {"accepted": 0, "rejected": 1, "submitted_without_acknowledgment": 2}[result["outcome"]]
            if json_output:
                emit(result["outcome"], exit_code, acknowledgment=result["acknowledgment"])
            else:
                messages = {"accepted": "Removal marker accepted by the active run.",
                    "rejected": "Removal marker rejected by the active run.",
                    "submitted_without_acknowledgment": "Marker submitted without acknowledgment; inspect run status before retrying."}
                print(messages[result["outcome"]])
                if result["acknowledgment"] and result["acknowledgment"].get("reason"):
                    print(result["acknowledgment"]["reason"])
            return exit_code
        if args.command == "init":
            from giraffe.init_config import write_config
            write_config(args.output, engine=args.engine, url=args.url, model=args.model, force=args.force)
            print(f"Configuration: {args.output}")
            return 0
        if args.command == "sglang-traces":
            from giraffe.sglang_traces import serve
            serve(args.output, args.port)
            return 0
        if args.command == "describe":
            from giraffe.capabilities import capabilities

            print(json.dumps(capabilities(), allow_nan=False))
            return 0
        if args.command == "validate":
            validation_input = load_configuration(args.config)
            if args.request_pack_file is not None:
                embed_request_pack_file(validation_input, args.request_pack_file)
            config = RunConfig.model_validate(validation_input)
            from giraffe.fixtures import custom_fixtures_used, load_custom_fixtures
            if custom_fixtures_used(config):
                # The file run would load: its errors surface here with run's message.
                load_custom_fixtures(config.custom_fixtures)
            from giraffe.planning import request_plan
            from giraffe.latency import load_observations

            plan = request_plan(config, observations=load_observations(args.runs_dir or Path("runs"), config))
            if plan["errors"]:
                raise ValueError(plan["errors"][0]["msg"])
            warnings = plan["warnings"]
            if json_output:
                emit("success", 0, config=without_pack_images(config.model_dump(mode="json")), warnings=warnings)
            else:
                print("Configuration is valid. No traffic was sent.")
                print("Targets: " + ", ".join(target.name for target in config.targets))
                print("Checks: " + ", ".join(config.checks))
                print(f"Maximum requests: {format(config.max_requests, ',') if config.max_requests is not None else 'Not set'}")
                if config.request_source == "request_pack" and config.request_pack is not None:
                    print(f"Request pack: {len(config.request_pack.cases)} cases")
                for warning in warnings:
                    print(f"Warning: {warning}")
                if args.show_config:
                    print(json.dumps(without_pack_images(config.model_dump(mode="json")), indent=2, allow_nan=False))
            return 0
        if args.command == "preview":
            from giraffe.request_pack import pack_preview
            from giraffe.planning import request_plan
            from giraffe.latency import load_observations
            from giraffe.open_files import open_file_guard

            validation_input = load_configuration(args.config)
            if args.request_pack_file is not None:
                embed_request_pack_file(validation_input, args.request_pack_file)
            config = ConfigDraft.model_validate(validation_input)
            preview = pack_preview(config)
            plan = request_plan(config, pack_details=preview,
                                observations=load_observations(args.runs_dir or Path("runs"), config))
            guard = open_file_guard(config)
            plan["open_files"] = guard
            plan["resource_issues"] = ([dict(issue, blocking=True) for issue in guard["errors"]]
                                       + [dict(issue, blocking=False) for issue in guard["warnings"]])
            plan["resource_warnings"] = guard["warnings"]
            plan["warnings"].extend(item["msg"] for item in guard["warnings"])
            if args.output_format == "json":
                print(json.dumps({"config": without_pack_images(config.model_dump(mode="json")),
                                  "request_pack_preview": preview, "request_plan": plan}, allow_nan=False))
            else:
                print("Configuration preview. No traffic was sent.")
                print("Targets: " + ", ".join(target.name for target in config.targets))
                print("Checks: " + ", ".join(config.checks))
                if "knee" in config.checks:
                    row = next(row for row in plan["rows"] if row["id"] == "knee")
                    print(f"{row['title']} · {row['summary']} Request count and duration are adaptive.")
                    duration = config.max_duration_seconds
                    print("Maximum duration: " + (f"{duration:g} s" if duration is not None else "Not set"))
                if counts := plan.get("known_target_counts"):
                    print("Known requests by target: " + ", ".join(f"{name}: {count:,}" for name, count in counts.items()))
                elif plan["known_per_target"] or "knee" not in config.checks:
                    print(f"Known requests per target: {plan['known_per_target']:,}")
                print(f"Maximum requests: {format(config.max_requests, ',') if config.max_requests is not None else 'Not set'}")
                for warning in plan["warnings"]:
                    print(f"Warning: {warning}")
            return 0
        if args.command == "questions":
            from giraffe.question_stack import stack_details, stack_text

            validation_input = load_configuration(args.config)
            if args.request_pack_file is not None:
                embed_request_pack_file(validation_input, args.request_pack_file)
            config = ConfigDraft.model_validate(validation_input)
            cases = config.request_pack.cases if config.request_pack is not None else []
            case = next((case for case in cases if case.fixture_id == args.fixture_id), None)
            if case is None:
                raise ValueError(f"No saved question with ID {args.fixture_id!r}"
                                 + ("" if cases else "; the configuration has no saved questions"))
            print(json.dumps(stack_details(case), ensure_ascii=False, allow_nan=False)
                  if json_output else stack_text(case))
            return 0
        if args.command == "import-dataset":
            from giraffe.dataset_import import preview_dataset, read_dataset

            result = preview_dataset(read_dataset(args.file), args.file.suffix.lower().lstrip("."),
                                     input_field=args.input_field, expected_field=args.expected_field,
                                     scorer=args.scorer)
            print(json.dumps(result, allow_nan=False))
            return states.EXIT_CODE_USAGE if result["errors"] else 0
        if args.command == "storage":
            from giraffe.storage import storage_summary

            result = storage_summary(args.runs_dir, limits=_storage_limits(args), auto_cleanup=_auto_cleanup_policy(args))
            if json_output:
                print(json.dumps(result, allow_nan=False))
            else:
                print(f"Saved runs on disk: {_disk_size(result['runs_bytes'])}")
                print(f"Baselines on disk: {_disk_size(result['baselines_bytes'])}; "
                      f"{_disk_size(result['baselines_shared_bytes'])} shared with source run")
                print(f"Automatic cleanup: {json.dumps(result['auto_cleanup']) if result['auto_cleanup'] else 'off'}")
                print(f"Free disk: {_disk_size(result['free_bytes'])}")
                for name, value in result["limits"].items():
                    print(f"{name}: {_disk_size(value) if value else 'disabled'}")
                for row in result["runs"]:
                    protection = f"; protected: {row['protected_reason']}" if row["protected"] else ""
                    recovery = row["recovery"]
                    recovery = ("" if recovery["state"] == states.RECOVERY_NONE else
                                f"; recovery: {recovery['state']} ({recovery['attempts']}/{recovery['max_attempts']}"
                                " failed attempts)")
                    print(f"  {row['id']}: {_disk_size(row['bytes'])} on disk{protection}{recovery}")
            return 0
        if args.command == "cleanup":
            from giraffe.storage import apply_cleanup, cleanup_plan

            criteria = {name: getattr(args, name) for name in
                        ("older_than_days", "keep_latest", "max_total_bytes")}
            plan = cleanup_plan(args.runs_dir, **criteria)
            count = len(plan["candidates"])
            print(f"Cleanup preview: {count} {'run' if count == 1 else 'runs'}, {_disk_size(plan['bytes_freed'])} on disk")
            days, latest = criteria["older_than_days"], criteria["keep_latest"]
            reasons = {"older_than_days": f"Older than {days} {'day' if days == 1 else 'days'}",
                       "keep_latest": "Beyond the newest run" if latest == 1 else f"Beyond the newest {latest} runs",
                       "max_total_bytes": f"Oldest first to reach {_disk_size(criteria['max_total_bytes'] or 0)} on disk"}
            for row in plan["candidates"]:
                reason = row.get("criterion", row.get("criteria", "selected"))
                reason = "; ".join(reasons.get(key, key) for key in reason.split(", "))
                print(f"  {row['id']}: {_disk_size(row['bytes'])} on disk; "
                      f"{row['started_at']}; {reason}")
            for row in plan["protected"]:
                print(f"  Protected {row['id']}: {row['protected_reason']}")
            if args.yes:
                result = apply_cleanup(args.runs_dir, [row["id"] for row in plan["candidates"]], **criteria)
                count = len(result["deleted"])
                print(f"Deleted {count} {'run' if count == 1 else 'runs'}, freed {_disk_size(result['bytes_freed'])} on disk.")
                if result["skipped"]:
                    print(f"Skipped {len(result['skipped'])}:")
                for row in result["skipped"]:
                    print(f"  {row['id']} — {row['reason']}")
            else:
                print("No runs deleted. Use --yes to delete these candidates.")
            return 0
        if args.command == "keep":
            from giraffe.storage import set_kept

            set_kept(args.run_dir, not args.off)
            print(f"{args.run_dir}: {'manual cleanup protection removed' if args.off else 'kept; protected from cleanup'}")
            return 0
        if args.command in {"ui", "web"}:
            if not 1 <= args.port <= 65535:
                raise ValueError("Port must be between 1 and 65535")
            defaults = None
            if args.config:
                defaults = RunConfig.model_validate(load_configuration(args.config)).model_dump(mode="json")
                defaults["restart_target"] = None
            import uvicorn
            from giraffe.web import HTTP_SHUTDOWN_SECONDS, create_app

            with socket.socket(socket.AF_INET6 if ":" in args.host else socket.AF_INET, socket.SOCK_STREAM) as listener:
                bind_option = getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR)
                listener.setsockopt(socket.SOL_SOCKET, bind_option, 1)
                try:
                    listener.bind((args.host, args.port))
                    listener.listen(128)
                except OSError as error:
                    if error.errno == errno.EADDRINUSE:
                        raise ValueError(f"port {args.port} is in use; choose another with --port") from None
                    raise
                token = secrets.token_urlsafe(32)
                app = create_app(runs_dir=args.runs_dir, defaults=defaults,
                                 token=token, host=args.host, port=args.port, allow_restart_command=args.allow_restart_command,
                                 auto_cleanup=_auto_cleanup_policy(args), **_storage_limits(args))
                try:
                    loopback = ipaddress.ip_address(args.host).is_loopback
                except ValueError:
                    loopback = args.host.lower() == "localhost"
                if not loopback:
                    print("Warning: UI is listening beyond loopback; anyone with the access link can control runs. "
                          "Use a trusted network.", file=sys.stderr)
                link_host = "localhost" if args.host in {"0.0.0.0", "::"} else args.host
                url_host = f"[{link_host}]" if ":" in link_host else link_host
                access_url = f"http://{url_host}:{args.port}/?token={token}"
                print(f"Giraffe UI: {access_url} — open in your browser\n"
                      f"Local runs: {args.runs_dir.resolve()}\n"
                      "Review the plan, then choose Launch.", flush=True)
                server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning",
                                                       timeout_graceful_shutdown=HTTP_SHUTDOWN_SECONDS))
                try:
                    server.run(sockets=[listener])
                except KeyboardInterrupt:
                    print("\nGiraffe UI stopped.")
            return 0
        if args.command == "report":
            from .summary_model import user_task_results

            if args.output and not args.html:
                raise ValueError("--output requires --html")
            deferred: list[OSError] = []
            tasks = user_task_results(args.task_result or [])
            report = _report_for_render(args.run_dir, deferred, task_results=tasks)
            directory = args.run_dir if args.run_dir.is_dir() else args.run_dir.parent
            html_path = None
            from giraffe.report_html import (INTERRUPTED, companion_html, default_html_path, output_collision,
                                              record_html_warning)
            source = args.run_dir / "report.json" if args.run_dir.is_dir() else args.run_dir
            destination = args.output or default_html_path(args.run_dir)
            if collision := output_collision({"--junit": args.junit, "--summary-md": args.summary_md,
                                              "HTML": destination if args.html else None},
                                             {"the report being read": source, **_run_records(args.run_dir)}):
                raise ValueError(collision)
            # A run recovered just now gets its page once, like every finished run; a page that is not
            # written (its report.html not safe to replace, say) leaves the run a warning, as after a run.
            recovered_page = not args.html and getattr(report, "_recovered_now", False)
            if tasks and (args.html or recovered_page or args.junit):
                _warn("HTML (--html) and JUnit (--junit) omit user-supplied task results. "
                      "Use --summary-md PATH to save them with endpoint checks.")
            if args.html or recovered_page:
                result = _write_report_html(
                    directory, max_run_storage=_saved_run_storage_limit(report),
                    output=destination if args.html else None, chosen=args.output is not None,
                    source=args.run_dir if args.run_dir.is_file() else None)
                html_path = result.path
                if args.html and (not_written := _export_failure(result, destination)):
                    raise ValueError(not_written)
                if args.html and result.status == INTERRUPTED:  # Ctrl-C stops the export the user asked for
                    _say(f"giraffe: HTML report not written to {destination} (interrupted).")
                    return states.EXIT_CODE_CANCELLED
                if result.warning:
                    _warn(result.warning)
                    if recovered_page:
                        record_html_warning(directory, result.warning)
                elif args.html:
                    print(f"HTML: {html_path.resolve()}")  # written, even if the metadata update fails
                    if not deferred:
                        _defer(deferred, _reconcile, args.run_dir)  # clears its warning (F11)
            # The file actually opened: a run directory's report.json, or the report file given, whatever its name.
            json_path = directory / "report.json" if args.run_dir.is_dir() else args.run_dir
            if html_path is None and args.run_dir.is_dir():
                html_path = companion_html(json_path)
            _ci_outputs(report, args, json_path, html_path, directory, task_results=tasks)
            _print_result(report, json_path, html_path, {}, directory=directory, verbose=args.verbose, task_results=tasks)
            if deferred:
                raise deferred[0]  # exit 4 after every output above was written
            return 0
        if args.command in {"export", "inspect"}:
            from giraffe.reporting import reproduction_export, _retained
            report = _retained(load_report(args.report))
            if args.command == "export":
                value = reproduction_export(report)
            else:
                from giraffe.launch_settings import comparison_warnings

                # Apply the display fallback to the retained copy of the comparison.
                targets = (report.baseline or {}).get("targets")
                if isinstance(targets, list):
                    for target in targets:
                        diff = target.get("configuration_diff") if isinstance(target, dict) else None
                        if not isinstance(diff, dict) or "launch_comparison" in diff:
                            continue
                        warnings = comparison_warnings(diff)
                        if warnings:
                            diff["launch_comparison"] = {
                                "status": "whole_field", "settings": [], "warnings": warnings}
                value = {
                    "run_id": report.run_id, "observations": report.observations, "baseline": report.baseline,
                    "performance": report.performance, "conditions": report.conditions,
                    "workload_selection": report.manifest.get("workload_selection", {})}
            print(json.dumps(value, indent=2, allow_nan=False))
            return 0
        if args.command == "compare":
            from giraffe.answer_changes import answer_change_targets
            from giraffe.baselines import resolve_reference
            from giraffe.reporting import compare_baseline, comparison_summary, comparison_target_for_display

            path, reference = resolve_reference(args.baseline, args.baseline_name, args.runs_dir)
            current = load_report(args.report)
            baseline = load_report(path, follow_symlinks=reference is None)
            if current.observations.get("interrupted") or baseline.observations.get("interrupted"):
                raise ValueError("Choose two completed runs to compare")
            if current.run_id == baseline.run_id:
                raise ValueError("Choose a baseline from a different run")
            compared = compare_baseline(current, baseline)
            if reference:
                compared.baseline.update(saved_baseline_id=reference["id"], saved_baseline_name=reference["name"])
            summary = comparison_summary(compared)
            status = summary["comparison_status"]
            exit_code = states.EXIT_CODES[status]
            targets = compared.baseline.get("targets", [])
            host_memory = {target.get("target"): target.get("host_memory") for target in targets}
            prefill_rates = {target["target"]: rates for target in targets if "prefill_rates" in target
                             and (rates := comparison_target_for_display(target).get("prefill_rates"))}
            answer_targets = answer_change_targets(compared.baseline)
            token_comparisons = {target["target"]: target["token_comparison"] for target in targets
                                 if "token_comparison" in target}
            if json_output:
                details = {"prefill_rates": prefill_rates} if prefill_rates else {}
                if answer_targets:
                    details["answer_changes"] = answer_targets
                if token_comparisons:
                    details["token_comparison"] = token_comparisons
                emit(status, exit_code, run_id=current.run_id, comparison=summary, host_memory=host_memory, **details)
            else:
                from giraffe.summary_text import (answer_change_lines, host_memory_comparison_lines,
                                                  prefill_comparison_lines, token_comparison_lines)
                from giraffe.terminal_summary import Terminal

                print(f"Baseline ({summary['reference']['name']}): {summary['reference']['acceptance']}")
                print(f"Current ({current.run_id}): {summary['current_acceptance']}")
                for sentence in summary.get("load_levels", []):
                    print(sentence)
                print(f"Comparison: {status}. {summary['reason']}")
                if improvement := summary.get("improvement"):
                    print(improvement)
                if answer_targets:
                    print(Terminal(sys.stdout).render(
                        [f"{'  ' * indent}{line}" for indent, line in answer_change_lines(answer_targets)]))
                for name, rates in prefill_rates.items():
                    for indent, line in prefill_comparison_lines(rates, name if len(targets) > 1 else None):
                        print(f"{'  ' * indent}{line}")
                for name, comparison in token_comparisons.items():
                    for indent, line in token_comparison_lines(comparison, name if len(targets) > 1 else None):
                        print(f"{'  ' * indent}{line}")
                for name, comparison in host_memory.items():
                    lines = host_memory_comparison_lines(comparison)
                    if lines and len(host_memory) > 1:
                        print(f"{name}:")
                    for line in lines:
                        print(f"  {line}" if len(host_memory) > 1 else line)
            return exit_code
        if args.command == "recheck":
            from giraffe.measurement_text import recheck_lines
            from giraffe.terminal_summary import Terminal

            try:
                saved = load_report(args.report)
            except (ValidationError, AttributeError, KeyError, TypeError, OverflowError):
                raise ValueError(f"{report_file(args.report)} is not a supported run report. Choose an original report.json.") from None
            try:
                if args.min_correctness is not None:
                    from giraffe.answer_evaluation import recheck_correctness

                    result = recheck_correctness(saved, target=args.target, min_correctness=args.min_correctness)
                else:
                    from giraffe.first_answer import recheck_first_answer

                    result = recheck_first_answer(saved, target=args.target, first_output_ms=args.first_output_ms)
            except (ValidationError, AttributeError, KeyError, TypeError, OverflowError):
                raise ValueError("The saved evidence is invalid for recheck.") from None
            if json_output:
                emit("success", 0, **result)
            else:
                print(Terminal(sys.stdout).render(recheck_lines(result)))
            return 0
        if args.command == "experiment":
            pairs = [(order, a, b) for order, a, b in args.pair]
            for order, _, _ in pairs:
                if order not in {"AB", "BA"}:
                    raise UsageError(f"--pair order must be AB or BA (got {order!r}); give the A report before the B report.")
            from giraffe.experiments import compare_pairs
            from giraffe.measurement_text import experiment_lines

            result = compare_pairs(pairs, target=args.target, point_id=args.point)
            if json_output:
                emit("success", 0, **result)
            else:
                _print_wrapped(experiment_lines(result))
            return 0
        if args.command == "baseline":
            source = report_file(args.report)
            if args.name is not None:
                from giraffe.baselines import save_named_baseline

                saved = save_named_baseline(args.runs_dir, source, args.name, replace=args.replace,
                                            follow_symlinks=True)
                if json_output:
                    emit("success", 0, baseline=saved)
                else:
                    print(f"Saved baseline {saved['name']} ({saved['overall']}) in {args.runs_dir}")
            else:
                from giraffe.reporting import save_baseline_report

                report = load_report(source)
                try:
                    save_baseline_report(source, args.destination, replace=args.replace, report=report, portable=True)
                except FileExistsError:
                    raise ValueError(f"Baseline already exists: {args.destination}; use --replace to overwrite it") from None
                if json_output:
                    emit("success", 0, run_id=report.run_id, destination=str(args.destination.resolve()))
                else:
                    print(f"Saved baseline {report.run_id} ({report.overall}): {args.destination.resolve()}")
            return 0
        if getattr(args, "lmcache_events", None):
            from .lmcache_evidence import check_capture_path
            check_capture_path(args.lmcache_events)
        reference = None
        if args.command == "try-example":
            from giraffe.dataset_import import try_example_config

            validation_input = load_configuration(args.config)
            opened = {"the --config file": args.config}
            config = try_example_config(ConfigDraft.model_validate(validation_input),
                                        args.fixture_id, args.target_name)
            baseline = None
        else:
            # Every file the run reads, exactly as its loader opened it: the output check below never
            # resolves an input again, so a file that appears after the read (recovery) cannot redirect it.
            opened: dict[str, Path] = {}
            config = configuration(args, opened=opened)
            baseline = None
            if args.baseline is not None or args.baseline_name is not None:
                from giraffe.baselines import resolve_reference

                baseline_file, reference = resolve_reference(args.baseline, args.baseline_name, args.runs_dir or Path("runs"))
                opened["the --baseline report"] = baseline_file
                baseline = load_report(baseline_file, follow_symlinks=reference is None)
        runs_root = getattr(args, "runs_dir", None) or Path("runs")
        directory = args.output or runs_root / datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S.%fZ"
        )
        policy = _auto_cleanup_policy(args)
        if policy and directory.resolve().parent != runs_root.resolve():
            raise ValueError("Automatic cleanup requires an explicit --runs-dir and --output directly inside it; "
                             "without --runs-dir, --output must be inside the default runs directory")
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"Output directory is not empty: {directory}; choose a new directory")
        if getattr(args, "lmcache_events", None):
            opened["--lmcache-events"] = args.lmcache_events
        from giraffe.report_html import output_collision
        # Nothing this run writes may be a file it read: checked before any output is written.
        if collision := output_collision({"report JSON": directory / "report.json",
                                          "HTML": None if getattr(args, "no_html", False) else directory / "report.html",
                                          "--junit": getattr(args, "junit", None),
                                          "--summary-md": getattr(args, "summary_md", None),
                                          "--save-config": getattr(args, "save_config", None)}, opened):
            raise ValueError(collision)
        if getattr(args, "save_config", None):
            args.save_config.write_text(json.dumps(config.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
        from giraffe.storage import check_start

        check_start(directory.parent, _storage_limits(args))
        from giraffe.planning import request_plan
        from giraffe.preflight import PreflightError, check_target
        from giraffe.latency import load_observations

        plan = request_plan(config, observations=load_observations(runs_root, config))
        if plan["errors"]:
            raise ValueError(plan["errors"][0]["msg"])

        warnings = []
        guard = None
        if args.command in {"run", "cold-start", "try-example"}:
            from giraffe.open_files import open_file_guard

            guard = open_file_guard(config, raise_limit=True)
            if guard["errors"]:
                return _blocked_before_start(config, args, directory, emit if json_output else None,
                                             "open_file_limit", guard["errors"][0]["msg"], errors=guard["errors"])
            warnings.extend(item["msg"] for item in guard["warnings"])
            for item in guard["warnings"]:
                _warn(item["msg"])
        from giraffe.local_tokenizer import TokenizerUnavailable, ensure_tokenizers
        try:
            asyncio.run(ensure_tokenizers(config))
        except TokenizerUnavailable as error:
            return _blocked_before_start(config, args, directory, emit if json_output else None,
                                         "tokenizer_unavailable", str(error))
        # Explicit identity probes must not spend or require shared credentials
        # before measuring their own gateway policy and attribution evidence.
        from giraffe.identities import gateway_identities_only
        gateway_only = gateway_identities_only(config.checks)
        preflight_targets = [target for target in config.targets
                             if not gateway_only or config.restart_target == target.name]
        preflight_counts: dict[str, int] = {}
        gpu_block = None
        if args.command == "run" and not args.skip_preflight and preflight_targets:
            from giraffe.deployment import preparation_residency
            config._preparation_residency = asyncio.run(preparation_residency(config))
            # The connection test itself can load a model. Measure the whole suite first
            # and let the normal report writer persist even a blocked starting state.
            if any(target.starting_gpu_memory for target in config.targets):
                from giraffe.starting_gpu_memory import check_starting_gpu_memory, starting_gpu_memory_block

                config._preflight_gpu_memory = asyncio.run(check_starting_gpu_memory(config))
                gpu_block = starting_gpu_memory_block(config._preflight_gpu_memory)

            async def preflight():
                for target in preflight_targets:
                    try:
                        result = await check_target(target, config)
                        preflight_counts[target.name] = result["inference_requests_sent"]
                    except PreflightError as error:
                        preflight_counts[target.name] = error.inference_requests_sent
                        if error.blocking:
                            return (target.name, str(error).rstrip(". ") + ". Use --skip-preflight to run anyway.",
                                    error.server_message)
                        warning = f"preflight for {target.name}: {str(error).rstrip('. ')}; continuing."
                        warnings.append(warning)
                        _warn(warning)
                        _server_said(error.server_message)
                return None

            blocked = None if gpu_block else asyncio.run(preflight())
            if blocked:
                target, message, server_message = blocked
                return _blocked_before_start(config, args, directory, emit if json_output else None,
                                             "preflight_failed", message, target=target,
                                             server_message=server_message)
        if (args.command == "run" and not args.skip_preflight and not gpu_block
                and {"load", "prefill"}.intersection(config.checks)):
            from giraffe.deployment import probe_context_windows
            windows = asyncio.run(probe_context_windows(config))
            config._preflight_context_windows = windows
            plan = request_plan(config, observations=load_observations(runs_root, config), context_windows=windows)
        planning_warnings = plan["warnings"]
        _announce_plan_warnings(plan, verbose=getattr(args, "verbose", None))
        warnings = planning_warnings + warnings
        directory.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now(timezone.utc).isoformat()
        invocation_id = secrets.token_hex(16)

        def save_state(state: str, *, preserve_terminal: bool = False, **details) -> None:
            nonlocal last_saved_state
            from giraffe.reporting import _atomic_write
            from giraffe.storage import process_identity, read_run_metadata, run_lock, write_metadata_unless

            with run_lock(directory):
                # Strict: an unreadable file raises instead of being replaced (fields lost).
                saved = read_run_metadata(directory / ".web.json")
                states.check_run_transition(last_saved_state, state)
                contents = json.dumps(
                    {"id": directory.name, "state": state, "started_at": started_at,
                     "invocation_id": invocation_id,
                     **({"latency_summary": saved["latency_summary"]} if "latency_summary" in saved else {}),
                     "owner_pid": os.getpid(), "owner_host": socket.gethostname(),
                     "owner_process_identity": process_identity(os.getpid()),
                     **({"heartbeat_at": datetime.now(timezone.utc).isoformat()}
                        if state in states.RUN_OWNED_STATES else {}), **details}, allow_nan=False, separators=(",", ":")) + "\n"
                if preserve_terminal and not write_metadata_unless(directory, json.loads(contents), lambda current: (
                    current.get("invocation_id") == invocation_id
                    and current.get("state") in states.RUN_TERMINAL_STATES
                )):
                    return
                if not preserve_terminal:
                    _atomic_write(directory / ".web.json", contents)
                last_saved_state = state

        save_state(states.RUN_RUNNING)
        if not getattr(args, "quiet", False):
            from .terminal_summary import run_header_lines

            console = _console()
            console.write(run_header_lines(config, console.term), separate=True)
        from giraffe.reporting import _retained, compare_baseline, report_write_warning, save_failure_summary, write_report

        cancelled = None
        live = None

        async def run_with_partial_report():
            nonlocal interrupted, live
            cancellation = None
            try:
                control = {"directory": directory}
                if (args.command == "run" and not (json_output or args.quiet or args.verbose)
                        and sys.stderr.isatty() and sys.stdout.isatty()
                        and os.environ.get("TERM") != "dumb" and not os.environ.get("CI")):
                    from .live_progress import LiveProgress

                    live = LiveProgress(sys.stderr, config)
                    control["live_progress"] = live
                if preflight_counts:
                    control["preflight_counts"] = preflight_counts
                report = await (_run(config, quiet=True, **control) if getattr(args, "quiet", False) else
                                _run(config, json_progress=True, **control) if json_output else
                                _run(config, verbose=True, **control) if getattr(args, "verbose", False) else _run(config, **control))
            except asyncio.CancelledError as error:
                report = getattr(error, "giraffe_report", None)
                if report is None:
                    raise
                cancellation = error
            # Protect the finished report before asyncio.run tears down its loop.
            # Restore the caller's handlers, rather than asyncio.Runner's temporary SIGINT handler.
            interrupted = finalization.enter_context(_defer_interrupts(
                already_stopped=cancellation is not None, restore_handlers=run_handlers))
            return report, cancellation

        with ExitStack() as finalization:
            with run_logging(directory), _heartbeat(directory / ".web.json") as stop_heartbeat:
                try:
                    run_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
                    observer_token = _stop_cause_observer.set(remember_cause)
                    try:
                        report, cancelled = asyncio.run(run_with_partial_report())
                    finally:
                        _stop_cause_observer.reset(observer_token)
                    from giraffe.invocation import cli_invocation
                    report.manifest["invocation"] = cli_invocation(arguments)
                    if getattr(args, "lmcache_events", None) and cancelled is None:
                        from .lmcache_evidence import attach_lmcache_events
                        attach_lmcache_events(report, args.lmcache_events)
                    if guard is not None:
                        report.manifest["open_files"] = guard
                    if baseline:
                        report = compare_baseline(report, baseline)
                        if reference:
                            report.baseline.update(saved_baseline_id=reference["id"], saved_baseline_name=reference["name"])
                except (KeyboardInterrupt, asyncio.CancelledError):
                    return finish_interruption(stop_heartbeat)
                except BaseException as error:
                    logger.exception("CLI run could not finish")
                    stop_heartbeat()
                    cause = cause_of(report) or cause_of({"stop_cause": latest_cause})
                    reason = report.abort_reason if report is not None else cause.text if cause else None
                    try:
                        save_state(states.RUN_ERROR, finished_at=datetime.now(timezone.utc).isoformat(),
                                   error=f"Run could not finish ({type(error).__name__}).",
                                   error_kind=states.ERROR_KIND_RUN_FAILED,
                                   **finished_fields(cause, reason))
                    except OSError:
                        pass
                    raise
                sampler = PhaseSampler("export")
                resources = dict(report.observations.get("resources", {}))

                def export_resources() -> dict:
                    resources["sampled_peak_rss_bytes"] = {
                        **resources.get("sampled_peak_rss_bytes", {}), **sampler.peaks}
                    resources["sampling"] = SAMPLING
                    if not resources.get("memory_measurement"):
                        resources["memory_measurement"] = "measured" if sampler.peaks.get("export") is not None else "unavailable"
                    return resources

                try:
                    with sampler:
                        json_path = write_report(report, directory, max_run_storage=args.max_run_storage,
                                                 **({"preserve_evidence": True} if "scale_down" in config.checks else {}))
                        html_path = None
                    published = True
                except OSError as error:
                    logger.exception("CLI report export failed")
                    export_resources()
                    if getattr(error, "json_complete", False):
                        published = True
                        export_warning = report_write_warning(error)
                        export_warning_kind = states.ERROR_KIND_REPORT_CLEANUP
                        warnings.append(export_warning)
                        json_path, html_path = directory / "report.json", None
                        _warn(export_warning)
                    else:
                        stop_heartbeat()
                        message = save_failure_summary(report, directory, error)
                        try:
                            save_state(states.RUN_ERROR, error=message, error_kind=states.ERROR_KIND_REPORT_UNSAVED, run_id=report.run_id, finished_at=report.finished_at,
                                       progress={"completed": len(report.requests)}, resources=resources,
                                       **finished_fields(cause_of(report), report.abort_reason))
                        except OSError:
                            pass
                        if json_output:
                            emit("error", states.EXIT_CODE_USAGE, run_id=report.run_id, message=message, request_counts=report.observations.get("request_counts"), resources=resources,
                                 **finished_fields(cause_of(report), report.abort_reason))
                        else:
                            _say(f"giraffe: {message}")
                            if getattr(args, "verbose", False) and not getattr(args, "quiet", False):
                                _print_memory(resources)
                        return states.EXIT_CODE_USAGE
            export_resources()
            if interrupted["requested"]:
                cancelled = asyncio.CancelledError()
            from giraffe.storage import automatic_cleanup, report_identity, update_metadata

            policy = _auto_cleanup_policy(args)
            metadata_saved = True
            # In the same write as the final state: listings, storage and cleanup trust this
            # unchanged report.json without parsing it (storage.report_ownership).
            identity = report_identity(directory / "report.json")
            try:
                save_state(states.RUN_COMPLETED, run_id=report.run_id, finished_at=report.finished_at, **finished_fields(cause_of(report), report.abort_reason),
                           **({"report_identity": identity} if identity is not None else {}),
                           **({"error": export_warning, "error_kind": export_warning_kind} if export_warning else {}), resources={
                    "sampled_peak_rss_bytes": dict(sampler.peaks), "sampling": resources["sampling"],
                    "memory_measurement": "measured" if sampler.peaks.get("export") is not None else "unavailable"})
            except OSError as error:
                metadata_saved = False
                # A separate notice: export_warning/export_warning_kind stay the export result that an
                # interruption still persists as error/error_kind.
                notice = f"Run completed, but run metadata could not be saved ({error.strerror or type(error).__name__})."
                warnings.append(notice)
                _warn(notice)
            if not getattr(args, "no_html", False) and json_path.is_file() and not (directory / "summary.json").exists():
                page = _write_report_html(
                    directory, max_run_storage=args.max_run_storage,
                    progress_at=None if json_output or getattr(args, "quiet", False) else
                    (datetime.now(timezone.utc) - datetime.fromisoformat(started_at)).total_seconds())
                html_path, html_warning = page.path, page.warning
                if html_warning:
                    warnings.append(html_warning)
                    _warn(html_warning)
                    if metadata_saved:
                        from giraffe.report_html import record_html_warning
                        record_html_warning(directory, html_warning)
            cleanup_result = None
            if policy and cancelled is None:
                try:
                    cleanup_result = automatic_cleanup(runs_root, policy, active_id=directory.name,
                                                       stop_requested=lambda: interrupted["requested"])
                except OSError as error:
                    cleanup_result = {"deleted": [], "error": str(error)}
                for identifier in cleanup_result["deleted"]:
                    if not json_output and not getattr(args, "quiet", False):
                        print(f"Automatic cleanup deleted run: {identifier}")
                if metadata_saved:
                    try:
                        update_metadata(directory, {"auto_cleanup": cleanup_result, "auto_cleanup_policy": policy})
                    except (OSError, ValueError) as error:
                        logger.warning("Could not save the automatic cleanup result for %s: %s", directory, error)
            from giraffe.runner import model_identity_warnings
            model_warnings = model_identity_warnings(config, report.requests)
            for item in model_warnings:
                if item not in warnings:
                    _warn(item)
            warnings = list(dict.fromkeys([*warnings, *model_warnings]))
            report = _retained(report)
            exit_code = states.EXIT_CODE_CANCELLED if cancelled is not None else states.EXIT_CODES.get(report.overall, states.EXIT_CODE_DEFAULT)
            # The aggregate verdict prioritizes failed checks over blocked targets.
            # A client error can also occur after all of its checks already failed.
            operational_error = (any(check.required and check.status == "blocked" for check in report.checks)
                                 or any(target.get("client_error")
                                        for target in report.observations.get("targets", {}).values()))
            if cancelled is None and operational_error:
                exit_code = states.EXIT_CODE_BLOCKED
            _ci_outputs(report, args, json_path, html_path, directory)
            interrupted["output_started"] = True
            if interrupted["requested"]:
                cancelled, exit_code = asyncio.CancelledError(), states.EXIT_CODE_CANCELLED
            policy = getattr(args, "fail_on", "inconclusive")
            if cancelled is None and not operational_error and (
                    (report.overall == "inconclusive" and policy in {"fail", "never"})
                    or (report.overall == "fail" and policy == "never")):
                exit_code = 0
                _say(f"Note: {report.overall} verdict accepted by --fail-on {policy}.")
            summary = report.observations.get("summary")
            if json_output:
                emit("interrupted" if interrupted["requested"] else report.overall, exit_code, warnings=warnings, run_id=report.run_id, request_counts=report.observations.get("request_counts"),
                     performance=report.performance,
                     **finished_fields(cause_of(report), report.abort_reason), resources=resources, auto_cleanup=cleanup_result,
                     **({"summary": summary} if summary else {}),
                     report_paths={"json": str(json_path.resolve()), "html": str(html_path.resolve()) if html_path else None})
            else:
                _print_result(report, json_path, html_path, resources, directory=directory, verbose=getattr(args, "verbose", False),
                              quiet=getattr(args, "quiet", False), after_progress=_console().printed)
                if live is not None and (hint := live.rerun_hint(directory, skip_preflight=args.skip_preflight)):
                    _say(hint)
            sys.stdout.flush()
            return states.EXIT_CODE_CANCELLED if interrupted["requested"] else exit_code
    except (KeyboardInterrupt, asyncio.CancelledError):
        return finish_interruption()
    except ModelSelectionError as error:
        _say(f"giraffe: {error}")
        if json_output:
            emit("inconclusive", 2, message=str(error))
        return 2
    except BrokenPipeError:
        raise
    except UsageError as error:
        return failure([{"loc": [], "message": str(error), "type": "UsageError"}])
    except ValidationError as error:
        # One safe formatter owns both API and CLI messages and destinations.
        items = error.errors(include_input=False, include_url=False)
        formatted = configuration_errors(items, getattr(args, "_configuration_input", validation_input))
        errors = []
        for item, diagnostic in zip(items, formatted):
            entry = {"loc": list(item["loc"]), "message": diagnostic["msg"], "type": item["type"]}
            entry.update({key: diagnostic[key] for key in ("field", "fields", "values", "actions")})
            if "note" in diagnostic:
                entry["note"] = diagnostic["note"]
            errors.append(entry)
        return failure(errors)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = ["config", mark.line + 1, mark.column + 1] if mark else []
        return failure([{"loc": location, "message": "Invalid YAML/JSON configuration", "type": "parse_error"}])
    except (OSError, ValueError, KeyError) as error:
        if isinstance(error, OSError) and interruption_finalized:
            return states.EXIT_CODE_CANCELLED
        return failure([{"loc": [], "message": str(error), "type": type(error).__name__}])


def _blocked_before_start(config: RunConfig, args: argparse.Namespace, directory: Path, emit, blocker: str,
                          message: str, *, target: str | None = None, errors: list[dict] | None = None,
                          server_message: str | None = None) -> int:
    """End a valid configuration that a guard blocked before suite traffic; every output carries one reason.

    ``blocker`` names the guard (``blocked_before_start.blocker``). The stderr line, the CI files
    (``--junit``, ``--summary-md``) and the ``--json`` object (``emit``; None without ``--json``)
    all state ``message``; the preflight guard adds its ``target``, the open-file guard its ``errors``.
    ``server_message`` (the preflight server's own words) goes to stderr alone, under the line.
    """
    from giraffe.models import CheckResult, planned_results
    reason = rc.reason("blocked_before_start", blocker=blocker)
    now = datetime.now(timezone.utc).isoformat()
    report = RunReport(run_id=directory.name, started_at=now, finished_at=now, overall="blocked",
                       abort_reason=message, manifest={
                           "config": config.model_dump(mode="json"), "outcome_counting_version": states.OUTCOME_COUNTING_VERSION},
                       checks=[CheckResult(id=check, target=item.name, title=title,
                                           status="blocked", summary=message, reasons=[reason])
                               for item in config.targets for check, title in planned_results(
                                   config.checks, item.deployment.expected_placement).items()])
    for check in report.checks:
        rc.check_reasons(check, labelled=True)
    _say(f"giraffe: preflight failed for {target}: {message}" if blocker == "preflight_failed"
         else f"giraffe: {message}")
    _server_said(server_message)
    _ci_outputs(report, args, None, None, None)
    if emit is not None:
        emit("blocked", states.EXIT_CODE_BLOCKED, **({"target": target} if target is not None else {}),
             message=message, **({"errors": errors} if errors is not None else {}),
             reasons=[reason.model_dump(mode="json")])
    return states.EXIT_CODE_BLOCKED


def _ci_outputs(report: RunReport, args: argparse.Namespace, json_path: Path | None, html_path: Path | None,
                directory: Path | None, *, task_results: tuple[TaskResult, ...] = ()) -> None:
    from giraffe.ci_output import write_junit, write_summary_md
    if getattr(args, "junit", None):
        write_junit(report, args.junit)
    if getattr(args, "summary_md", None):
        write_summary_md(report, args.summary_md, json_path, html_path=html_path, directory=directory,
                         task_results=task_results)


def _print_result(report: RunReport, json_path: Path, html_path: Path | None, resources: dict, *,
                  directory: Path | None = None, verbose: bool = False, quiet: bool = False,
                  after_progress: bool = False, task_results: tuple[TaskResult, ...] = ()) -> None:
    """``after_progress``: the run printed its header and progress on stderr. The blank line that separates them
    from the summary goes there too, so stdout still starts with the verdict line."""
    from .terminal_summary import print_run_summary

    if after_progress and not quiet:
        _console().write([""])
    print_run_summary(report, json_path, html_path, directory=directory, verbose=verbose, quiet=quiet,
                      task_results=task_results)
    if verbose and not quiet:
        _print_memory(resources)


class _PipeSafeStream:
    def __init__(self, stream):
        self.stream, self.broken = stream, False

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def _call(self, method, *args):
        if self.broken:
            return len(args[0]) if args else None
        try:
            return getattr(self.stream, method)(*args)
        except OSError as error:
            if error.errno != errno.EPIPE and not isinstance(error, BrokenPipeError):
                raise
            self.broken = True
            try:
                with open(os.devnull, "w") as sink:
                    os.dup2(sink.fileno(), self.stream.fileno())
            except (OSError, ValueError, AttributeError):
                pass
            return len(args[0]) if args else None

    def write(self, text):
        try:
            return self._call("write", text)
        except UnicodeEncodeError as error:
            # Redirected Windows streams can use a legacy code page, even when
            # paths, models and the interactive console all support Unicode.
            escaped = text.encode(error.encoding, "backslashreplace").decode(error.encoding)
            self._call("write", escaped)
            return len(text)

    def flush(self):
        return self._call("flush")


_CONSOLE = None


def _console():
    """The error stream's block printer; one per stream, so it knows what was already printed."""
    global _CONSOLE
    if _CONSOLE is None or _CONSOLE.stream is not sys.stderr:
        from .terminal_summary import Console, Terminal

        _CONSOLE = Console(Terminal(sys.stderr), _progress_print, sys.stderr)
    return _CONSOLE


def _warn(message: str) -> None:
    _console().warn(message)


def _announce_plan_warnings(plan: dict, *, verbose: bool | None) -> None:
    """Pre-run warnings; each check's timing allowance stays out of the way unless asked for, with one hint per run.

    ``verbose`` is None for commands without a --verbose flag: no details and no hint to add a flag they lack."""
    details = {notice["msg"]: notice["details"] for notice in plan.get("time_warnings", []) if notice.get("details")}
    for warning in plan["warnings"]:
        _warn(warning)
        if verbose and warning in details:
            _console().note(details[warning])
    if verbose is False and any(warning in details for warning in plan["warnings"]):
        _console().write(["Add --verbose to list each check's timing allowance."])


def _server_said(message: str | None) -> None:
    """The server's own error message under the preflight line: stderr only, never warnings, CI files or --json."""
    if message:
        _console().note([f"Server said: {message}"])


def _target_server_said(target: str, message: str) -> None:
    _console().note([f"{target}: Server said: {message}"])


def _say(message: str) -> None:
    """A notice or error on the error stream, with text from servers and models neutralised."""
    _console().write(message.split("\n"))


def _print_wrapped(lines: list[str]) -> None:
    """Print a result at the terminal's width, keeping each line's indent."""
    from giraffe.terminal_summary import Terminal, wrap

    term = Terminal(sys.stdout)
    wrapped = []
    for line in lines:
        content = line.lstrip(" ")
        indent = line[:len(line) - len(content)]
        wrapped.extend(wrap(content, term.width, indent, indent + "  ") if content else [""])
    print(term.render(wrapped))


def _progress_print(message):
    stream = sys.stderr if isinstance(sys.stderr, _PipeSafeStream) else _PipeSafeStream(sys.stderr)
    print(message, file=stream, flush=True)


def main(argv: list[str] | None = None) -> int:
    if not _required_modules_available():
        return states.EXIT_CODE_USAGE
    configure_logging()
    stdout, stderr = sys.stdout, sys.stderr
    out, err = _PipeSafeStream(stdout), _PipeSafeStream(stderr)
    sys.stdout, sys.stderr = out, err
    result = None
    try:
        try:
            result = _main(argv)
            return result
        except SystemExit as error:
            if out.broken or err.broken:
                return int(error.code or 0)
            raise
    finally:
        try:
            if result == states.EXIT_CODE_CANCELLED:
                with _defer_interrupts(finalizing=True):
                    for stream in (out, err):
                        try:
                            stream.flush()
                        except (OSError, KeyboardInterrupt, asyncio.CancelledError):
                            pass
            else:
                out.flush()
                err.flush()
        finally:
            sys.stdout, sys.stderr = stdout, stderr


if __name__ == "__main__":
    sys.exit(main())
