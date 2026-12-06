"""The giraffe command line: its grammar and how flags and saved settings become a RunConfig.

cli.py runs the commands; this module only parses. The exported report uses it
to build `giraffe run` commands that the parser accepts and that rebuild a
saved run's configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import yaml
from pydantic import ValidationError

from giraffe import __version__, states
from giraffe.models import CHECK_NAMES, RunConfig, RunReport
from giraffe.storage import DEFAULT_LIMITS, NotRegularFileError, open_run_file, parse_size, read_metadata


class UsageError(SystemExit):
    """An argument error that can use the caller's requested output format."""

    def __init__(self, message: str):
        super().__init__(states.EXIT_CODE_USAGE)
        self.message = message

    def __str__(self) -> str:
        return self.message


class ModelSelectionError(ValueError):
    """A URL-only run needs an explicit model choice before it can start."""


class LegacyNonstream(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        namespace.stream = False
        namespace._legacy_nonstream = True


class FullHelp(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.show_advanced = True
        parser.print_help()
        parser.exit()


class ArgumentParser(argparse.ArgumentParser):
    def format_help(self) -> str:
        hidden = [(action, action.help) for action in self._actions
                  if getattr(action, "advanced", False) and not getattr(self, "show_advanced", False)]
        try:
            for action, _ in hidden:
                action.help = argparse.SUPPRESS
            return super().format_help()
        finally:
            for action, help_text in hidden:
                action.help = help_text

    def error(self, message: str) -> None:
        raise UsageError(message)


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise ValueError("must be non-negative")
    return number


def cleanup_size(value: str) -> int:
    try:
        size = parse_size(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Cleanup --max-total must be positive; use --older-than 0 to remove all unprotected runs") from None
    if not size:
        raise argparse.ArgumentTypeError("Cleanup --max-total must be positive; use --older-than 0 to remove all unprotected runs")
    return size


def storage_flags(command: argparse.ArgumentParser) -> None:
    for name, label in (("max_total_storage", "saved runs on disk, excluding baselines"),
                        ("min_free_disk", "free disk required before starting"),
                        ("max_run_storage", "report.json and report.html per run on disk")):
        command.add_argument("--" + name.replace("_", "-"), type=parse_size,
                             default=DEFAULT_LIMITS[name], metavar="SIZE",
                             help=f"Limit for {label}; bytes or e.g. 500MiB, 2GiB; 0 disables "
                                  f"(default: {DEFAULT_LIMITS[name]} bytes)")


def auto_cleanup_flags(command: argparse.ArgumentParser) -> None:
    command.add_argument("--auto-cleanup-keep-latest", type=nonnegative, metavar="N",
                         help="After each run, delete eligible runs beyond newest N (default: off)")
    command.add_argument("--auto-cleanup-older-than", type=nonnegative, metavar="DAYS",
                         help="After each run, delete eligible runs older than DAYS (default: off)")
    command.add_argument("--auto-cleanup-max-total", type=cleanup_size, metavar="SIZE",
                         help="After each run, delete oldest eligible runs to reach SIZE (default: off)")


def _baseline_argument(command, *, required=False):
    reference = command.add_mutually_exclusive_group(required=required)
    reference.add_argument("--baseline", metavar="NAME_OR_PATH",
                           help="Named baseline, reference run folder, or report JSON file")
    reference.add_argument("--baseline-name", metavar="NAME", help="Always select by name, even if a path matches")


def parser() -> argparse.ArgumentParser:
    app = ArgumentParser(
        prog="giraffe", description="Run a bounded, built-in health suite against your LLM endpoint."
    )
    app.add_argument("--version", action="version", version=__version__)
    commands = app.add_subparsers(dest="command", required=True)
    commands.add_parser("describe", help="Print checks, defaults and the full configuration schema as JSON")
    marker = commands.add_parser("mark-scale-down", help="Mark an external replica removal in an active run")
    marker.add_argument("run_dir", type=Path)
    marker.add_argument("--event-id", required=True)
    marker.add_argument("--replica-id")
    marker.add_argument("--source", default="operator")
    marker.add_argument("--operator-at", help="Optional operator timestamp; retained separately from worker receipt time")
    marker.add_argument("--wait-seconds", type=float, default=5)
    marker.add_argument("--output-format", choices=["text", "json"], default="text")
    traces = commands.add_parser("sglang-traces", help="Collect local SGLang terminal traces (optional tracing extra)")
    traces.add_argument("--output", required=True, type=Path)
    traces.add_argument("--port", type=int, default=4318)
    validate = commands.add_parser("validate", help="Validate and normalize a configuration without traffic")
    validate.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration; - reads stdin")
    validate.add_argument("--output-format", choices=["text", "json"], default="text")
    validate.add_argument("--show-config", action="store_true", help="Print the normalized configuration in text mode")
    validate.add_argument("--runs-dir", type=Path, help="Use recent run observations from this directory")
    validate.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                          help="Check a local request-pack JSON together with the configuration, as run --request-pack would")
    preview = commands.add_parser("preview", help="Preview a draft configuration without traffic")
    preview.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration; - reads stdin")
    preview.add_argument("--output-format", choices=["text", "json"], default="json")
    preview.add_argument("--runs-dir", type=Path, help="Use recent run observations from this directory")
    preview.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                         help="Check a local request-pack JSON together with the configuration, as run --request-pack would")
    importer = commands.add_parser("import-dataset", help="Preview CSV or JSON dataset import as JSON without traffic")
    importer.add_argument("--file", required=True, type=Path)
    importer.add_argument("--input-field")
    importer.add_argument("--expected-field")
    importer.add_argument("--scorer", choices=["judge", "exact"], default="judge")
    questions = commands.add_parser(
        "questions", help="Inspect, paste and edit saved questions and manage question variants without traffic",
        description="Manage the saved questions of a configuration: its request_pack, or the request-pack JSON "
                    "given with --request-pack. A question variant is a copy of a saved question made with "
                    "Make variant; it is left out of Answer correctness and Load test runs unless Include in runs "
                    "is on.")
    question_actions = questions.add_subparsers(dest="questions_action", required=True)

    def question_source(command: argparse.ArgumentParser) -> None:
        command.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration")
        command.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                             help="Use the saved questions in this request-pack JSON, as run --request-pack would, "
                                  "instead of the configuration's request_pack")

    listing = question_actions.add_parser("list", help="List saved questions with their question variants")
    question_source(listing)
    listing.add_argument("--output-format", choices=["text", "json"], default="text")
    variant = question_actions.add_parser(
        "make-variant", help="Make variant: save an edited copy of a question as its question variant",
        description="Make variant: save an edited copy of the --case question, named <original>.v2, .v3... unless "
                    "--name is given. EDITED.json holds the fields to change (messages, scorer, expected, rubric, "
                    "schema, max_tokens, max_completion_tokens, options, tools, weight); other fields are copied "
                    "from the question. An output limit given as max_tokens or max_completion_tokens replaces the "
                    "question's existing limit field.")
    question_source(variant)
    variant.add_argument("--case", required=True, dest="fixture_id", help="Question to copy")
    variant.add_argument("--from", dest="edited", required=True, metavar="EDITED.json",
                         help="JSON object with the changed fields, or - to read it from stdin")
    variant.add_argument("--name", help="Name for the question variant (default: next free <original>.vN)")
    variant.add_argument("--note", help="What changed: a short note, at most 200 characters")
    variant.add_argument("--include-in-runs", action="store_true",
                         help="Include in runs: send this question variant in Answer correctness and Load test runs")
    rename = question_actions.add_parser("rename", help="Rename a saved question; its question variants stay linked")
    question_source(rename)
    rename.add_argument("--case", required=True, dest="fixture_id", help="Question to rename")
    rename.add_argument("--new-name", required=True, help="New name for the question")
    remove = question_actions.add_parser(
        "remove", help="Remove saved questions",
        description="Remove saved questions. Variants of a removed question variant move to its parent; "
                    "variants of a removed original become ordinary questions.")
    question_source(remove)
    remove.add_argument("--case", required=True, dest="fixture_id", action="append",
                        help="Question to remove; repeat to remove several")
    note = question_actions.add_parser("note", help="Set the What changed note of a question variant")
    question_source(note)
    note.add_argument("--case", required=True, dest="fixture_id", help="Question variant")
    note.add_argument("--text", required=True, help="What changed; \"\" clears the note")
    include = question_actions.add_parser("include-in-runs", help="Turn Include in runs on or off for a question variant")
    question_source(include)
    include.add_argument("--case", required=True, dest="fixture_id", help="Question variant")
    include.add_argument("--state", required=True, choices=["on", "off"])
    show = question_actions.add_parser("show", help="Show a saved question's stack: one numbered row per message")
    show.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration; - reads stdin")
    show.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                      help="Read saved questions from a local request-pack JSON, as run --request-pack would")
    show.add_argument("--case", required=True, dest="fixture_id", help="Saved question ID")
    show.add_argument("--output-format", choices=["text", "json"], default="text")
    destination = ("Saved questions: a local request-pack JSON (created if missing); "
                   "default: the JSON --config file's request_pack")
    paste = question_actions.add_parser(
        "paste", help="Paste request: preview raw chat request bodies as saved questions; --save adds them")
    paste.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration; - reads stdin")
    paste.add_argument("--request-pack", dest="request_pack_file", metavar="PATH", help=destination)
    paste.add_argument("--file", required=True, type=Path,
                       help="One request body (.json) or one per line (.jsonl); - reads stdin")
    paste.add_argument("--name", action="append", dest="names", default=[], metavar="NAME",
                       help="Name the saved question; repeat in request order (default: request-1, request-2, ...)")
    paste.add_argument("--save", action="store_true",
                       help="Save every request, or none if any has a Rejected field or error")
    paste.add_argument("--output-format", choices=["text", "json"], default="text")
    check = question_actions.add_parser("answer-check", help="Add or change a saved question's answer check")
    check.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration; - reads stdin")
    check.add_argument("--request-pack", dest="request_pack_file", metavar="PATH", help=destination)
    check.add_argument("--case", required=True, dest="fixture_id", help="Saved question ID")
    check.add_argument("--scorer", required=True, choices=["none", "exact", "contains", "json", "judge"],
                       help="none = No answer check")
    check.add_argument("--expected", help="Expected answer (exact, contains, judge; optional JSON value for json)")
    check.add_argument("--schema", type=Path, help="JSON schema file for the json answer check")
    check.add_argument("--rubric", help="Extra instructions for the AI judge")
    check.add_argument("--output-format", choices=["text", "json"], default="text")
    trial = commands.add_parser("try-example", help="Run one dataset example against one target")
    trial.add_argument("--config", required=True, type=Path)
    trial.add_argument("--case", required=True, dest="fixture_id")
    trial.add_argument("--target", required=True, dest="target_name")
    trial.add_argument("--output", type=Path)
    trial.add_argument("--output-format", choices=["text", "json"], default="text")
    storage_flags(trial)
    compare = commands.add_parser(
        "compare-variant", help="Compare variant: send questions of one family in shuffled rounds against one target",
        description="Compare variant: each round sends the reference and every chosen question once, one request at "
                    "a time, in a new shuffled order. Results compare each question with the reference: answers, "
                    "time to first output, time per output token and cache use. Never a baseline.")
    compare.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration; - reads stdin")
    compare.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                         help="Use the saved questions in this request-pack JSON, as run --request-pack would")
    compare.add_argument("--target", required=True, dest="target_name", help="Target name")
    compare.add_argument("--reference", help="Question the others are compared with (default: the family's original)")
    compare.add_argument("--case", required=True, action="append", dest="fixture_ids", metavar="ID",
                         help="Another question of the same family; repeat for up to 10")
    compare.add_argument("--rounds", type=int, default=10, help="Rounds, 3-30 (default: 10)")
    compare.add_argument("--no-save-answers", dest="save_answers", action="store_false",
                         help="Do not keep reply text; results show 'Reply not saved'")
    compare.add_argument("--dry-run", action="store_true",
                         help="Print request counts, minimum rounds for a timing verdict and any refusal; send nothing")
    compare.add_argument("--replies", action="store_true", help="Also print each round's replies")
    compare.add_argument("--output", type=Path)
    compare.add_argument("--runs-dir", type=Path, default=Path("runs"))
    compare.add_argument("--output-format", choices=["text", "json"], default="text")
    storage_flags(compare)
    web = commands.add_parser("ui", aliases=["web"], help="Open the local web interface")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    web.add_argument("--no-browser", action="store_true", help="Print the access link without opening a browser")
    web.add_argument("--allow-restart-command", action="store_true", help="Allow configured server restart commands")
    web.add_argument("--runs-dir", type=Path, default=Path("runs"))
    web.add_argument("--config", type=Path, help="Prefill the run form from a YAML/JSON config")
    storage_flags(web)
    auto_cleanup_flags(web)
    init = commands.add_parser("init", help="Write a starter configuration")
    from giraffe.init_config import ENGINES
    init.add_argument("--engine", choices=list(ENGINES), default="ollama")
    init.add_argument("--url", help="Endpoint to discover the served model from")
    init.add_argument("--output", type=Path, default=Path("giraffe.yaml"))
    init.add_argument("--force", action="store_true", help="Replace an existing configuration")
    storage = commands.add_parser("storage", help=argparse.SUPPRESS)
    storage.add_argument("--runs-dir", type=Path, default=Path("runs"))
    storage.add_argument("--output-format", choices=["text", "json"], default="text")
    storage_flags(storage)
    auto_cleanup_flags(storage)
    cleanup = commands.add_parser("cleanup", help=argparse.SUPPRESS)
    cleanup.add_argument("--runs-dir", type=Path, default=Path("runs"))
    cleanup.add_argument("--older-than", type=nonnegative, dest="older_than_days", metavar="DAYS")
    cleanup.add_argument("--keep-latest", type=nonnegative, metavar="N",
                         help="Keep newest N runs; protected runs count toward N too")
    cleanup.add_argument("--max-total", type=cleanup_size, dest="max_total_bytes", metavar="SIZE",
                         help="Positive target size on disk; use --older-than 0 to remove all unprotected runs")
    cleanup.add_argument("--yes", action="store_true", help="Delete the previewed candidates")
    keep = commands.add_parser("keep", help=argparse.SUPPRESS)
    keep.add_argument("run_dir", type=Path, metavar="RUN_DIR")
    keep.add_argument("--off", action="store_true", help="Remove the cleanup protection marker")
    runs = commands.add_parser("runs", help="List, clean up or protect saved runs")
    run_actions = runs.add_subparsers(dest="runs_action", required=True)
    for name, parent, description in (("list", storage, "Show saved-run sizes and limits"),
                                       ("cleanup", cleanup, "Preview or delete old runs"),
                                       ("keep", keep, "Protect a run from cleanup")):
        nested = run_actions.add_parser(name, parents=[parent], add_help=False, help=description)
        nested.set_defaults(command={"list": "storage"}.get(name, name))
    hidden_commands = {"storage", "cleanup", "keep"}
    commands._choices_actions[:] = [action for action in commands._choices_actions
                                   if action.dest not in hidden_commands]
    for name in ("run", "cold-start"):
        run = commands.add_parser(name, help="Run the suite" if name == "run" else
                                  "Explicitly restart one configured target and test readiness",
                                  formatter_class=argparse.RawDescriptionHelpFormatter,
                                  epilog="""Examples:
  giraffe run --url http://127.0.0.1:11434/v1 --model llama3.2:3b
  giraffe run --config giraffe.yaml
  giraffe run --config giraffe.yaml --baseline runs/previous
  giraffe run --from runs/previous --checks access,serving,correctness

Reasoning models: set reasoning_effort or chat_template_kwargs under YAML
request_options. Example:
https://github.com/0dust/giraffe/blob/main/examples/reasoning.yaml

Exit codes:
  0  pass
  1  fail
  2  inconclusive
  3  blocked (including preflight failure)
  4  usage or configuration error
  130  cancelled (Ctrl+C)

Run "giraffe describe" for every state, stop reason and exit code as JSON.""")
        source = run.add_mutually_exclusive_group()
        source.add_argument("--config", type=Path, help="YAML or JSON run configuration; - reads stdin")
        source.add_argument("--manifest", type=Path, help="Rerun the configuration in a saved report")
        from_run = source.add_argument("--from", type=Path, dest="from_run", metavar="RUN_DIR|REPORT",
                                       help="Rerun the configuration saved in a run folder or a report JSON file")
        run.add_argument("--url", help="OpenAI-compatible origin, API base, or chat-completions URL")
        run.add_argument("--model", help="Model name served by the endpoint")
        run.add_argument("--api-key-env", help="Name of an environment variable containing the key")
        run.add_argument("--concurrency", type=int, help="Set both the simultaneous-request limit and default check concurrency (legacy)")
        run.add_argument("--simultaneous-limit", "--max-concurrency", type=int, help="Simultaneous limit across the suite (default: Not set)")
        run.add_argument("--default-concurrency", type=int, help="Default parallelism for checks (default: 4)")
        run.add_argument("--no-simultaneous-limit", action="store_true", help="Leave simultaneous target requests without a suite ceiling")
        run.add_argument("--max-requests", type=int, help="Maximum inference requests charged across all targets. Not charged: the connection preflight, the readiness probe after a cold-start restart and Compare variant's resend without streaming; the report lists them as exempt (default: Not set)")
        run.add_argument("--no-max-requests", action="store_true", help="Leave the suite request budget Not set")
        run.add_argument("--no-max-duration", action="store_true", help="Leave the suite traffic duration Not set")
        run.add_argument("--max-memory", type=int, dest="max_memory_mb",
                         help="Maximum memory (RAM growth during this run) in MiB (default: 4096); 0 disables. Only unfinished work stops when sampled RAM growth exceeds the limit; completed checks keep their results")
        run.add_argument("--max-duration", type=float, dest="max_duration_seconds", help="Maximum duration in seconds (default: Not set). Stops new requests and cancels in-progress requests when reached. Excludes AI evaluation and report saving")
        run.add_argument("--request-timeout", type=float, dest="request_timeout_seconds", help="Request timeout in seconds (default per request); per-check overrides and load_test.request_timeout_seconds take precedence")
        run.add_argument("--max-output-tokens", type=int, help="Maximum output tokens per request (default); check and saved-request overrides apply")
        run.add_argument("--context-limit", type=int, help="Context window for context and history checks; Concurrent load uses profile token targets")
        run.add_argument("--samples", type=int, help="Samples for count-based checks; Concurrent load uses its configured duration")
        run.add_argument("--sustained-seconds", type=float, help="Duration of sustained recovery load in seconds")
        run.add_argument("--stop-after-errors", type=int, help="Stop after this many request errors")
        run.add_argument("--unresponsive-after-failures", type=int,
                         help="Consecutive no-body inference failures before stopping a target, together with the silence interval (default: 5; 0 disables)")
        run.add_argument("--unresponsive-for", type=float, dest="unresponsive_for_seconds",
                         help="Minimum seconds without response body data before stopping a target (default: 45; headers and readiness polls do not reset it)")
        run.add_argument("--checks", metavar="CHECKS", help="Comma-separated names: " + ", ".join(CHECK_NAMES))
        run.add_argument("--structured-output", action="store_true", default=None, dest="structured_json",
                         help="Include structured JSON output checks")
        run.add_argument("--skip-preflight", action="store_true", help="Skip the bounded connection/model probe")
        run.add_argument("--deployment-file", type=Path, help="Bounded deployment JSON for the first target")
        run.add_argument("--metrics-url", help="Separate statistics endpoint for the first target")
        run.add_argument("--host-metrics-url", help="Optional node_exporter endpoint for server host CPU/RAM")
        run.add_argument("--metrics-api-key-env", help="Separate metrics secret reference")
        run.add_argument("--metrics-profile", choices=["unknown", "ollama", "vllm-v1", "vllm-legacy", "sglang", "llamacpp", "tensorrt-llm", "lmdeploy", "tgi", "mtplx", "mlx-lm"], help="Metrics format used by the statistics endpoint")
        run.add_argument("--tool-calling", action="store_true", default=None, help="Include tool-calling capability checks")
        run.add_argument("--metrics", action="store_true", default=None, help="Include GPU metrics observations")
        run.add_argument("--nonstream", action=LegacyNonstream, nargs=0, default=None, dest="stream", help=argparse.SUPPRESS)
        run.add_argument("--no-stream", action="store_false", default=None, dest="stream", help="Disable streaming responses")
        run.add_argument("--overlap-models", action="store_true", default=None, help="Run targets concurrently within the shared request limit")
        run.add_argument("--fixtures", dest="custom_fixtures", help="Optional custom fixture JSON")
        run.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                         help="Import local request-pack JSON into the portable configuration")
        run.add_argument("--retention", choices=["all", "failures", "none"], help="Keep response text for all requests, failures only, or none; request metadata (timings, status, scores) is always saved. Retention does not cap disk usage; storage limits do")
        run.add_argument("--ca-bundle", help="TLS CA certificate bundle path")
        run.add_argument("--proxy", help="HTTP proxy URL")
        for option in ("first-output-ms", "latency-ms", "stream-gap-ms",
                       "min-output-tokens-per-second", "max-error-rate", "min-correctness",
                       "regression-percent", "regression-rate-points"):
            run.add_argument("--" + option, type=float, help="Threshold for " + option.replace("-", " "))
        _baseline_argument(run)
        run.add_argument("--output", type=Path, help="New report directory (never overwrites a run)")
        run.add_argument("--save-config", type=Path, help="Write the normalized version-2 run configuration as JSON")
        run.add_argument("--output-format", choices=["text", "json"], default="text", help="Result format on stdout; progress is written to stderr")
        run.add_argument("--json", action="store_const", const="json", dest="output_format",
                         help="Alias for --output-format json")
        run.add_argument("--quiet", action="store_true", help="Print only the final verdict; warnings stay on stderr")
        run.add_argument("--fail-on", choices=["fail", "inconclusive", "never"], default="inconclusive",
                         help="Gate on fail/inconclusive (default), fail only, or never; errors still exit nonzero")
        run.add_argument("--junit", type=Path, metavar="PATH", help="Write JUnit XML")
        run.add_argument("--summary-md", type=Path, metavar="PATH", help="Write a Markdown summary")
        run.add_argument("--help-all", action=FullHelp, nargs=0, help="Show advanced options too")
        run.add_argument("--verbose", action="store_true", help="Show internal stages and memory observations")
        storage_flags(run)
        auto_cleanup_flags(run)
        run.add_argument("--runs-dir", type=Path, help="Root for runs and named baselines (default: runs); automatic cleanup requires output directly inside it")
        run.add_argument("--no-html", action="store_true",
                         help="Do not save report.html next to report.json (saved by default)")
        if name == "cold-start":
            run.add_argument("--restart", required=True, help="Name of target with restart_command")
        legacy = {"--concurrency", "--metrics", "--structured-output", "--tool-calling", "--nonstream"}
        common = {"help", "help_all", "config", "url", "model", "api_key_env", "simultaneous_limit",
                  "default_concurrency", "max_requests", "max_duration_seconds", "request_timeout_seconds",
                  "max_output_tokens", "checks", "stream", "baseline", "baseline_name", "output", "output_format", "verbose",
                  "quiet", "fail_on", "junit", "summary_md", "no_html", "from_run", "skip_preflight", "restart"}
        advanced = run.add_argument_group("advanced (shown with --help-all)")
        for action in list(run._actions):
            if legacy.intersection(action.option_strings):
                action.help = argparse.SUPPRESS
            elif action.dest not in common:
                action.advanced = True
                for group in run._action_groups:
                    if action in group._group_actions:
                        group._group_actions.remove(action)
                advanced._group_actions.append(action)
        from_run.help = ("Rerun the configuration saved in a run folder or a report JSON file. Its targets "
                         "(endpoint, model, key) come from the saved run; these flags override the rest: "
                         + ", ".join(from_overrides(run)))
    report = commands.add_parser("report", help="Print a saved or recovered run summary; optionally export HTML or CI artifacts",
                                 description="Print the verdict, request counts and check results for a saved or recovered run without sending model requests. Optionally export HTML or CI artifacts.")
    report.add_argument("run_dir", type=Path, metavar="RUN_DIR")
    report.add_argument("--html", action="store_true", help="Write a standalone HTML report")
    report.add_argument("--junit", type=Path, metavar="PATH")
    report.add_argument("--summary-md", type=Path, metavar="PATH")
    report.add_argument("--output", type=Path, metavar="PATH", help="HTML destination (default: report.html in a run directory, or <file name>.report.html beside any other report file; never the input or a non-Giraffe file)")
    report.add_argument("--replies", action="store_true", help="Compare variant runs: also print each round's replies")
    report.add_argument("--output-format", choices=["text", "json"], default="text",
                        help="json prints the run summary with Compare variant results, including per-round replies")
    export = commands.add_parser("export", help="Print a sanitized reproduction snapshot as JSON")
    export.add_argument("report", type=Path)
    inspect = commands.add_parser("inspect", help="Print recorded deployment, per-user outcomes, telemetry and comparison JSON")
    inspect.add_argument("report", type=Path)
    compare = commands.add_parser("compare", help="Compare two saved reports without sending requests")
    compare.add_argument("report", type=Path, help="Current run folder or report JSON file")
    _baseline_argument(compare, required=True)
    compare.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Runs directory for named baselines")
    compare.add_argument("--output-format", choices=["text", "json"], default="text")
    baseline = commands.add_parser("baseline", help="Explicitly save a run for future comparisons")
    actions = baseline.add_subparsers(dest="action", required=True)
    save = actions.add_parser("save", help="Save a chosen report; never changes it during runs")
    save.add_argument("report", type=Path)
    output = save.add_mutually_exclusive_group(required=True)
    output.add_argument("destination", nargs="?", type=Path, help="Write a portable report JSON file")
    output.add_argument("--name", help="Save to the named baseline store shared with the UI")
    save.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Runs directory for named baselines")
    save.add_argument("--replace", action="store_true", help="Explicitly replace an existing baseline")
    save.add_argument("--output-format", choices=["text", "json"], default="text")
    commands.metavar = "{" + ",".join(name for name in commands.choices if name not in hidden_commands) + "}"
    return app


def load_report(path: Path, *, follow_symlinks: bool = True) -> RunReport:
    source = path / "report.json" if path.is_dir() else path
    try:
        # A report file the user names may be a link; it is still never a FIFO or directory.
        with os.fdopen(open_run_file(source, follow_symlinks=follow_symlinks), encoding="utf-8") as stream:
            return RunReport.model_validate_json(stream.read())
    except NotRegularFileError:
        raise ValueError(f"Not a regular report file: {source}") from None
    except ValidationError as error:
        items = error.errors(include_input=False, include_url=False)
        if any(item["type"] == "json_invalid" for item in items):
            raise ValueError(f"Invalid JSON in report file: {source.resolve()}") from None
        if schema := next((item["msg"] for item in items if item["type"] == "report_schema"), None):
            raise ValueError(f"{source.resolve()}: {schema}") from None
        raise


def report_file(path: Path) -> Path:
    """The file a report input reads: a run folder's report.json, else the report file given."""
    return path / "report.json" if path.is_dir() else path


# A run folder's records: --from reads one of the first two, and recovery may write both from the journal.
RUN_RECORDS = ("report.json", ".web.json", "evidence.jsonl")


def saved_run_configuration(path: Path, *, opened: dict[str, Path] | None = None) -> dict:
    """The configuration a saved run folder or report file recorded, as the UI's Run again uses it.

    It reads a report file itself, else the folder's report.json, else its run status (a run that stopped before
    its report was saved still recorded its configuration). `opened` receives the file actually read, and for a
    folder its other records too (recovery may save report.json and the status after the read), so a caller's
    output check never resolves the input again."""
    if not path.exists():
        raise ValueError(f"Run folder or report file not found: {path}")
    if path.is_dir():
        directory = path
        report_path = path / "report.json" if (path / "report.json").is_file() else path / ".web.json"
        if opened is not None:
            opened.update({f"a record of the --from run ({name})": path / name for name in RUN_RECORDS})
    else:
        directory, report_path = path.parent, path
    if opened is not None:
        opened.pop(f"a record of the --from run ({report_path.name})", None)
        opened["the --from report"] = report_path
    if report_path != directory / ".web.json":
        try:
            config = load_report(report_path).manifest.get("config")
        except (ValidationError, ValueError) as error:
            raise ValueError(f"Saved report is unreadable: {report_path.resolve()} ({error.__class__.__name__})") from None
    else:
        # A run that stopped before its report was saved still recorded its configuration.
        config = read_metadata(directory).get("config")
    if not isinstance(config, dict) or not config.get("targets"):
        raise ValueError(f"No saved run configuration in {directory.resolve()}; choose a run folder with report.json")
    return deepcopy(config)


def load_configuration(path: Path) -> dict:
    if path != Path("-") and not path.exists():
        raise ValueError(f"config file not found: {path}")
    if path != Path("-") and path.suffix.lower() == ".json":
        # YAML reads JSON floats such as 5e-05 as text and \ud83d\ude00 escapes as lone surrogates.
        try:
            values = json.loads(path.read_bytes())
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON configuration: {error.msg} (line {error.lineno}, "
                             f"column {error.colno})") from None
    else:
        values = yaml.safe_load(sys.stdin.read() if path == Path("-") else path.read_bytes())
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML/JSON object")
    return values


def _say(message: str) -> None:
    from giraffe.cli import _say as say

    say(message)


def configuration_notes(config, notes):
    config._migration_notes = list(dict.fromkeys([*notes, *config._migration_notes]))
    for note in config._migration_notes:
        _say(f"Migration: {note}")
    return config


def migrated_configuration(values, model=RunConfig):
    return configuration_notes(model.model_validate(values), [])


# Flags that only describe a new target; a saved or file configuration already has its targets.
TARGET_FLAGS = ("url", "model", "api_key_env")
# Flags that change the first configured target.
FIRST_TARGET_FLAGS = ("deployment_file", "metrics_url", "metrics_api_key_env", "metrics_profile", "host_metrics_url")
# RunConfig fields set by a flag of another name, and the flags that leave a field unset.
FIELD_DESTINATIONS = {"concurrency": "simultaneous_limit"}
UNSET_FLAGS = {"no_max_requests": "max_requests", "no_max_duration": "max_duration_seconds",
               "no_simultaneous_limit": "concurrency"}
# Flags (destinations) that configuration() applies over a saved or file configuration.
OVERRIDE_DESTINATIONS = frozenset({
    *(name for name in RunConfig.model_fields if name not in {"checks", "limits"}),
    *RunConfig.model_fields["limits"].annotation.model_fields,
    "checks", "concurrency", "default_concurrency", "simultaneous_limit", "no_max_requests", "no_max_duration",
    "no_simultaneous_limit", "request_pack_file", "structured_json", "metrics", "tool_calling", *FIRST_TARGET_FLAGS})


def from_overrides(command: argparse.ArgumentParser) -> list[str]:
    """The visible flags of a run command that override a configuration loaded with --from."""
    return [action.option_strings[0] for action in command._actions
            if action.dest in OVERRIDE_DESTINATIONS and action.option_strings and action.help != argparse.SUPPRESS]



def check_request_pack_file(values: dict, path: str) -> None:
    """Refuse a --request-pack that conflicts with the configuration, as `run --request-pack` does."""
    if values.get("request_pack") is not None:
        raise ValueError("Do not combine an inline request_pack with --request-pack")
    if values.get("custom_fixtures"):
        raise ValueError("request_pack cannot be combined with custom_fixtures")
    if "://" in path:
        raise ValueError("--request-pack requires a local JSON file path")


def embed_request_pack_file(values: dict, path: str) -> None:
    """Embed a local request-pack file into config values, as `run --request-pack` does."""
    check_request_pack_file(values, path)
    import sys

    from giraffe.request_pack import load_request_pack

    warnings: list[str] = []
    values["request_pack"] = load_request_pack(path, warnings).model_dump(mode="json")
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    values["request_source"] = "request_pack"

def configuration(args: argparse.Namespace, *, saved: dict | None = None,
                  opened: dict[str, Path] | None = None) -> RunConfig:
    """The RunConfig for parsed run arguments.

    `saved` is the configuration of the `--from` run when the caller already read it. `opened` receives every
    file this read (by what it is), exactly as opened, for the run's output check.
    """
    for dest, flag, replacement in (("structured_json", "--structured-output", "--checks json"),
                                     ("tool_calling", "--tool-calling", "--checks tools"),
                                     ("metrics", "--metrics", "--checks gpu")):
        if getattr(args, dest, None):
            print(f"Deprecated: {flag}; use {replacement}.", file=sys.stderr)
    if getattr(args, "_legacy_nonstream", False):
        print("Deprecated: --nonstream; use --no-stream.", file=sys.stderr)
    values, notes = {}, []
    opened = {} if opened is None else opened
    if args.config:
        if args.config != Path("-"):
            opened["the --config file"] = args.config
        values = load_configuration(args.config)
    elif args.manifest:
        opened["the --manifest report"] = source = report_file(args.manifest)
        values = dict(load_report(source).manifest["config"])
    elif getattr(args, "from_run", None) is not None:
        if any(getattr(args, name, None) for name in TARGET_FLAGS):
            raise ValueError("--from reruns the saved run's targets; remove --url, --model and --api-key-env")
        values = deepcopy(saved) if saved is not None else saved_run_configuration(args.from_run, opened=opened)
    else:
        values["config_version"] = 2
    if values.get("restart_target"):
        if args.command != "cold-start":
            raise ValueError("Restart requires the explicit cold-start --restart TARGET command")
        values.pop("restart_target", None)
    if args.url or args.model or args.api_key_env:
        if "targets" in values:
            raise ValueError("Use targets in the config, or --url/--model; do not combine them")
        if not args.url:
            raise ValueError("Provide --url with --model, or use --config")
        model = args.model or discover_model(args, values)
        values["targets"] = [{"name": "local", "url": args.url, "model": model,
                              "api_key_env": args.api_key_env}]
    if "targets" not in values:
        raise ValueError("Provide --url, or --config with at least one target")
    for target in values["targets"] if isinstance(values["targets"], list) else []:
        if isinstance(target, dict) and not target.get("model"):
            target["model"] = discover_model(args, values, target)
    for name in RunConfig.model_fields:
        value = getattr(args, name, None)
        if value is not None and name not in {"checks", "limits"}:
            values[name] = value
    if args.concurrency is not None:
        values["default_concurrency"] = args.concurrency
        notes.append(f"--concurrency {args.concurrency} sets both the simultaneous-request limit and default_concurrency; use --simultaneous-limit to set only the ceiling.")
    if args.default_concurrency is not None:
        values["default_concurrency"] = args.default_concurrency
    for field, dest in FIELD_DESTINATIONS.items():
        if getattr(args, dest) is not None:
            values[field] = getattr(args, dest)
    for flag, field in UNSET_FLAGS.items():
        if getattr(args, flag):
            values[field] = None
    if args.checks is not None:
        values["checks"] = [part.strip() for part in args.checks.split(",") if part.strip()]
    elif isinstance(values.get("checks"), list):
        # Explicit CLI opt-ins can extend a saved selection. An explicit --checks
        # list remains authoritative, including when it deselects optional tests.
        # Malformed selections are left for model validation to report.
        values["checks"] = list(values["checks"])
        for flag, check in (("structured_json", "json"), ("metrics", "gpu"), ("tool_calling", "tools")):
            if getattr(args, flag, None) and check not in values["checks"]:
                values["checks"].append(check)
    limits = dict(values.get("limits") or {})
    for name in RunConfig.model_fields["limits"].annotation.model_fields:
        value = getattr(args, name, None)
        if value is not None:
            limits[name] = value
    values["limits"] = limits
    if args.request_pack_file is not None:
        embed_request_pack_file(values, args.request_pack_file)
    if args.command == "cold-start":
        values["restart_target"] = args.restart
    if getattr(args, "deployment_file", None):
        from giraffe.deployment import load_metadata
        values["targets"][0].setdefault("deployment", {}).update(load_metadata(args.deployment_file))
    for key in ("metrics_url", "metrics_api_key_env", "metrics_profile", "host_metrics_url"):
        if getattr(args, key, None) is not None:
            values["targets"][0][key] = getattr(args, key)
    args._configuration_input = values
    return configuration_notes(RunConfig.model_validate(values), notes)


def discover_model(args: argparse.Namespace, values: dict | None = None, target: dict | None = None) -> str:
    from giraffe.preflight import ModelDiscovery, PreflightError, discover_models

    values, target = values or {}, target or {}
    body = ModelDiscovery(url=target.get("url") or args.url,
                          api_key_env=args.api_key_env or target.get("api_key_env"),
                          headers_env=target.get("headers_env") or {},
                          ca_bundle=args.ca_bundle if args.ca_bundle is not None else values.get("ca_bundle"),
                          proxy=args.proxy if args.proxy is not None else values.get("proxy"))
    try:
        discovered = asyncio.run(discover_models(body, allow_manual=True))
    except PreflightError as error:
        message = str(error).rstrip(". ")
        if "environment variable" in message and "is not set" in message:
            raise ModelSelectionError(message) from None
        raise ModelSelectionError(f"{message}. Provide --model to select the served model.") from None
    models = discovered["models"]
    if len(models) > 1:
        raise ModelSelectionError("Choose --model: " + ", ".join(models))
    if not models:
        raise ModelSelectionError("No model could be discovered. Provide --model with the served model name.")
    if not getattr(args, "quiet", False):
        _say(f"Using model {models[0]} (only model served)")
    return models[0]
