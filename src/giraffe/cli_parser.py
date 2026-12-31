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
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import get_args

import yaml
from pydantic import ValidationError

from giraffe import __version__, reason_codes as rc, states
from giraffe.models import CHECK_NAMES, DATASET_SCORERS, Deployment, RequestPack, RunConfig, RunReport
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


class FullHelp(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.show_advanced = True
        parser.print_help()
        parser.exit()


class RemovedFlag(argparse.Action):
    """Record a removed run flag so parsing can name its replacement after resolving every option."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace._removed_flag = (self.option_strings[0], values)


class ArgumentParser(argparse.ArgumentParser):
    def parse_known_args(self, args=None, namespace=None):
        parsed, extras = super().parse_known_args(args, namespace)
        if hasattr(parsed, "_removed_flag"):
            flag, value = parsed._removed_flag
            raise UsageError(f"{flag} was removed; {removed_flag_replacement(parsed, flag, value)}.")
        return parsed, extras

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


def local_state_file(value: str) -> Path:
    # Check the raw argument before Path normalizes URL and UNC separators.
    path = Path(value)
    if not value.strip() or value.replace("\\", "/").startswith("//") or (
        not path.drive and re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", value.lstrip())
    ):
        raise argparse.ArgumentTypeError("provide a local file path without a URL scheme or network share")
    return path


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise ValueError("must be non-negative")
    return number


def pair_value(value: str) -> str:
    """Reject an option in place of a pair value; newer argparse releases consume it for a fixed nargs."""
    if value.startswith("-"):
        raise argparse.ArgumentTypeError(f"expected ORDER A_REPORT B_REPORT, got {value!r}; "
                                         "start a path that begins with - with ./")
    return value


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
    idle = commands.add_parser("idle-unload", help="Observe idle unloading without contacting the service",
                               description="Read live local snapshots of an already loaded model. "
                                           "Both times count from the last completed request.")
    idle.add_argument("--state-file", type=local_state_file, required=True, metavar="PATH",
                      help="Local JSON snapshot refreshed by the model controller")
    idle.add_argument("--model", required=True, help="Exact model identifier in the snapshot")
    idle.add_argument("--idle-timeout", type=int, required=True, metavar="SECONDS",
                      help="Expected idle timeout in whole seconds (at least 1)")
    idle.add_argument("--observe-for", type=int, required=True, metavar="SECONDS",
                      help="End of the idle window, later than the timeout and at most 86400 seconds")
    idle.add_argument("--min-release-bytes", type=int, metavar="BYTES",
                      help="Also require a drop of at least this many process GPU bytes")
    score = commands.add_parser("score-reply", help="Measure token score drift for a fixed reply on vLLM",
                                description="Replay a fixed continuation on a baseline and optional candidate vLLM target.")
    score.add_argument("--config", required=True, type=Path,
                       help="YAML/JSON with prompt, continuation, repeats, baseline and optional candidate (- reads stdin)")
    score.add_argument("--preview", action="store_true",
                       help="Show the request plan without resolving credentials or sending traffic")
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
    importer.add_argument("--scorer", choices=DATASET_SCORERS, default="judge")
    trial = commands.add_parser("try-example", help="Run one dataset example against one target")
    trial.add_argument("--config", required=True, type=Path)
    trial.add_argument("--case", required=True, dest="fixture_id")
    trial.add_argument("--target", required=True, dest="target_name")
    trial.add_argument("--output", type=Path)
    trial.add_argument("--output-format", choices=["text", "json"], default="text")
    storage_flags(trial)
    questions = commands.add_parser("questions", help="Inspect saved questions without traffic")
    question_commands = questions.add_subparsers(dest="questions_command", required=True)
    show = question_commands.add_parser("show", help="Show a saved question's stack: one numbered row per message")
    show.add_argument("--config", required=True, type=Path, help="YAML/JSON configuration; - reads stdin")
    show.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                      help="Read saved questions from a local request-pack JSON, as run --request-pack would")
    show.add_argument("--case", required=True, dest="fixture_id", help="Saved question ID")
    show.add_argument("--output-format", choices=["text", "json"], default="text")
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
    init.add_argument("--model", help="Served model ID to write; with --url, checked against the served model list")
    init.add_argument("--output", type=Path, default=Path("giraffe.yaml"))
    init.add_argument("--force", action="store_true", help="Replace an existing configuration")
    # Parents of the `runs` subcommands; they are not commands themselves.
    storage = argparse.ArgumentParser(add_help=False)
    storage.add_argument("--runs-dir", type=Path, default=Path("runs"))
    storage.add_argument("--output-format", choices=["text", "json"], default="text")
    storage_flags(storage)
    auto_cleanup_flags(storage)
    cleanup = argparse.ArgumentParser(add_help=False)
    cleanup.add_argument("--runs-dir", type=Path, default=Path("runs"))
    cleanup.add_argument("--older-than", type=nonnegative, dest="older_than_days", metavar="DAYS")
    cleanup.add_argument("--keep-latest", type=nonnegative, metavar="N",
                         help="Keep newest N runs; protected runs count toward N too")
    cleanup.add_argument("--max-total", type=cleanup_size, dest="max_total_bytes", metavar="SIZE",
                         help="Positive target size on disk; use --older-than 0 to remove all unprotected runs")
    cleanup.add_argument("--yes", action="store_true", help="Delete the previewed candidates")
    keep = argparse.ArgumentParser(add_help=False)
    keep.add_argument("run_dir", type=Path, metavar="RUN_DIR")
    keep.add_argument("--off", action="store_true", help="Remove the cleanup protection marker")
    runs = commands.add_parser("runs", help="List, clean up or protect saved runs")
    run_actions = runs.add_subparsers(dest="runs_action", required=True)
    for name, parent, description in (("list", storage, "Show saved-run sizes and limits"),
                                       ("cleanup", cleanup, "Preview or delete old runs"),
                                       ("keep", keep, "Protect a run from cleanup")):
        nested = run_actions.add_parser(name, parents=[parent], help=description)
        nested.set_defaults(command={"list": "storage"}.get(name, name))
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
        run.add_argument("--simultaneous-limit", "--max-concurrency", type=int, help="Simultaneous limit across the suite (default: Not set)")
        run.add_argument("--default-concurrency", type=int, help="Default parallelism for checks (default: 4)")
        run.add_argument("--no-simultaneous-limit", action="store_true", help="Leave simultaneous target requests without a suite ceiling")
        run.add_argument("--max-requests", type=int, help="Maximum inference requests charged across all targets. Not charged: the connection preflight and the readiness probe after a cold-start restart; the report lists them as exempt (default: Not set)")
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
        run.add_argument("--skip-preflight", action="store_true", help="Skip the bounded connection/model probe")
        run.add_argument("--deployment-file", type=Path, help="Bounded deployment JSON for the first target")
        run.add_argument("--metrics-url", help="Separate statistics endpoint for the first target")
        run.add_argument("--lmcache-events", type=local_state_file, metavar="JSONL",
                         help="Check an existing LMCache MP event file before the run and read it after the run")
        run.add_argument("--max-starting-gpu-memory-mib", type=int, metavar="MIB",
                         help="Block before inference if any selected GPU exceeds this MiB limit or cannot be verified (first target)")
        run.add_argument("--gpu-devices", metavar="DEVICES",
                         help="Comma-separated GPU indices or GPU- UUIDs for --max-starting-gpu-memory-mib (first target)")
        run.add_argument("--expected-placement", choices=["gpu", "partial", "cpu"],
                         help="Where the runtime must report the model (first target): gpu = entire model on GPU; partial = any "
                              "amount on GPU, full GPU also passes; cpu = CPU only. Needs --runtime-discovery ollama, or llamacpp "
                              "with a router started with --models-memory-margin (llama.cpp normally keeps some weights on the "
                              "host, so use partial there)")
        run.add_argument("--runtime-discovery", choices=get_args(Deployment.model_fields["discovery"].annotation),
                         help="Model server whose read-only information Giraffe records (first target; default: none)")
        run.add_argument("--host-metrics-url", help="Optional node_exporter endpoint for server host CPU/RAM")
        run.add_argument("--metrics-api-key-env", help="Separate metrics secret reference")
        run.add_argument("--metrics-profile", choices=["unknown", "ollama", "vllm-v1", "vllm-legacy", "sglang", "llamacpp", "tensorrt-llm", "lmdeploy", "tgi", "mtplx", "mlx-lm"], help="Metrics format used by the statistics endpoint")
        for flag in REMOVED_FLAGS:
            run.add_argument(flag, action=RemovedFlag, nargs="?" if flag == "--concurrency" else 0,
                             dest="_removed_flag", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        run.add_argument("--no-stream", action="store_false", default=None, dest="stream", help="Disable streaming responses")
        run.add_argument("--overlap-models", action="store_true", default=None, help="Run targets concurrently within the shared request limit")
        run.add_argument("--fixtures", dest="custom_fixtures", help="Optional custom fixture JSON")
        run.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                         help="Import local request-pack JSON into the portable configuration")
        run.add_argument("--retention", choices=["all", "failures", "none"], help="Keep response text for all requests, failures only, or none. Finding the first different token between two runs needs all in both. Request metadata (timings, status, scores) is always saved. Retention does not cap disk usage; storage limits do")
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
            run.add_argument("--first-case", dest="restart_first_case", metavar="ID",
                             help="Saved question to send as the first inference request after the restart, so its "
                                  "timing includes any model loading (default: the built-in readiness question)")
        common = {"help", "help_all", "config", "url", "model", "api_key_env", "simultaneous_limit",
                  "default_concurrency", "max_requests", "max_duration_seconds", "request_timeout_seconds",
                  "max_output_tokens", "checks", "stream", "baseline", "baseline_name", "output", "output_format", "verbose",
                  "quiet", "fail_on", "junit", "summary_md", "no_html", "from_run", "skip_preflight", "restart", "restart_first_case"}
        advanced = run.add_argument_group("advanced (shown with --help-all)")
        for action in list(run._actions):
            if action.dest not in common:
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
    report.add_argument("--task-result", nargs=3, action="append", metavar=("TARGET", "TASK_ID", "OUTCOME"),
                        help="Include a user-supplied pass, fail, error or timeout in the terminal and --summary-md "
                             "only. Repeat per task. Runs no verifier and leaves the endpoint verdict unchanged.")
    report.add_argument("--html", action="store_true", help="Write a standalone HTML report")
    report.add_argument("--junit", type=Path, metavar="PATH")
    report.add_argument("--summary-md", type=Path, metavar="PATH")
    report.add_argument("--verbose", action="store_true", help="Also print the evidence behind each check's verdict")
    report.add_argument("--output", type=Path, metavar="PATH", help="HTML destination (default: report.html in a run directory, or <file name>.report.html beside any other report file; never the input or a non-Giraffe file)")
    export = commands.add_parser("export", help="Print a sanitized reproduction snapshot as JSON")
    export.add_argument("report", type=Path)
    inspect = commands.add_parser("inspect", help="Print recorded deployment, per-user outcomes, telemetry and comparison JSON")
    inspect.add_argument("report", type=Path)
    compare = commands.add_parser("compare", help="Compare two saved reports without sending requests")
    compare.add_argument("report", type=Path, help="Current run folder or report JSON file")
    _baseline_argument(compare, required=True)
    compare.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Runs directory for named baselines")
    compare.add_argument("--output-format", choices=["text", "json"], default="text")
    recheck = commands.add_parser("recheck", help="Reassess First answer or Answer correctness using a saved run")
    recheck.add_argument("report", type=Path, help="Run folder or report JSON file")
    revised_limit = recheck.add_mutually_exclusive_group(required=True)
    revised_limit.add_argument("--first-output-ms", type=float, metavar="MS",
                               help="Revised First answer limit in milliseconds")
    revised_limit.add_argument("--min-correctness", type=float, metavar="FRACTION",
                               help="Revised minimum for built-in Answer correctness (0 to 1)")
    recheck.add_argument("--target", metavar="NAME", help="Required when the report has multiple targets")
    experiment = commands.add_parser(
        "experiment", help="Compare matched load points across saved report pairs",
        description="Compare observed differences at one load point across saved report pairs. "
                    "Positive performance differences favor B. Reports may show other changes alongside the setting tested.",
    )
    experiment.add_argument("--target", required=True, metavar="NAME", help="Target shared by both runs")
    experiment.add_argument("--point", required=True, metavar="ID", help="Load point ID shared by both runs")
    experiment.add_argument("--pair", required=True, action="append", nargs=3, type=pair_value,
                            metavar=("ORDER", "A_REPORT", "B_REPORT"),
                            help="Repeat for each pair. ORDER is AB or BA, with report paths always given as A then B")
    models = commands.add_parser(
        "compare-models", help="Alternate two models over the same questions and pair their answer times",
        description="Send the Answer correctness questions to a configuration's two targets in alternating order, "
                    "one request at a time, and report the median time ratio and win count for each question. "
                    "The first target is A and the second is B.",
    )
    models.add_argument("--config", required=True, type=Path,
                        help="YAML/JSON run configuration with exactly two targets (- reads stdin)")
    models.add_argument("--request-pack", dest="request_pack_file", metavar="PATH",
                        help="Compare the questions in a local request-pack JSON, as run --request-pack would")
    models.add_argument("--rounds", type=int, default=8, metavar="N",
                        help="Pairs to run for each question, 1 to 100 (default: 8; fewer than 6 is inconclusive)")
    models.add_argument("--preview", action="store_true",
                        help="Show the request plan without resolving credentials or sending traffic")
    for command in (idle, score, recheck, experiment, models):
        command.add_argument("--output-format", choices=["text", "json"], default="text",
                             help="Result format on stdout")
        command.add_argument("--json", action="store_const", const="json", dest="output_format",
                             help="Alias for --output-format json")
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


def _unique_reply_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise yaml.YAMLError()
        fields[key] = value
    return fields


class _ReplyLoader(yaml.SafeLoader):
    def compose_mapping_node(self, anchor):
        node = super().compose_mapping_node(anchor)
        # Check explicit fields before YAML expands merges so inherited defaults can be overridden.
        _unique_reply_fields((key.value, value) for key, value in node.value)
        return node


def _parse_reply_config(raw: str | bytes):
    # YAML folds literal U+0085 and splits JSON surrogate pairs, changing fixed text.
    try:
        try:
            return json.loads(raw, object_pairs_hook=_unique_reply_fields)
        except json.JSONDecodeError:
            return yaml.load(raw, Loader=_ReplyLoader)
    except (ValueError, LookupError, AttributeError, TypeError, OverflowError, RecursionError):
        # Tagged YAML constructors can raise built-in exceptions containing private text.
        raise yaml.YAMLError() from None


def load_configuration(path: Path, *, preserve_json_text: bool = False) -> dict:
    if path != Path("-") and not path.exists():
        raise ValueError(f"config file not found: {path}")
    raw = sys.stdin.read() if path == Path("-") else path.read_bytes()
    values = _parse_reply_config(raw) if preserve_json_text else yaml.safe_load(raw)
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML/JSON object")
    return values


def _say(message: str) -> None:
    from giraffe.cli import _say as say

    say(message)


# Removed run flags and commands, with what replaces them.
REMOVED_FLAGS = {"--nonstream": "use --no-stream", "--structured-output": "add json to --checks",
                 "--tool-calling": "add tools to --checks", "--metrics": "add gpu to --checks",
                 "--concurrency": "use --simultaneous-limit N --default-concurrency N"}
REMOVED_COMMANDS = {"storage": "runs list", "cleanup": "runs cleanup", "keep": "runs keep"}


def removed_flag_replacement(parsed: argparse.Namespace, flag: str, value: str | None) -> str:
    """What replaces a removed flag; --concurrency keeps only the halves the parsed flags leave unset."""
    if flag != "--concurrency":
        return REMOVED_FLAGS[flag]
    try:
        value = str(int(value))
    except (TypeError, ValueError):
        value = "N"
    parts = []
    if parsed.simultaneous_limit is None and not parsed.no_simultaneous_limit:
        parts.append(f"--simultaneous-limit {value}")
    if parsed.default_concurrency is None:
        parts.append(f"--default-concurrency {value}")
    if not parts:
        return "remove it, since your other concurrency flags already set both values"
    return "use " + " ".join(parts)


def reject_removed_command(arguments: list[str]) -> None:
    """Name the replacement of a removed command; subcommand names are never abbreviated."""
    if arguments and arguments[0] in REMOVED_COMMANDS:
        raise UsageError(f"giraffe {arguments[0]} was removed; use giraffe {REMOVED_COMMANDS[arguments[0]]}.")


# Flags that only describe a new target; a saved or file configuration already has its targets.
TARGET_FLAGS = ("url", "model", "api_key_env")
# Flags that change the first configured target.
FIRST_TARGET_FLAGS = ("deployment_file", "metrics_url", "metrics_api_key_env", "metrics_profile", "host_metrics_url",
                      "max_starting_gpu_memory_mib", "gpu_devices", "expected_placement", "runtime_discovery")
# RunConfig fields set by a flag of another name, and the flags that leave a field unset.
FIELD_DESTINATIONS = {"concurrency": "simultaneous_limit"}
UNSET_FLAGS = {"no_max_requests": "max_requests", "no_max_duration": "max_duration_seconds",
               "no_simultaneous_limit": "concurrency"}
# Flags (destinations) that configuration() applies over a saved or file configuration.
OVERRIDE_DESTINATIONS = frozenset({
    *(name for name in RunConfig.model_fields if name not in {"checks", "limits"}),
    *RunConfig.model_fields["limits"].annotation.model_fields,
    "checks", "default_concurrency", "simultaneous_limit", "no_max_requests", "no_max_duration",
    "no_simultaneous_limit", "request_pack_file", *FIRST_TARGET_FLAGS})


def from_overrides(command: argparse.ArgumentParser) -> list[str]:
    """The visible flags of a run command that override a configuration loaded with --from."""
    return [action.option_strings[0] for action in command._actions
            if action.dest in OVERRIDE_DESTINATIONS and action.option_strings and action.help != argparse.SUPPRESS]



def _images_omitted(pack) -> bool:
    try:
        return RequestPack.model_validate(pack).images_omitted
    except ValidationError:
        return False


def embed_request_pack_file(values: dict, path: str) -> None:
    """Embed a local request-pack file into config values, as `run --request-pack` does."""
    if values.get("request_pack") is not None and not _images_omitted(values["request_pack"]):
        raise ValueError("Do not combine an inline request_pack with --request-pack")
    if values.get("custom_fixtures"):
        raise ValueError("request_pack cannot be combined with custom_fixtures")
    if "://" in path:
        raise ValueError("--request-pack requires a local JSON file path")
    from giraffe.request_pack import load_request_pack

    values["request_pack"] = load_request_pack(path).model_dump(mode="json")
    values["request_source"] = "request_pack"

def configuration(args: argparse.Namespace, *, saved: dict | None = None,
                  opened: dict[str, Path] | None = None, config_type: type[RunConfig] = RunConfig) -> RunConfig:
    """The RunConfig for parsed run arguments.

    `saved` is the configuration of the `--from` run when the caller already read it. `opened` receives every
    file this read (by what it is), exactly as opened, for the run's output check.
    """
    values = {}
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
    targets = values["targets"]
    if isinstance(targets, list) and targets and isinstance(targets[0], dict):
        _apply_first_target_flags(args, targets[0])
    args._configuration_input = values
    return config_type.model_validate(values)


def _apply_first_target_flags(args: argparse.Namespace, target: dict) -> None:
    if args.deployment_file:
        from giraffe.deployment import load_metadata
        target.setdefault("deployment", {}).update(load_metadata(args.deployment_file))
    for key in ("metrics_url", "metrics_api_key_env", "metrics_profile", "host_metrics_url"):
        if getattr(args, key) is not None:
            target[key] = getattr(args, key)
    declared = {key: value for key, value in (("expected_placement", args.expected_placement),
                                              ("discovery", args.runtime_discovery)) if value is not None}
    if declared:
        deployment = target.get("deployment", {})
        if not isinstance(deployment, dict):
            raise ValueError("deployment must be an object")
        target["deployment"] = {**deployment, **declared}
    if args.max_starting_gpu_memory_mib is None and args.gpu_devices is None:
        return
    guard = target.get("starting_gpu_memory")
    if guard is not None and not isinstance(guard, dict):
        raise ValueError("starting_gpu_memory must be an object with max_mib and devices")
    settings = dict(guard or {})
    if args.max_starting_gpu_memory_mib is not None:
        settings["max_mib"] = args.max_starting_gpu_memory_mib
    if args.gpu_devices is not None:
        settings["devices"] = [device.strip() for device in args.gpu_devices.split(",")]
    target["starting_gpu_memory"] = settings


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
        if error.code == rc.API_KEY_ENV_NOT_SET:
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
