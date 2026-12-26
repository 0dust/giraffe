"""Small current-schema starter configurations, available in every wheel."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import yaml

from giraffe.models import DEFAULT_CHECKS, RunConfig

ENGINES = {
    "ollama": (11434, "ollama"),
    "vllm": (8000, "vllm-v1"),
    "sglang": (30000, "sglang"),
    "llamacpp": (9931, "llamacpp"),
    "tgi": (8080, "tgi"),
    "lmdeploy": (23333, "lmdeploy"),
    "tensorrt-llm": (8000, "tensorrt-llm"),
    "mlx-lm": (8080, "mlx-lm"),
}


def write_config(output: Path, *, engine: str, url: str | None = None, model: str | None = None,
                 force: bool = False) -> None:
    if output.exists() and not force:
        raise ValueError(f"Configuration already exists: {output}; use --force to overwrite it")
    if model is not None and not model.strip():
        raise ValueError("--model must not be empty")
    port, profile = ENGINES[engine]
    target = {"name": engine, "url": url or f"http://127.0.0.1:{port}/v1",
              "model": model or "replace-with-served-model-id", "metrics_profile": profile}
    values = {"config_version": 2, "targets": [target], "checks": list(DEFAULT_CHECKS),
              "max_requests": None, "default_concurrency": 4}
    # Validate before discovery so invalid URLs cannot create an unusable file.
    RunConfig.model_validate(values)
    if url:
        from giraffe.preflight import ModelDiscovery, PreflightError, discover_models
        from giraffe.terminal_summary import visible_text
        unchecked = "Note: could not check --model; the server's model list was unavailable or empty."
        try:
            discovered = asyncio.run(discover_models(ModelDiscovery(url=url), allow_manual=True))
            models = discovered["models"]
            # Server-supplied IDs may hold terminal control characters; escape them for display only.
            served = ", ".join(visible_text(item) for item in models)
            if model is not None:
                if not models:
                    print(unchecked, file=sys.stderr)
                elif model not in models:
                    print(f"Warning: {visible_text(model)} is not in the served model list: {served}",
                          file=sys.stderr)
            elif len(models) == 1:
                target["model"] = models[0]
            elif models:
                print(f"Served models: {served}", file=sys.stderr)
                print(f"Note: set targets[].model in {output} to one of them.", file=sys.stderr)
            else:
                print("Note: set targets[].model to the served model ID; discovery found no model list or no models.",
                      file=sys.stderr)
        except PreflightError:
            print("Warning: model discovery unavailable; set targets[].model before running."
                  if model is None else unchecked, file=sys.stderr)
    comments = ("# url: OpenAI-compatible API base for your running server.\n"
                "# model: exact served model ID; replace the placeholder before running.\n"
                "# checks: select the checks to run (giraffe describe lists all checks).\n"
                "# max_requests: inference requests charged across all targets; null leaves it unset.\n"
                "# Connection preflight and readiness after a cold-start restart are exempt in the report.\n"
                "# Scheduled requests can use budget without being sent to the endpoint.\n"
                "# default_concurrency: parallel requests per check; 1 runs serially.\n"
                "# request_options: optional extra request fields, e.g. reasoning_effort or chat_template_kwargs for reasoning models.\n"
                "#   example: https://github.com/0dust/giraffe/blob/main/examples/reasoning.yaml\n")
    with output.open("w" if force else "x", encoding="utf-8") as file:
        file.write(comments + yaml.safe_dump(values, sort_keys=False))
