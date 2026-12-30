"""Basic facts about each inference engine, defined once.

A data table only: the code that reads an engine's responses stays with its feature.
This module imports nothing from Giraffe, so any module can use it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class Engine:
    id: str
    name: str
    port: int | None  # Default port; None when Giraffe offers no address for it.
    metrics_profiles: tuple[str, ...]  # targets[].metrics_profile values; `giraffe init` writes the first.
    reads_metrics: bool  # Whether telemetry.py can read those profiles.
    discovery: str | None  # deployment.discovery value; it is recorded as the runtime engine, so it equals the ID.
    # Evidence that a cancelled request stopped on the server. None: Giraffe makes no claim about the engine.
    server_stop: Literal["confirmed", "capacity_only", "unsupported"] | None
    # Quick fill sets the profile because the engine cannot be recognized from its /metrics.
    quick_fill_sets_profile: bool = False
    # Why the engine is not offered there; None when it is offered.
    init_omitted: str | None = None
    quick_fill_omitted: str | None = None


# Quick fill and `giraffe init` list engines in this order.
ENGINES = (
    Engine(id="ollama", name="Ollama", port=11434, metrics_profiles=("ollama",), reads_metrics=False,
           discovery="ollama", server_stop="capacity_only"),
    Engine(id="vllm", name="vLLM", port=8000, metrics_profiles=("vllm-v1", "vllm-legacy"), reads_metrics=True,
           discovery="vllm", server_stop="confirmed"),
    Engine(id="sglang", name="SGLang", port=30000, metrics_profiles=("sglang",), reads_metrics=True,
           discovery="sglang", server_stop="confirmed"),
    Engine(id="lmstudio", name="LM Studio", port=1234, metrics_profiles=(), reads_metrics=False,
           discovery=None, server_stop=None,
           init_omitted="Giraffe has no LM Studio metrics profile to write, so only its address is offered."),
    Engine(id="llamacpp", name="llama.cpp", port=9931, metrics_profiles=("llamacpp",), reads_metrics=True,
           discovery="llamacpp", server_stop="unsupported"),
    Engine(id="mlx-lm", name="mlx-lm", port=8080, metrics_profiles=("mlx-lm",), reads_metrics=False,
           discovery=None, server_stop="unsupported", quick_fill_sets_profile=True),
    Engine(id="tgi", name="TGI", port=8080, metrics_profiles=("tgi",), reads_metrics=True,
           discovery="tgi", server_stop="unsupported"),
    Engine(id="lmdeploy", name="LMDeploy", port=23333, metrics_profiles=("lmdeploy",), reads_metrics=True,
           discovery="lmdeploy", server_stop="unsupported"),
    Engine(id="tensorrt-llm", name="TensorRT-LLM", port=8000, metrics_profiles=("tensorrt-llm",), reads_metrics=False,
           discovery="tensorrt-llm", server_stop="unsupported", quick_fill_sets_profile=True),
    Engine(id="mtplx", name="MTPLX", port=None, metrics_profiles=("mtplx",), reads_metrics=True,
           discovery=None, server_stop=None,
           init_omitted="Giraffe supports MTPLX as a metrics format only.",
           quick_fill_omitted="Giraffe supports MTPLX as a metrics format only."),
)

INIT_ENGINES = {engine.id: engine for engine in ENGINES if engine.init_omitted is None}
PROFILE_ENGINES = {profile: engine.id for engine in ENGINES for profile in engine.metrics_profiles}
METRICS_PROFILES = ("unknown", *PROFILE_ENGINES)
DISCOVERY_VALUES = ("none", *(engine.discovery for engine in ENGINES if engine.discovery))
