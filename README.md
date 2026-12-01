<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/giraffe-dark.svg">
    <img alt="Giraffe" src="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/giraffe-light.svg" width="300">
  </picture>
</p>

<h3 align="center">Check whether your self-hosted LLM performs as expected.</h3>

<p align="center">
  <a href="https://pypi.org/project/giraffe-llm/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/giraffe-llm"></a>
  <a href="https://github.com/0dust/giraffe/actions/workflows/checks.yml"><img alt="CI checks" src="https://github.com/0dust/giraffe/actions/workflows/checks.yml/badge.svg?branch=main&amp;event=push"></a>
  <a href="https://github.com/0dust/giraffe/blob/main/LICENSE"><img alt="License Apache 2.0" src="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/badges/license.svg"></a>
  <a href="https://discord.gg/GBefPbWebr"><img alt="Join the Giraffe Discord" src="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/badges/discord.svg"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="https://github.com/0dust/giraffe/blob/main/docs/checks.md">Checks</a> ·
  <a href="https://github.com/0dust/giraffe/blob/main/docs/README.md">Docs</a> ·
  <a href="https://discord.gg/GBefPbWebr">Discord</a>
</p>

## About

Giraffe has built-in tests to check whether your LLM deployment continues to operate reliably and meet your requirements under changing conditions.

You can choose the tests, set limits like p95 time to first visible answer and run. Save the best runs as baselines and repeat the same tests whenever required. For example, if you switch models or upgrade your inference engine, you can rerun the same tests to check that your deployment still meets your requirements.

Giraffe helps you answer questions like:

- Do answers that pass individually still pass when requests run concurrently?
- Which tested traffic rates meet our correctness and response-time limits?
- After a server upgrade, which checks or measurements got worse?

## See a run

<p align="center">
  <img alt="A Giraffe run in the browser UI from start to finish: load a saved setup, connect, choose response validity, first answer and a load test, review the 6-second limit, launch load stages from 1 to 8 requests in flight, see the failed stages turn red, read the verdict and inspect requests that were correct but too slow" src="https://raw.githubusercontent.com/0dust/giraffe/46dd9e4ff95efcfff1a5252d21ed97ad6d784932/docs/assets/readme/ui-walkthrough.gif" width="100%">
</p>

<p align="center"><sub>
  A real run on Qwen2.5 32B (Ollama, one request slot, Apple M5 Pro), fast-forwarded.
  All 206 answers are correct, yet from 3 requests in flight, responses start missing the 6-second limit.
</sub></p>

## What it checks

Giraffe ships 20 checks in five areas. Pick any mix for a run and set your own limits.

| Area | Checks |
| :-- | :-- |
| **Answers** | Expected answers, JSON fields and types, tool-call names and arguments, long-context recall, agreement across repeats |
| **Speed** | Time to first answer, completion time, generation pace, stalls mid-stream |
| **Load** | Fixed concurrency, steady and Poisson arrival rates, bursts, concurrent multi-turn conversations, many users sharing slots |
| **Resilience** | Cancellation and timeouts, recovery after heavy load, scaling down a replica |
| **Server** | GPU telemetry, prompt-cache reuse, LiteLLM gateway access, quotas and spend attribution |

Each check has a CLI ID and its own limits. See the
[full catalog](https://github.com/0dust/giraffe/blob/main/docs/checks.md).

## Quick start

You need Python 3.11+ on macOS or Linux, and a model server that is already running.

```sh
python3 -m venv .venv && source .venv/bin/activate
python -m pip install "giraffe-llm==0.1.0a2"
giraffe ui
```

Open the link it prints, paste your server's address, choose checks and press
**Launch**. Or stay in the terminal:

```sh
giraffe run --url http://127.0.0.1:11434/v1
```

The default run checks access, valid responses, answer correctness and time to
the first answer. Reports are saved as JSON and HTML in `runs/`, where `giraffe ui`
also lists them.

## Gate deployments in CI

Run the same checks on every change and fail the job on a regression. The Action
uploads the reports and writes a job summary:

```yaml
steps:
  - uses: actions/checkout@v4
  - uses: 0dust/giraffe@v0.1.0a2
    with:
      url: http://127.0.0.1:8000/v1
      model: your-model
      checks: access,serving,correctness,first_output,load
      baseline: baselines/known-good.json
      fail-on: fail
```

JUnit and Markdown summaries, exit policies and saved-run exports are described in
the [CI guide](https://github.com/0dust/giraffe/blob/main/docs/running.md#ci-output-and-exit-policy).

## Engines

`giraffe init --engine <name>` writes a starter configuration. Examples:
[Ollama](https://github.com/0dust/giraffe/blob/main/examples/local.yaml) ·
[vLLM](https://github.com/0dust/giraffe/blob/main/examples/vllm.yaml) ·
[SGLang](https://github.com/0dust/giraffe/blob/main/examples/sglang.yaml) ·
[llama.cpp](https://github.com/0dust/giraffe/blob/main/examples/llamacpp.yaml) ·
[TGI](https://github.com/0dust/giraffe/blob/main/examples/tgi.yaml) ·
[LMDeploy](https://github.com/0dust/giraffe/blob/main/examples/lmdeploy.yaml) ·
[TensorRT-LLM](https://github.com/0dust/giraffe/blob/main/examples/tensorrt-llm.yaml) ·
[reasoning models](https://github.com/0dust/giraffe/blob/main/examples/reasoning.yaml).

Live runs are recorded for
[vLLM 0.33 and Ollama 0.40 on NVIDIA T4 GPUs](https://github.com/0dust/giraffe/blob/main/docs/validation/2026-11-10.md)
and for Ollama on Apple silicon. The other engines are covered by examples and
automated tests.

## Compare with other tools

| | Throughput benchmarks<br><sub>AIPerf, GuideLLM, `vllm bench serve`</sub> | Eval frameworks<br><sub>promptfoo, lm-evaluation-harness</sub> | Giraffe |
| :-- | :-: | :-: | :-: |
| Holds a set concurrency or arrival rate | Yes | Partial: parallelism cap | Yes |
| Scores answers during a run | [AIPerf accuracy benchmarks](https://docs.nvidia.com/aiperf/accuracy/accuracy-benchmarking) | [promptfoo assertions](https://www.promptfoo.dev/docs/configuration/expected-outputs/) | Yes |
| Built-in baseline comparison | Partial: comparison plots | Partial: side-by-side view | Yes |

<sub>From each project's documentation, November 2026.</sub>

## Documentation

| Guide | What's in it |
| :-- | :-- |
| [Running and baselines](https://github.com/0dust/giraffe/blob/main/docs/running.md) | CLI, browser UI, credentials, results, baselines, CI, Docker |
| [Workloads and measurements](https://github.com/0dust/giraffe/blob/main/docs/workloads.md) | Load patterns, your own prompts, conversations, pass criteria |
| [Checks](https://github.com/0dust/giraffe/blob/main/docs/checks.md) | Every check, its defaults and result states |
| [Offline use](https://github.com/0dust/giraffe/blob/main/docs/offline.md) · [Resource limits](https://github.com/0dust/giraffe/blob/main/docs/resources.md) | Air-gapped installs, disk and memory limits |
| [Sample reports](https://github.com/0dust/giraffe/blob/main/docs/samples/README.md) | The recorded runs behind this page, with full reports |

## Status and community

Giraffe is in alpha: pre-releases on PyPI, with breaking changes possible between
them. It is licensed under [Apache 2.0](https://github.com/0dust/giraffe/blob/main/LICENSE).

[Join the Discord](https://discord.gg/GBefPbWebr) for help with runs and reports, or
[open an issue](https://github.com/0dust/giraffe/issues) with your Giraffe version,
engine, model and steps to reproduce. Remove API keys and private prompts before
sharing a report. [Contributing guide](https://github.com/0dust/giraffe/blob/main/CONTRIBUTING.md).
