<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/giraffe-dark.svg">
    <img alt="Giraffe" src="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/giraffe-light.svg" width="300">
  </picture>
</p>

<h3 align="center">Check whether your self-hosted LLM performs as expected.</h3>

<p align="center">
  Throughput benchmarks don't read the answers. Eval suites don't apply production load.<br>
  Giraffe does both in one run: it sends your prompts at the load you expect, grades every answer,<br>
  times every response and compares the result with your last good run.
</p>

<p align="center">
  <a href="https://pypi.org/project/giraffe-llm/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/giraffe-llm"></a>
  <a href="https://github.com/0dust/giraffe/actions/workflows/checks.yml"><img alt="CI checks" src="https://github.com/0dust/giraffe/actions/workflows/checks.yml/badge.svg?branch=main&amp;event=push"></a>
  <a href="https://github.com/0dust/giraffe/blob/main/LICENSE"><img alt="License Apache 2.0" src="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/badges/license.svg"></a>
  <a href="https://discord.gg/GBefPbWebr"><img alt="Join the Giraffe Discord" src="https://raw.githubusercontent.com/0dust/giraffe/main/docs/assets/badges/discord.svg"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#proof-one-setting-before-and-after">Before and after</a> ·
  <a href="https://github.com/0dust/giraffe/blob/main/docs/checks.md">Checks</a> ·
  <a href="https://github.com/0dust/giraffe/blob/main/docs/README.md">Docs</a> ·
  <a href="https://discord.gg/GBefPbWebr">Discord</a>
</p>

<p align="center">
  <img alt="A live Giraffe run in the browser UI: failing requests marked Correct but over the time limit, then the launch, the test conditions running and the load test failing" src="https://raw.githubusercontent.com/0dust/giraffe/a76f3ae3a526cb8e2c601ec6f93229e644c0acc2/docs/assets/readme/hero-load-test.gif" width="100%">
</p>

<p align="center"><sub>
  Qwen2.5 32B on Ollama with one request slot, on an Apple M5 Pro. Every answer is correct,
  yet at four requests in flight almost every response misses the 6-second limit.
  The 2½-minute run is sped up.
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

## Examples from recorded runs

A few failures Giraffe caught on real servers. Each links to its evidence.

<table>
  <tr>
    <th width="33%" align="left">Correct, but too late</th>
    <th width="33%" align="left">Fast, but wrong</th>
    <th width="33%" align="left">Valid, but the wrong call</th>
  </tr>
  <tr valign="top">
    <td>All 34 JSON answers were correct at four requests in flight. 32 of them missed the 6-second limit. One Ollama setting fixed it.<br><br><a href="#proof-one-setting-before-and-after">See the before and after</a></td>
    <td>With Ollama's default 4,096-token context, 19 of 45 recall answers came back wrong, every one with HTTP 200 and no error. At 8,192 tokens, 44 of 45 were right.<br><br><a href="https://github.com/0dust/giraffe/blob/main/docs/samples/README.md#ollama-context-comparison">Inspect the answers</a></td>
    <td>The prompt asked for customer <code>C-41442</code>. The model called <code>search_orders</code> with <code>C-41422</code>. Giraffe compared the arguments without running the tool.<br><br><a href="https://github.com/0dust/giraffe/blob/main/docs/samples/README.md#tool-call-mismatch">Inspect the request</a></td>
  </tr>
</table>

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
giraffe run --url http://127.0.0.1:11434/v1 --html
```

The default run checks access, valid responses, answer correctness and time to
the first answer. Reports are saved as JSON and HTML in `runs/`, where `giraffe ui`
also lists them.

## Proof: one setting, before and after

An order-extraction app needs the right `order_id`, `status` and `quantity` as
JSON within 6 seconds. We ran the same six prompts and limits twice, changing only
`OLLAMA_NUM_PARALLEL` from 1 to 4.

With one slot, every request Giraffe flagged had a correct answer. It was late:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/0dust/giraffe/a76f3ae3a526cb8e2c601ec6f93229e644c0acc2/docs/assets/readme/late-requests-dark.png">
  <img alt="Giraffe's failing-request list: order-extraction requests marked Correct, taking 6.3 and 8.1 seconds, with the timing limit exceeded" src="https://raw.githubusercontent.com/0dust/giraffe/a76f3ae3a526cb8e2c601ec6f93229e644c0acc2/docs/assets/readme/late-requests-light.png" width="100%">
</picture>

| At four requests in flight | One Ollama slot | Four Ollama slots |
| :-- | --: | --: |
| Correct JSON answers | 34 of 34 | 63 of 63 |
| Responses over 6 seconds | **32 of 34** | **0 of 63** |
| p95 completion time | 8.3 s | 4.5 s |
| Load test | Failed | Passed |

Compared with the one-slot run as its baseline, the four-slot run passed the
four-request stage and showed no regression anywhere else:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/0dust/giraffe/a76f3ae3a526cb8e2c601ec6f93229e644c0acc2/docs/assets/readme/compare-timing-dark.png">
  <img alt="Giraffe's baseline comparison at four requests in flight: median full response time 7,820.9 ms in the baseline and 3,814.9 ms now, a 51.2% drop, with a warning that the baseline server ran one request at a time" src="https://raw.githubusercontent.com/0dust/giraffe/a76f3ae3a526cb8e2c601ec6f93229e644c0acc2/docs/assets/readme/compare-timing-light.png" width="100%">
</picture>

<sub>Qwen2.5 32B Instruct (Q4_K_M), Ollama 0.40.17, Apple M5 Pro with 64 GB, 60-second
load stages. Synthetic orders; the limit was chosen for the demo. Giraffe found the
failure and verified the fix; it does not tune your server.
[Protocol, counts and all three reports](https://github.com/0dust/giraffe/blob/main/docs/samples/README.md#orders-under-load-one-ollama-setting-before-and-after).</sub>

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

## How it works

1. Point Giraffe at any OpenAI-compatible endpoint: vLLM, SGLang, llama.cpp,
   Ollama, TGI, LMDeploy, TensorRT-LLM, or a gateway in front of them.
2. Choose checks and limits. Use the built-in questions or your own prompts with
   expected answers, JSON fields or tool-call arguments.
3. Giraffe holds a fixed number of requests in flight, or sends them at set rates,
   and grades and times every response while the load runs.
4. Every request is saved with its prompt, answer, score and timing. Save a good
   run as a baseline; after an engine upgrade, a model swap or a config change,
   run again to see what got better, what got worse and what can't be compared
   fairly.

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

## Where Giraffe fits

| | Throughput benchmarks<br><sub>AIPerf, GuideLLM, `vllm bench serve`</sub> | Eval frameworks<br><sub>promptfoo, lm-evaluation-harness</sub> | Giraffe |
| :-- | :-: | :-: | :-: |
| Holds a set concurrency or arrival rate | Yes | Partial: parallelism cap | Yes |
| Grades every answer under that load | No | No | Yes |
| Built-in baseline comparison | Partial: comparison plots | Partial: side-by-side view | Yes |

<sub>From each project's documentation, November 2026.</sub>

Use them together. A benchmark sweep finds peak throughput, and an eval suite
measures broad model quality. Giraffe tells you whether your prompts still pass
your limits on your deployment.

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
