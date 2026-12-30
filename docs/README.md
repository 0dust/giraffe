# Giraffe documentation

[Back to the README](../README.md)

Start with a small run against a server you already have running. The guides below
describe the current configuration contract (`config_version: 2`).

| Guide | What you will find |
| --- | --- |
| [Running and baselines](running.md) | CLI commands, browser UI, credentials, results and before/after comparisons |
| [Experiments and saved rechecks](experiments.md) | A/A and A/B Load comparisons, two models alternated in one run, plus offline First answer and Answer correctness reassessment |
| [States and lifecycles](states.md) | Every status, run state, stop reason and exit code, with where each appears |
| [Workloads and measurements](workloads.md) | Load patterns, check settings, acceptance criteria and evidence limits |
| [Capturing LMCache events](lmcache-capture.md) | Record what LMCache restored for each request, with one worker or a tensor-parallel group |
| [Multi-turn conversation settings](workloads.md#sampled-conversation-traffic) | Fixed/dynamic pauses, sampled token lengths and turn counts, and a downloadable YAML example |
| [Offline and container use](offline.md) | Dependency wheels, bundled encoding, Hugging Face caches and Docker commands |
| [Resource limits](resources.md) | Disk and RAM limits, response retention and cleanup |

Engine configurations live in [`examples/`](../examples/). Edit their endpoint,
model and limits for your deployment, then use `giraffe validate` and
`giraffe preview` before running them. Validation and preview send no test traffic.

## Investigations

[GPU power during a benchmark](gpu-power.md) compares telemetry sources and
explains when a reading could describe a run. Giraffe does not collect power yet.

## Live validation

| Record | Scope |
| --- | --- |
| [November 10 Linux GPU validation](validation/2026-11-10.md) | Main at `b58fe37` against vLLM 0.33.0 and Ollama 0.40.16 on a Tesla T4 (Linux, CUDA); no other engines or GPUs |

## Historical evidence and designs

| Archive | Scope |
| --- | --- |
| [October 8 engine validation](validation/2026-10-08.md) | Results from the earlier suite on local Ollama and vLLM-Metal; not current-release qualification |

Live engine results apply to the recorded runtime, model and workload. A runnable
example or passing automated test does not qualify every engine or deployment.
