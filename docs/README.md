# Giraffe documentation

[Back to the README](../README.md)

Start with a small run against a server you already have running. The guides below
describe the current configuration contract (`config_version: 2`).

| Guide | What you will find |
| --- | --- |
| [Running and baselines](running.md) | CLI commands, browser UI, credentials, results, before/after comparisons and the GitHub Action |
| [Checks](checks.md) | Every check, its CLI ID, server observations, defaults and result states |
| [States and lifecycles](states.md) | Every status, run state, stop reason and exit code, with where each appears |
| [Workloads and measurements](workloads.md) | Load patterns, check settings, acceptance criteria and evidence limits |
| [Multi-turn conversation settings](workloads.md#sampled-conversation-traffic) | Fixed/dynamic pauses, sampled token lengths and turn counts, and a downloadable YAML example |
| [Offline and container use](offline.md) | Dependency wheels, bundled encoding, Hugging Face caches and Docker commands |
| [Resource limits](resources.md) | Disk and RAM limits, response retention and cleanup |
| [Gateway access policy](gateway-access.md), [quotas and priorities](gateway-policy.md), [usage attribution](gateway-attribution.md) | Opt-in LiteLLM gateway checks |
| [Sample reports](samples/README.md) | Recorded runs behind the README examples, with full reports to download |

Engine configurations live in [`examples/`](../examples/). Edit their endpoint,
model and limits for your deployment, then use `giraffe validate` and
`giraffe preview` before running them. Validation and preview send no test traffic.
The workload guide identifies examples that still exercise legacy migration.

## Live validation

| Record | Scope |
| --- | --- |
| [November 10 Linux GPU validation](validation/2026-11-10.md) | Main at `b58fe37` against vLLM 0.33.0 and Ollama 0.40.16 on a Tesla T4 (Linux, CUDA); no other engines or GPUs |

## Historical evidence and designs

| Archive | Scope |
| --- | --- |
| [October 8 engine validation](validation/2026-10-08.md) | Results from the earlier suite on local Ollama and vLLM-Metal; not current-release qualification |
| [Concurrent load design](concurrent-load-design.md) | Superseded design retained for context; use the current Load test reference for configuration |

Live engine results apply to the recorded runtime, model and workload. A runnable
example or passing automated test does not qualify every engine or deployment.
