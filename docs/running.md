# Running Giraffe and comparing baselines

[Documentation index](README.md) · [Installation](../README.md)

Start your inference server separately. Giraffe connects to an existing
OpenAI-compatible text endpoint; it does not start the inference engine.

## Start your run

This example assumes Ollama already serves a model. Change the URL for your deployment:

```sh
giraffe run --url http://127.0.0.1:11434/v1
```

Inference and judge URLs accept an `api-version` query in `YYYY-MM-DD` or
`YYYY-MM-DD-preview` form, as required by the
[versioned Azure OpenAI API](https://learn.microsoft.com/en-us/azure/foundry/openai/reference#rest-api-versioning).
Use an API base or a complete `/chat/completions` URL; Giraffe preserves the
version when building completion and model-list requests. For example:

```sh
giraffe run --url "https://RESOURCE.openai.azure.com/openai/deployments/DEPLOYMENT?api-version=2024-02-01" --model DEPLOYMENT
```

Other query parameters, embedded credentials and fragments remain rejected.
Keep authentication in `api_key_env` (Bearer authentication) or `headers_env`
(custom headers), referring to environment variables. For Azure's `api-key`
header, set `headers_env: {api-key: AZURE_OPENAI_API_KEY}` on the target in your
configuration and define that environment variable before running Giraffe.
A custom `Authorization` header overrides the bearer token from `api_key_env`.
A custom `Accept` header overrides the default. Both overrides ignore header
name capitalization. Use a single spelling for each header.

The model is auto-detected when only one is served. If several are served, add
`--model MODEL_ID`; if discovery is unsupported, supply the model explicitly.
The shared CLI and UI default checks are `access, serving, correctness, first_output`:
endpoint access, serving success, known-answer correctness and time to the first
useful answer. The default p95 first-output limit is 10,000 ms; override it with
`--first-output-ms` or YAML `limits.first_output_ms` for your service.
Results appear in the terminal and in `runs/<timestamp>/report.json` and
`report.html`. The command exits when done.

On native Windows, preview and launch can warn that the open-file guard was skipped.
Windows uses a different resource model from the Unix open-file limit. The run
continues with the configured concurrency and request limits.

In an interactive terminal, `giraffe run` updates the current stage, finished request count
and elapsed time in place. A progress bar appears for conditions with an exact planned request
count. The latest condition shows its result in colour. The first condition with
a failure or request error stays below the stage name. When scoring finishes,
the display uses the saved check verdict and reason. A failed built-in answer
check can show the expected and received answer. Set `--retention none` to suppress
these live excerpts.
Press **i** in the live terminal to inspect the pinned failure. Press **i** again to close it.
The suite continues in both views. The inspector shows the target, condition and check,
plus the matching request ID, fixture, timings and available prompt and answer excerpts.
**Ctrl+Z** suspends the run; the live view and the **i** key resume after `fg`. On native Windows the live view runs without the **i** inspector and **Ctrl+Z**; the rerun command is still printed after the report is saved.
After the report is saved, copy the printed `giraffe run --from … --checks …` command to
rerun the failed check on the saved targets. When selecting that check alone would
change shared request settings or drop the Load traffic used to score request-pack
correctness, the command reruns the original selection.
During traffic, the display shows how many requests are in flight, the age of the oldest,
and the time since the last completion. In short terminals, those counts and the
progress bar appear above the details so you can follow the run. Checks scored only at the
end appear in the final results. Set `NO_COLOR=1` for labels without colour. Use `--verbose`
for scrolling stage lines. Redirected output and CI also use scrolling lines.

When a performance value is unavailable, the report counts the reasons recorded
for requests in the selected window. For example, a reply with no answer text
and a reply that reached the client's read timestamp limit can both lack a
last-answer time. The report counts those causes separately. If the source
recorded no reason, the report says how many requests lack that measurement.
The request's `missing_reasons` in `report.json` keeps these codes even when
response text is omitted.

Standard built-in answer fixtures, including `short.copy`, use `max_output_tokens` as their
output allowance. For a reasoning model that exhausts its budget before answering,
raise it with `--max-output-tokens 2048` or YAML `max_output_tokens: 2048`. In the web UI,
set `max_output_tokens` under **Launch** > **Edit advanced configuration** > **Advanced editor**.
Unmatched exact-answer text cut at the token cap remains unscored because the final
answer may be unfinished, including when reasoning has no tags. The exception is a
reply that [repeats text until the cap](#response-warnings) without giving the
expected answer: it counts as wrong, since a larger cap only extends the loop. A completed mismatch
still fails; a complete matching exact answer can still be scored at the cap.
Supported `test_options.<check>.max_output_tokens` values override that default;
`access` has no separate output setting and shares the initial request's resolved
serving/first-output allowance. Custom fixtures, request-pack cases, session turns
and load profiles keep their own explicit budgets; consistency retains its
documented default allowance. Only the intentional output-cap probe
(`limits.output_cap`) retains its small limit. The backend-cancellation probe and
its follow-up (`limits.backend_cancel`, `limits.backend_cancel.followup`, formerly
128 and 8 tokens) now use the resolved cancellation allowance, so a raised
`max_output_tokens` lets a reasoning model stream before the probe is cancelled. A larger allowance does not force a longer answer
and still needs room alongside the prompt in the model's context window.

### Server stop evidence

Selecting Cancellation always checks whether the server stopped the cancelled request.
A client disconnect alone cannot show that, so Giraffe reads the server's own record of
the request. It needs Giraffe on the server's machine (a `localhost` URL), a declared
engine (`metrics_profile` or deployment runtime) and that engine's evidence:

- **vLLM:** start vLLM with `--scheduler-cls giraffe.vllm_cancellation_hooks.CancellationScheduler`,
  Giraffe installed in the server's Python environment, `GIRAFFE_TRACE_FILE` (an existing
  file) and `GIRAFFE_TRACE_MODEL` (the served model name); set
  `test_options.cancellation.trace_file` to that file.
- **SGLang:** run `giraffe sglang-traces --output FILE` (the `sglang-tracing` extra) with
  SGLang exporting OTLP traces to `127.0.0.1:4318`; set `test_options.cancellation.trace_file`
  to `FILE`.
- **Ollama:** `test_options.cancellation.server_log` can show capacity release, which
  leaves server stop inconclusive. Evidence that the server continued to the full output
  budget can fail server stop. Giraffe needs the target to declare
  `deployment.serving` `parallelism: 1` and `exclusive: true`; without them no probe is sent.

Other engines report no per-request termination. When the settings do not qualify the
target for server-stop probes, Giraffe sends no extra server-stop requests and reports
why server stop is **inconclusive**. Cancellation is inconclusive unless another part
fails, such as a wrong streamed answer. Either verdict makes CI exit non-zero with the
default `--fail-on inconclusive`. A reply that finishes before the cancellation trigger
(`cancel_after_chunks`, default 5 generated chunks) leaves cancellation unverified: "Reply finished before cancellation could be exercised."
The request plan counts server-stop requests only for targets that meet these settings, and
that count is an upper bound: it drops to 0 when the trace file or Ollama log cannot be read
at run time, which the plan does not check because it is often previewed before the server
starts.

### Limit GPU memory before starting

To keep another workload or a previous run from changing your starting conditions,
set a maximum for the total memory already in use on **each** serving GPU.
Include any model you intentionally keep loaded. A reading equal to the limit
passes. Zero requires zero usage. Leave both settings unset to disable the check
(the default).

```sh
giraffe run --url http://serve:8000/v1 --model my-model \
  --metrics-url http://serve:9400/metrics \
  --max-starting-gpu-memory-mib 1024 --gpu-devices 0,1
```

In the local UI, expand **Starting GPU memory limit** under the connection settings
and enter the maximum in MiB and the serving GPUs. With this limit enabled,
**Connect** lists models without sending an inference request, even when you
enter a model name. If the list omits your model, enter its exact name and
continue to choose checks without using **Connect**. The UI fields and CLI flags
edit the first target. To protect multiple targets, configure each one in YAML
or JSON. Use quoted indices or exact `GPU-` UUIDs from the exporter, one selector
per device.

```yaml
config_version: 2
targets:
  - name: local
    url: http://serve:8000/v1
    model: my-model
    metrics_url: http://serve:9400/metrics
    starting_gpu_memory:
      max_mib: 1024
      devices: ["0", "1"]
```

Giraffe reads the target's `metrics_url` on the same hostname (another port is
fine), or `/metrics` on the target origin. Use an exporter that measures the
serving GPUs directly. The endpoint must publish device-wide
`DCGM_FI_DEV_FB_USED` (MiB) or `DCGM_FI_DEV_FB_USED_BYTES` (bytes) with the
original sample time in [Prometheus text format](https://prometheus.io/docs/instrumenting/exposition_formats/#text-format-details).
The final field below illustrates the Unix timestamp in milliseconds.

```text
DCGM_FI_DEV_FB_USED{gpu="0"} 512 1797120000000
DCGM_FI_DEV_FB_USED{gpu="1"} 1536 1797120000000
```

[DCGM can return cached values](https://docs.nvidia.com/datacenter/dcgm/latest/learn/getting-started-for-application-developers/index.html).
An exporter without sample timestamps cannot establish freshness. Keep the
original field timestamp when relaying readings. The maximum age is
`metrics_max_age_seconds` (default 60 seconds), including the GPU check's override
when selected. Clocks may differ by up to five seconds into the future.

Giraffe checks every configured limit before the connection probe, restart,
readiness or warm-up. The limit applies even with `--skip-preflight` and works
independently of the optional `gpu` check. One over-limit reading, missing or
stale sample, or ambiguous device blocks the whole run before any inference.
The saved report records each device's source, sample time, measured MiB,
limit and outcome under `observations.targets.<name>.starting_gpu_memory`.

### Check where the model was loaded

A server can keep answering after an update while running the model on CPU. Declare where
you expect the model, and the run fails if the server reports something else.

```sh
giraffe run --url http://localhost:11434/v1 --model llama3.2 \
  --runtime-discovery ollama --expected-placement gpu
```

`gpu` needs the entire model on GPU, `partial` needs any amount on GPU (full GPU also
passes) and `cpu` needs CPU only. Leave it unset to disable the check (the default).
Only Ollama (`ollama`) and llama.cpp's router started with `--models-memory-margin`
(`llamacpp`) report placement. llama.cpp normally keeps some weights in host memory, so use
`partial` there. With another server the result is inconclusive.

In the local UI, expand **Expected model placement** under the connection settings. The UI
fields and CLI flags edit the first target. Configure other targets in YAML or JSON.

```yaml
config_version: 2
targets:
  - name: local
    url: http://localhost:11434/v1
    model: llama3.2
    deployment:
      discovery: ollama
      expected_placement: gpu
```

A mismatch exits 1. A placement that cannot be verified is inconclusive and exits 2 with
the default `--fail-on`. A mismatch does not establish its cause. See
[expected placement](workloads.md#expected-placement) for the rules and limits.

### Reasoning models

YAML `request_options` are defaults for ordinary requests: a fixture or request-pack
case can override a matching key. Gateway access probes use their own options.
Use them for the reasoning settings your server documents, such as
`reasoning_effort` or `chat_template_kwargs`:

```yaml
max_output_tokens: 2048
request_options:
  reasoning_effort: low            # or, for templates such as Qwen3 on vLLM/SGLang:
  # chat_template_kwargs: {enable_thinking: false}
```

Models and servers differ: GPT-OSS takes `low`, `medium` or `high`; on Ollama,
`none` falls back to `low` and still reasons. For models with on/off thinking, such
as Qwen3, Ollama's `none` turns reasoning off. Ollama ignores `chat_template_kwargs`.
A server may ignore a field it does not support. When a request sends
`reasoning_effort: none` or `chat_template_kwargs: {enable_thinking: false}`, its
request evidence shows that setting beside what the reply contained. It flags a
mismatch if the reply still has reasoning, in a separate field or in inline reasoning
tags. This does not change the answer score. The result is **Unverified** for
`reasoning_effort: "off"`, `think: false`, `enable_thinking: false`,
`thinking: {type: disabled}`, `chat_template_kwargs` with `thinking: false` or
`reasoning_effort: none`, and `reasoning` with `effort: none`,
`reasoning_effort: none`, `enabled: false` or `enable: false`. It is also
**Unverified** when the request has any other reasoning or thinking setting, such as a
token budget, `include_reasoning` or an empty `reasoning: {}`, and for replies that did
not complete with an answer or only report reasoning tokens.
Requests without one of these settings show no result. `report.json` keeps it in
`requests[].reasoning_off` with every retention setting.

When a server rejects a field, the preflight warning can point to `request_options`
and the serving check reports the HTTP error. See
[`examples/reasoning.yaml`](https://github.com/0dust/giraffe/blob/main/examples/reasoning.yaml).

The optional context check verifies recall at 80% of the full declared window.
Its output allowance must leave at least that much input space; reserving more
than 20% of the window makes this coverage impossible. For example, a 2,048-token
output allowance in a 4,096-token window cannot establish near-limit recall.
Use a context-specific allowance that still lets the model finish its answer:

```yaml
max_output_tokens: 2048
test_options:
  context:
    max_output_tokens: 512
```

The optional prefix check also reserves the global output allowance. The default
`prefix.prefix_chars: 8192` does not fit a 4,096-token window with a 2,048-token
output allowance, so no prefix requests are sent. Reduce `prefix.prefix_chars`
or the global `max_output_tokens`, set a prefix-specific allowance with
`test_options.prefix.max_output_tokens`, or set `test_options.prefix.context_limit`
to a larger window only if the model supports it. Validate or preview the
configuration to see these warnings before sending traffic.

```yaml
max_output_tokens: 2048
test_options:
  prefix:
    max_output_tokens: 32
```

Generate a saved configuration, then review its endpoint, model and limits:

```sh
giraffe init --engine ollama --url http://127.0.0.1:11434/v1
giraffe validate --config giraffe.yaml
giraffe preview --config giraffe.yaml
giraffe run --config giraffe.yaml
```

With `--url`, `init` fills in the model when the server lists exactly one; when it
lists several, `init` prints their IDs. Pass `--model ID` to write a specific one.

Validate and preview send no test traffic. Preview shows effective settings,
request estimates and limit warnings.

Use `--simultaneous-limit` to set the suite's simultaneous-request ceiling and
`--default-concurrency` for default check parallelism. Check-specific settings
and Load test pattern levels can use fewer requests. See
[workload limits](workloads.md#configure-and-run).

`--json` is an alias of `--output-format json` for machine-readable CLI output.
`--checks json` selects the structured-JSON check. Normal text output
shows a final verdict, selected check results and one list of unselected checks.
Use `--verbose` to include diagnostic stages and RAM measurements; JSON reports
retain the measurements regardless of verbosity.

## Browser UI

```sh
giraffe ui
```

Open the token link printed by `giraffe ui`. Follow
**Connect → Checks → Launch**, review the plan, then choose **Launch**. The UI uses
the same runner and scoring as the CLI. It starts on loopback and does not begin
inference automatically. Keep the terminal open; **Ctrl+C** stops the UI server.

| Flag | Purpose |
| --- | --- |
| `--host HOST` | Bind address; default `127.0.0.1`. Non-loopback binding prints a warning. |
| `--no-browser` | Print the access link; no browser is opened automatically. |
| `--allow-restart-command` | Permit cold-start execution. Configurations may retain unused restart commands without it. |
| `--port PORT` | Choose a different port; default `8765`. |
| `--runs-dir PATH` | Report/history directory; default `runs` relative to the working directory. |
| `--config FILE` | Prefill from YAML/JSON, including the selected checks. |

For example:

```sh
giraffe ui --port 8768 --runs-dir runs/local --config examples/local.yaml
```

Paste the endpoint in **Connect** and choose **Connect** (**Reconnect** after a
successful test). If model listing returns one model, Giraffe selects it
automatically. Otherwise, choose or enter a model. With a starting GPU memory
limit, **Connect** lists models and defers inference until the run. Without a
limit, an explicitly entered model skips discovery. The connection test can
then send one short completion with a 32-token cap and a 15-second total timeout
to check for a usable response. A model that is still reasoning when it reaches
the cap counts as connected. **Connect** creates no run report. Editing the
endpoint, model or authentication clears the result. A manually specified model
can be used without a successful connection test.

**Checks** initially shows the full catalog. Without `--config`, `access`,
`serving`, `correctness` and `first_output` are selected. Use **Selected** to show only
selected checks or **All checks** to browse and search the catalog. Use the **i**
button for details and **Settings** for a check's controls.
The review shows planned requests, run limits and separate evaluator calls.
Plans update as settings change; **Launch** requires a current plan.

Expand **Edit advanced configuration, import or export** to open **Advanced
editor**, **Load saved setup**, **Save setup** or **Copy terminal command**.
Apply JSON changes before running, exporting or copying a command. Draft setups
may have blank models and no checks; running and copying a command require a
model for every target and at least one selected check.

All UI assets are bundled locally. One run is active at a time. Closing the
browser leaves the server and run active; use **Stop run** to stop work and retain
partial results.

## Credentials

For an authenticated endpoint, **API key** accepts a pasted key in a
masked field. The browser keeps it in this tab's memory and sends it to the local
runner for connection tests and runs. Reloading or changing the endpoint clears
it; **Clear key** removes it explicitly. A running test keeps its starting key.

Pasted keys are not written to saved configurations, reports, baselines or copied
commands. Saved setups refer to `GIRAFFE_API_KEY` or their existing `api_key_env`.
Paste the key again when reopening, or use **Use an environment variable instead**.
A copied CLI command requires that variable in its terminal environment.

The CLI accepts `--api-key-env VARIABLE_NAME`; configurations use
`targets[].api_key_env`. Set the named variable before running. Separate metrics
and evaluator endpoints use their own credentials. Open local endpoints need no key.

## Results and stopping

By default, `giraffe run` sends a bounded preflight completion request per target
before printing its request, simultaneous, duration, timeout and output settings.
`--skip-preflight` skips the connection check and context-window probe.
Those settings appear before suite traffic. **Ctrl+C** stops new requests and
saves partial results after the suite starts. A blocking preflight failure does
not produce a run report. Ordinary runs do not restart the service; cold-start
checks require the explicit cold-start command.

Ctrl+C during preflight stops before suite traffic. During report export, it lets
the report and terminal output finish before exiting 130; JSON output remains complete.
A second stop forces interruption and can leave final output incomplete; the evidence
journal remains available if report export did not finish.
Responses reporting a different model name produce a warning. Aliases can differ,
so this warning does not fail an otherwise successful run.

| Exit code | Meaning |
| --- | --- |
| `0` | Pass |
| `1` | Fail |
| `2` | Inconclusive |
| `3` | Blocked (including preflight failure) |
| `4` | Usage or configuration error |

A run blocked before it starts (preflight, the local tokenizer or the open-file limit) exits 3; its `--json`
object names the guard in `reasons[0].params.blocker`. See [run verdict and check status](states.md#run-verdict-and-check-status).

Existing CLI reports under the UI's runs directory appear in run history. A
completed run can still have failed acceptance checks. Inspect the per-check and
request evidence, print the saved text summary, or generate HTML without sending
traffic. `giraffe report RUN` prints the verdict headline, request counts, exemption
reasons and per-check results; no export flag is required. If the run was
interrupted, it recovers the evidence journal and prints the same summary with
counts marked as possibly incomplete:

```sh
giraffe report runs/before
giraffe report runs/before --html
giraffe inspect runs/before/report.json
```

### Include results from your own task verifier

If an agent wrote a patch, run your tests separately in an environment you
trust. Then add the outcome to the saved run's terminal summary. Use
`--summary-md` to keep a report with both endpoint checks and task results.

```sh
giraffe report runs/before \
  --task-result local 'tests/test_patch.py::test_patch[t0]' pass \
  --task-result local update-index timeout \
  --summary-md results/combined.md
```

Repeat `--task-result TARGET TASK_ID OUTCOME` once per task and target.
Use the exact target name from the run (`local` for `giraffe run --url`).
Use a public task ID of 1–256 printable characters without leading or
trailing spaces. Quote names that contain spaces or shell characters such
as brackets. Avoid option-like names such as `-prod` for targets and tasks.
Parameter values in pytest names can include private data. Use a short
public label instead if needed. Keep secrets and logs out of command arguments.
An error naming `--task-result #2` refers to the second occurrence of the flag.

| Outcome | Result shown |
| --- | --- |
| `pass` | Passed |
| `fail` | Failed |
| `error` | Inconclusive (verifier error) |
| `timeout` | Inconclusive (verifier timeout) |

Use `fail` only when the verifier established a task failure. For example,
if pytest collected no tests or its setup broke, use `error`. A nonzero
[pytest exit code](https://docs.pytest.org/en/stable/reference/exit-codes.html)
alone cannot establish that the patch failed.

Giraffe runs no verifier or agent code and reads no task files. It trusts
you to check the verifier and match its outcome to the right run, target
and task. The combined Markdown file keeps the results. Giraffe leaves
`report.json`, the endpoint verdict and the exit policy unchanged. HTML and
JUnit omit task results. Supply the outcomes again on later invocations,
including when replacing a combined Markdown file.

### Response warnings

If the run summary shows response warnings, select **Show flagged requests**
in the browser or HTML report to see the affected replies under **Individual
requests**. Each request counts once, even if both warnings apply. Giraffe
saves the `response_warnings` codes in `report.json` even with `--retention none`
and answer checking off.

- `repeated_tail` flags at least eight consecutive copies of the same text at
  the end of the answer or just before trailing whitespace. The pattern contains
  a letter or digit, spans at most 256 characters and repeats across at least
  64 characters.
- `excessive_whitespace` flags at least 16 trailing line breaks after an answer.
  CRLF counts as one break. Giraffe also counts standalone CR and LF, vertical
  tab, form feed, next line (NEL), line separator and paragraph separator.

These patterns can be intentional. The warnings leave request status and stop
reasons unchanged. `excessive_whitespace` never affects scores. `repeated_tail`
affects them only when the reply also reached the output cap (`finish_reason: length`):
an `exact` or `contains` answer then counts as wrong if it neither includes the
expected text nor is the start of it. Other scorers follow their usual rules.
For replies that repeat text until the cap, check the chat template, stop
sequences and sampling settings rather than raising the cap. Throughput still uses reported token counts,
including tokens spent on repeated text or blank lines.

## Run a saved run again

`giraffe run --from RUN_DIR` (or `--from REPORT.json`, a saved report file) reruns the
configuration a saved run recorded, the same
one the UI's **Run again** uses. The targets (endpoint, model and key) come from the saved
run, so `--url`, `--model` and `--api-key-env` are refused. These flags override the rest;
`--checks` replaces the checks:

`--simultaneous-limit`, `--default-concurrency`, `--no-simultaneous-limit`, `--max-requests`, `--no-max-requests`, `--no-max-duration`, `--max-memory`, `--max-duration`, `--request-timeout`, `--max-output-tokens`, `--context-limit`, `--samples`, `--sustained-seconds`, `--stop-after-errors`, `--unresponsive-after-failures`, `--unresponsive-for`, `--checks`, `--deployment-file`, `--metrics-url`, `--max-starting-gpu-memory-mib`, `--gpu-devices`, `--expected-placement`, `--runtime-discovery`, `--host-metrics-url`, `--metrics-api-key-env`, `--metrics-profile`, `--no-stream`, `--overlap-models`, `--fixtures`, `--request-pack`, `--retention`, `--ca-bundle`, `--proxy`, `--first-output-ms`, `--latency-ms`, `--stream-gap-ms`, `--min-output-tokens-per-second`, `--max-error-rate`, `--min-correctness`, `--regression-percent`, `--regression-rate-points`

```sh
giraffe run --from runs/before
giraffe run --from runs/before --checks access,serving,correctness,json
giraffe run --from backups/before.json
```

`--from` reads a run folder's `report.json` (or `.web.json` for a run that stopped before
its report was saved), or the report file it is given, and validates it like `--config`. It cannot be combined with `--config` or
`--manifest`.
Saved configurations keep API keys as environment-variable names, so define those
variables first. They do not keep [images](workloads.md#images-in-saved-questions), so a run
whose request pack includes images also needs `--request-pack FILE` with the original questions.
Custom fixtures are read again from their file. The new run always gets its own output directory. In `report.html`,
**Choose checks for next run** builds this command for the checks you pick, and offers
a portable command for people without the run folder.

## Compare with a baseline

For machine-readable comparison verdicts and reason codes, see [Baseline comparability](states.md#baseline-comparability).

In the UI, open a completed run. Fully passing runs offer **Save baseline**; other
completed runs offer **Save as reference baseline**. Give it a name and choose
**Save baseline**.

To compare a run that already finished, open that run and choose **Compare with
baseline**. Select the saved reference and choose **Compare saved results**.
Giraffe uses the recorded measurements without contacting the endpoint. The
comparison stays with the report after reload and appears in JSON/HTML exports.
Use **Change baseline** to compare the same measurements against another saved
reference. Saved baselines and request evidence remain unchanged; incompatible
workloads or insufficient evidence still produce inconclusive results.

Timing comparisons include both the median and p95 for full response time, first
useful output, and the longest pause per response. A qualified regression in
either can fail the baseline check. P95 needs at least 20 measured samples in
each run (or the configured minimum, if higher); small runs retain their median
comparisons. P95 uses the same workload, client-timing, and uncertainty checks,
and also checks for changes in the tails of observed input and output lengths.

When some valid completions across the two runs reused at least half of their prompt
tokens from cache and others did not, first useful output is also compared separately for **mostly cached
prompt** requests (at least half reused) and **mostly uncached prompt** requests
(less than half reused, including none), so fast cache hits cannot hide an
uncached slowdown. Chat templates and shared prefixes often reuse a few tokens,
so a small hit stays in the mostly uncached group. A row is inconclusive when the
prompt tokens left to process differ between runs by more than the regression
threshold (`regression_percent`). Each split row checks its own requests' workload, and a
regression in either can fail the baseline check. A slowdown that already fails the
combined first-output median counts as one regression. Split rows do not add
coverage or change the comparable and not-comparable metric counts. Responses
without usable cache evidence count as unknown and are left out of both rows.
Giraffe uses reported usage (`usage.prompt_tokens_details.cached_tokens`) or
qualified [llama.cpp per-request timings](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
when usage is incomplete. A valid `cache_n` and usage prompt total can establish
the split even when `prompt_n` is missing. Conflicting counts are unknown.
Each timing sample needs a unique request ID and a first output within the
recorded request duration. Scheduled timing also has to agree with recorded
dispatch and transport clocks. Split comparisons for standalone sessions match
saved request hashes within each group, including for fixed transcripts.
When more than 10% of a run's first-answer samples are unknown, the split rows
carry a warning and a pass becomes inconclusive. Giraffe checks the mostly
cached share among valid completions and separately among measured first answers,
using only requests with known cache evidence in each group. A change of more
than 10 percentage points in either share makes both rows inconclusive, since
missing timing samples can hide a change in the request mix. Comparisons where
no response, or every response, reused half of its prompt show no split rows. The full comparison shows both rows,
including an inconclusive result for a group with too few measured samples.
When a split row lacks enough comparable evidence, Giraffe retains each run's
median, sample count and evidence while withholding the change and its interval.
The terminal summary highlights up to three comparisons and prints sample
counts and unknown cache counts for any split rows among those highlights.

The local API provides the same operation: `POST /api/runs/{run_id}/compare`
with `{"baseline_id": "<saved-baseline-id>"}`. List references with
`GET /api/baselines`. Only completed reports can be compared.

You can also choose **Compare a new run with this baseline** to open a new run
using that reference and the saved setup. Review settings before **Launch**.

The CLI and UI share named baselines in the same Runs directory. The default
directory is `runs` in the current working directory. Pass `--runs-dir PATH` to
each command when the UI uses another directory.

```sh
giraffe baseline save runs/before --name "Before upgrade"
giraffe compare runs/after --baseline "Before upgrade"
giraffe run --config examples/local.yaml --baseline "Before upgrade"
```

`compare` reads the two saved reports and prints each run's acceptance verdict,
the comparison verdict, its reason, and an [established improvement](#established-improvements)
if there is one. It sends no model requests and leaves
both reports untouched. Use `--output-format json` for the evidence summary.
Its exit code is 0 for a passing comparison, 1 for a regression, 2 for an
inconclusive comparison and 4 for invalid input.

Both `run` and `compare` accept a run folder or standalone JSON file in
`--baseline`. An existing path takes precedence over a name. Use
`--baseline-name NAME` to choose a saved name explicitly, including a name
that looks like a path. To export a portable reference for another machine,
use `giraffe baseline save runs/before baselines/local.json`.

Saving is explicit. Later runs do not replace the baseline; replacement requires
`baseline save ... --replace`. A baseline may contain failures. Absolute checks
evaluate the current run while comparison reports changes against the reference.
If an older Giraffe version left [repeated-text replies](#response-warnings)
unscored that the current version counts as wrong, the affected correctness
comparison is inconclusive and names the run to rerun. Timing still compares, except
for multi-user tests. Incompatible workloads leave metric comparison inconclusive. See
[deployment and comparison evidence](workloads.md#deployment-metadata).

For runs containing only access, serving, correctness, JSON, first-output and
generation checks, changing grading limits does not invalidate measured baseline
comparisons. Sampling requirements must still match. Other workloads retain their
limit identity checks because limits can change executed traffic or capacity acceptance.

### Run saved checks when the served model changes

Run Giraffe as the last step of your local model switch. This works even when
the API name stays the same. A timed `cron` or `launchd` job would send requests
on unchanged deployments and could miss a revision between runs.

Polling [`/v1/models`](https://developers.openai.com/api/reference/resources/models)
can't reliably detect a swap. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
can keep the same API name across revisions with `--alias`.
[vLLM](https://docs.vllm.ai/en/stable/configuration/engine_args/) and
[SGLang](https://docs.sglang.io/docs/advanced_features/server_arguments)
can do the same with `--served-model-name`. Ollama exposes digests for
[installed models](https://docs.ollama.com/api/tags) and
[loaded models](https://docs.ollama.com/api/ps), but installing a model doesn't
tell you when your endpoint starts serving it.

In a private working directory, save your checks as `checks.yaml` (start from
[an example](../examples/local.yaml)). Use a stable endpoint and model ID and
omit deployment metadata specific to the old revision. Run once on the known
good model and confirm it passes before using the result as your reference.

```sh
giraffe run --config checks.yaml --output ./reference
```

Save this script as `switch-checked.sh` in the same directory.

```sh
#!/bin/sh
if [ -z "${1:-}" ] || ! "$@"; then
  echo 'Missing or failed model switch. Giraffe did not run.' >&2
  exit 5
fi
giraffe run --from ./reference --baseline ./reference
```

From that directory, wrap your usual switch command and its arguments. Replace
`./switch-and-wait v2` with your own command that exits successfully only when
the intended revision is serving. Keep credentials in the environment.

```sh
sh switch-checked.sh ./switch-and-wait v2
```

The script reserves exit code `5` for a missing or failed switch command.
In that case Giraffe never runs. After a successful switch, the script runs
the checks and returns [Giraffe's exit code](#results-and-stopping), even if
nothing changed. The script misses changes made elsewhere. Wait for the checks
to finish before switching again.

`--from` reuses the saved configuration and `--baseline` compares against the
original measurements. Each completed run writes a new report under `runs/`.
A failure can come from an absolute limit or a regression. Check **Baseline
comparison** in the report for the verdict and any reasons a comparison was
inconclusive.

If the API model ID changes, update `checks.yaml` and repeat the setup in a
fresh directory. The saved configuration still requests the old ID, and
Giraffe treats different model IDs as incompatible for comparison.

### Read a before/after comparison

The **Baseline comparison** panel shows all measurements by default: baseline,
current, and change. Changes are signed as
current minus baseline; correctness and other rates use percentage points.
Timing and output-rate regressions use `limits.regression_percent`; error,
correctness, and other percentage rates use `limits.regression_rate_points`
(5 percentage points by default).
Answer lengths are observations, not better/worse judgments.

**Answer changes** show which questions changed grade. Two runs can both get
five of six questions right and miss different ones. The rates match, and the
comparison still shows one question lost and one gained. Answer changes never
affect verdicts or exit codes. See [issue #293](https://github.com/0dust/giraffe/issues/293).

Giraffe pairs attempts that asked the same question in the same role at the
same planned position, with the same task constraints and grading rules.
Token limits, concurrency and arrival rate can differ. A question counts once,
however many times it was asked, and its row shows how many of the paired
attempts were correct in each run, such as `2/2 → 0/2`. A question that both
lost and gained attempts is **mixed**. Attempts that cannot be paired are
counted with the reason. A question is **not fully compared** when its compared
attempts show no change but both runs hold others that could not be paired.
Repeats sent in different numbers pair only when each run graded them all alike.

Models can answer the same question differently from run to run. Giraffe runs
an exact sign test on the questions lost and gained, and says when random
variation could explain the split. It omits this note when interchangeable
(concurrent) repeats were left out. Extra scheduled repeats that only one run
made do not affect it. To separate a real change from chance, ask each question
several times or set temperature to 0.

Reports from older versions lack the identity needed for pairing. Giraffe
names the run to repeat. Baseline evidence opens from the named snapshot, or
from the matching run in History if the snapshot was deleted or replaced.
`giraffe compare` lists up to 10 questions per target and direction. Use
`--output-format json` for all of them under `answer_changes`.

#### Established improvements

A measurement is marked **Improvement detected** when its whole 95% interval is better
than the baseline by at least the regression threshold. This is the regression rule in
the other direction, so fewer than `limits.min_samples` responses, noisy results and
measurements with warnings never qualify.

These measurements can qualify: correct answers, valid responses, request errors,
response time, first output, longest pause, output rate and generation pace. Three
results never do:

- **Cached and uncached groups.** Each run chooses its own cached prompts, so a faster
  group may only hold different requests.
- **Newly accepted load levels.** A level can pass because fewer answers were scored or
  more requests were sent. It keeps its **Newly accepted** label.
- **Load sent on a schedule** (constant, Poisson or burst arrivals). Giraffe compares
  only whether each level is accepted, not its response times or correct answers. At a
  maintained concurrency, those measurements are compared and can qualify.

A gain must also not depend on which requests were measured, because two runs may
measure different ones. Giraffe repeats the comparison on the work both runs set out to
do. Each run needs at least `limits.min_samples` measured requests there, and the gain
must still qualify when every request that timed out, went unscored or was never sent
counts against it: as the best result in the baseline and the worst in the current run.
A threshold of zero still needs a gain.

Work that both runs set out to do includes every request scheduled for a user in the
multi-user check, and every turn of a conversation that both runs started, whatever
stopped them. Traffic that repeats until its time is up, such as maintained concurrency,
has no planned number, and a slower server reaches less of it. There Giraffe compares
only as many requests, in sending order, as both runs sent. Work that neither run
reached and questions that neither run measured are left out, except scheduled requests,
which always count.

A few lost requests rarely hide a real gain in a median, but can hide one in a p95. The
result is saved with the comparison, so comparisons saved by earlier versions show no
improvement. Compare the runs again to check them.

The summary names one improvement, choosing correct answers first, then response
time, then first output, and says whether other measurements also improved. If
correct answers, valid responses or request errors got worse in the same traffic,
and that change is a regression or inconclusive, the summary names it next to the improvement.

An improvement never changes the comparison verdict or exit code. It compares the
responses in these two runs, does not show that the gain will repeat, and does not
pick a better configuration. Request throughput is not compared because it has no
per-response samples to estimate variation from.

**Pass / fail** reports acceptance separately. A failed
baseline can still provide measured differences. Whether a previously passing
load level was lost remains a separate assessment in the comparison data.

**Load levels** next to the verdict lists which levels were compared, which were
not, and why. A level is not compared when the two runs sent different prompts,
output caps, inputs or stream options, when its request records are incomplete,
or when only one run sent requests at it. A request mix that shifted by more than
10 percentage points also prevents comparison, unless both runs accepted the level.
This applies to built-in mixed traffic too, where a few requests per level can
shift the mix.

A level that failed input calibration sends no requests but is still judged not
accepted. If the other run accepted it, the level is listed as compared on
acceptance only: losing it fails the comparison, and gaining it can pass.

If the baseline sent requests at any other level that cannot be matched, the
comparison is inconclusive (exit code 2), even when the remaining levels show no
regression. A regression at any of those still fails. A level that only the current run
measured is listed and does not change the verdict.

A slower server sends fewer saved prompts in a timed window, so a slowdown can
itself leave a level unmatched. Use longer load windows or fewer saved prompts so
that every level sends all of them in similar shares. Short-answer comparison
(interference) levels are named in the comparison's reasons instead. Changing the
load settings between the runs blocks the whole comparison.

Each target's **Deployment** section in the Runs UI and `giraffe run --baseline`
shows host-wide RAM and swap used for the baseline and current runs. The
comparison shows the start and peak usage, the capacity at the peak, and how
many readings covered each metric on each side. `giraffe compare` includes the
same evidence in text and JSON. If
`targets[].host_metrics_url` is set, Giraffe uses the node_exporter scrapes taken
while that target's requests ran, also for an SSH-forwarded or other local port.
Otherwise Giraffe samples a local target on macOS or Linux when a request
window opens and roughly once per second while requests are in flight. A local
target uses `localhost` or a loopback address. A remote target without an
exporter has no host measurements.

A reading is due if it starts while the target has requests in flight. A local
read must also finish in that same window. Restarts, preparation, idle time and
scoring are outside the window. Local sampling includes deferred gateway probes.
If requests run after exporter sampling stops, Giraffe shows the available
measurements and withholds the peak difference. If the exporter hit its sample
limit, raise `metrics_max_samples` or `metrics_interval_seconds`.

Giraffe compares RAM and swap independently. A peak difference requires matching
sources, definitions, units, windows and intervals. Both runs must cover the
same portion of the workload without an interrupted request. Timed windows must
have the same configured length, even when throughput differs. Every reading due
must succeed, with one fresh series per gauge from a single host for exporters.
Other targets on the same host must overlap in both runs or neither. Host
memory includes all processes on that host. It is separate from Giraffe's own
memory and never changes the comparison outcome.

**Show** filters measurements by **All measurements**, **With warnings**, or
**Without warnings**. A result without warnings can still be a regression.
**How comparison is done**, beside the filter, expands the calculation method.
The sidebar nests answers, response timing, and request completion under the
comparison; narrow screens use **Jump to section**.

Warnings appear next to affected values. Different output lengths qualify speed
interpretation; client scheduling delays can prevent attributing timing to the
endpoint. Multiple warnings remain visible together. Small samples still show
observed values but cannot establish a confident regression verdict. Missing or
incompatible evidence remains unknown. The standalone HTML export follows the
same separation. Historical reports show the evidence they recorded; newly
computed comparisons include separate acceptance and structured warning fields.

### Compare exact tokens

At temperature 0, a run and its baseline show whether each prompt produced the
same tokens and, if not, the first token that differs. Use it to check whether a
new engine build, quantization or setting changed what the model generates.

```sh
giraffe run --config examples/local.yaml --request-pack prompts.json --checks correctness --retention all --output runs/before
giraffe run --config examples/local.yaml --request-pack prompts.json --checks correctness --retention all --output runs/after
giraffe compare runs/after --baseline runs/before
```

Set `temperature: 0` in `request_options` or in each question's `options`. Keep
`--retention all` for both runs: with other settings, Giraffe can still tell
whether successful replies match, but not where they first differ.

The comparison covers the correctness, JSON and context checks. It uses the token
data returned with the replies those checks already request, so it sends nothing
extra. A prompt is compared only when its messages, request options and
concurrency are the same in both runs. The rest are counted as not compared. The
model name and the options that only ask for token data may differ.

Data inside an option, such as `chat_template_kwargs` or a JSON schema, has to be
written the same way in both runs. Another key order, or `1.0` instead of `1`, can
change the prompt or the reply, so it counts as a different request.

| Result | Meaning |
|---|---|
| Identical | Every reply in both runs has the same token IDs. |
| Same token bytes | The tokens spell the same bytes one by one, but Giraffe found no IDs to prove that they are the same tokens. |
| First difference at token N | The first N − 1 tokens match. N counts from 1. When one reply is the start of the other, N is the first extra token. Without IDs it reads "First different bytes at token N". |
| Different · position not saved | The tokens differ, but a run did not keep them. Giraffe never keeps the tokens of a reply that repeats [image data](workloads.md#images-in-saved-questions). |
| Same tokens, different ending | The tokens match, but the finish reasons do not. |
| Unknown | The evidence cannot settle it. The reason follows, and names the run it applies to. |

A run that uses `--baseline` compares the tokens before it applies `--retention`. It
can therefore show the position even when it does not save its own list, as long as
the baseline kept its list. Comparing the same two runs again later gives the same
result, but as "position not saved".

Matching text is not proof of matching tokens, because different tokens can spell
the same text. Without token IDs or exact token bytes covering the whole reply,
the result is unknown. When a server returns only token bytes, Giraffe compares
those. Different tokens can have the same bytes, so the result then says that it
rests on bytes and never says "Identical". Ask for token IDs where the server offers
them. Every list of IDs in a reply has to fit the rest of the token data, or the
result is unknown.

When both runs have IDs, only the IDs decide, so two engines can be compared. Servers
can show a token's text with a later token, as llama.cpp does while the text may begin
a `stop` string. For the same reason, IDs from only one run are never compared with
bytes from the other, and the result is unknown. When the IDs match but the replies
differ, the result is also unknown, because the servers may number tokens differently.

The number of tokens listed has to equal the server's own token count, because one
missing token makes every later position wrong. The one exception is the final stop
token, which some servers count but do not list. Giraffe accepts one missing token
when the reply ends normally and the request sets no stop option such as `stop`.
The result is therefore unknown on Ollama when a request sets `stop`. It is also
unknown when a server lists a character made of several tokens, such as some emoji,
as one entry. Ollama does this too.

The listed text also has to equal the answer. Only spaces around it and a final
stop token can be extra. When a server sends token IDs without text, as mlx-lm does,
only the token count is checked.

Giraffe trusts the server's count. It cannot notice a token that the server neither
shows, counts nor lists. A server that counts too few tokens and also leaves as many
out of its list, or merges them, could still give a wrong position. No server is
known to do that.

Only plain answers are compared. A reply with a tool call, or with reasoning that the
server returns or counts separately, is unknown, because servers do not show which
tokens they leave out around those. To compare reasoning, have the server return it
inside the answer: start llama.cpp with `--reasoning-format none`, or vLLM without
`--reasoning-parser`. This does not work for mlx-lm, or when the server also reports a
number of reasoning tokens, as SGLang does with a reasoning parser.

Servers also report the stop token in different ways, so it never decides the
result on its own. When two replies differ only in a last token that may be the
stop token, the result is unknown. With a `stop` option, that can be any last token.
This mostly happens when the runs use different servers.

The result is information only. It never changes a check, the baseline verdict or
the exit code, because a new quantization or build can change tokens on purpose.
Servers can also vary at temperature 0 when requests run together, so compare two
runs of the same build first to see how much the results vary on their own. When
replies to one prompt differ within a run, that prompt is unknown.

Servers that stream token data (`logprobs`), such as vLLM, SGLang and Ollama, need
no extra options for plain-text requests. Set these `request_options` in other
cases:

| Server or request | Options |
|---|---|
| llama.cpp | `logprobs: true`, `top_logprobs: 1` |
| mlx-lm | `logprobs: true`, with `stream: false` in the run configuration |
| Structured output, or `stream: false` | `logprobs: true` |
| Token IDs from vLLM | `return_token_ids: true` |
| Token IDs from SGLang | `return_output_ids_in_sglext: true` |

## Previous wrong answers

Planning warns about recent failed scores for matching built-in correctness fixtures
or saved questions. The UI links up to three failed answers per question and offers
**Try one**, preselecting the target that failed. Existing retention rules still apply;
a link may show scoring evidence without a retained answer body. No request is sent
until you submit the trial, and pass criteria never change automatically.

The last 30 days of compact history are matched by question, expected answer,
scorer/evaluator, request and load settings, endpoint/model and nonempty configured
deployment metadata. A newer matching run without failed scores clears an older
warning. Unknown deployment metadata, custom fixture files, missing/stale history
and old reports without summaries stay unknown. Runtime continuity is unverified,
and a prior wrong answer does not establish that the next attempt will fail.

## Previous arrival delivery

Load planning uses compact summaries from the last 30 days. For each constant or
Poisson rate, it can show a matching run’s date, sent/scheduled counts, local drops,
lateness, completion p95 by request shape and scored correctness. Incomplete delivery
suggests halving that rate for a trial; it never edits your settings or estimates
maximum capacity. CLI previews expose `arrival_history`; the UI links the source run.

Matching requires the same endpoint/model, nonempty configured deployment metadata,
request settings, workload, duration, client limits and arrival pattern/rate. Runtime
continuity remains unverified. Different rates, custom fixture files, old reports
without these summaries, absent metadata and stale history remain unknown. Summaries
contain counts and workload hashes, not prompts or answers.

### Which requests count

`max_requests` limits inference requests charged across all targets. Reports expose
`observations.request_counts` with totals and the same counts under `targets`:

- `sent`: inference requests sent to the endpoint (including attempts that failed
  to connect), after local preparation succeeds; includes charged and exempt traffic.
- `budget_counted`: requests charged toward the limit, net of refunds; scheduled
  offers can use budget without being sent to the endpoint.
- `budget_counted_unsent`: charged offers not sent to the endpoint, including
  pending reservations and dropped offers without a refund; the report adds
  “counted but not sent” when this count is nonzero.
- `budget_exempt`: sent inference requests outside the limit, grouped in
  `budget_exempt_by_reason` as `preflight` (the connection preflight) or
  `restart_readiness` (the readiness probe after a cold-start restart).
- `saved_observations`: measurement records present in the written report.json
  `requests` list, excluding the `readiness` and `performance_evidence_probe` setup
  probes. `evidence_dropped_count` covers journal drops; a record dropped from
  evidence.jsonl still counts here if retained in report.json.
- `complete`: true for a normally finalized run; false for a recovered run whose
  counts may be incomplete.
- `available`: true when request counters are available; false for a recovered
  journal without a request-count snapshot.

GET-only model discovery and health polls are not inference requests. Judge
(AI evaluation) traffic and the web UI’s separate **Test connection** action are
not part of a run’s counts, even when they use the same endpoint. The optional
performance-evidence probe is charged, but is not a saved observation.

Available counts reconcile as `sent = budget_counted - budget_counted_unsent +
budget_exempt`. Recovery uses one consistent snapshot, including in-flight requests,
and labels the counts “recovered; may be incomplete”. If no snapshot was journaled,
the report says “counts unavailable for this recovered run” and shows only the saved
observation count.

The planner's `known_total` is the number of known planned requests: charged
requests it can count in advance across all targets. It excludes exempt probes,
the optional performance-evidence reserve and adaptive traffic.

## Run provenance

Reports and `giraffe export` preserve the launch source alongside the effective
configuration. CLI runs include the original argument list (after shell expansion,
excluding the executable); argument order and overrides are preserved. Credentials,
unknown option values and unrecognized positional content are redacted. Environment
variable names may be recorded, but Giraffe never expands them into this list or
copies stdin/configuration-file contents into it. Treat redacted arguments as
provenance, not a ready-to-execute shell command.

Runs from the local browser UI or HTTP API are identified as `web_api`, and direct
Python calls as `python_api`, with no invented command. Older reports have unknown
launch provenance. Replaying a report records the new invocation; it does not claim
to have used the original command. Server launch metadata remains separate.

## CI output and exit policy

```sh
giraffe run --config giraffe.yaml --quiet --fail-on inconclusive \
  --junit results/junit.xml --summary-md results/summary.md --output runs/ci
giraffe report runs/ci --junit results/junit.xml --summary-md results/summary.md
```

JUnit has one testcase per selected check and target, with failed assertions,
errors for blocked checks and skipped reasons for unfinished evidence. Each
target's suite properties contain its model, credential-redacted endpoint and
run ID; testcase output contains the display title. Markdown includes the
verdict, check table, baseline delta and report path. Blocked/preflight exits also
write the requested CI files, including the blocking reason. HTML export remains
optional.

The default `--fail-on inconclusive` preserves exit codes 0/1/2 for
pass/fail/inconclusive. `--fail-on fail` accepts an inconclusive **run verdict**
with exit 0. `--fail-on never` accepts both failed and inconclusive run verdicts,
including baseline regressions, with exit 0. Each accepted verdict prints a
stderr note. Model selection errors remain 2; blocked/preflight failures remain
3; usage, configuration, export and Giraffe errors remain errors. Cancellation retains exit 130. The verdict saved in
reports and CI exports is unchanged by the exit policy.

`--quiet` prints only the final verdict block (or final JSON object) on stdout.
It suppresses progress on stderr; warnings and deprecation notices remain.

## Common and advanced CLI options

`giraffe run --help` shows common options. `giraffe run --help-all` also shows the
advanced group. Every existing flag remains accepted; no setting moved to
config-only. These options moved from ordinary help into the advanced group:

- `--manifest`, `--no-simultaneous-limit`, `--no-max-requests`, `--no-max-duration`,
  `--max-memory`, `--context-limit`, `--samples`, `--sustained-seconds`,
  `--stop-after-errors`, `--unresponsive-after-failures`, `--unresponsive-for`.
- `--deployment-file`, `--metrics-url`, `--host-metrics-url`,
  `--metrics-api-key-env`, `--metrics-profile`, `--overlap-models`, `--fixtures`,
  `--request-pack`, `--retention`, `--ca-bundle`, `--proxy`.
- `--first-output-ms`, `--latency-ms`, `--stream-gap-ms`,
  `--min-output-tokens-per-second`, `--max-error-rate`, `--min-correctness`,
  `--regression-percent`, `--regression-rate-points`, `--save-config`.
- `--max-total-storage`, `--min-free-disk`, `--max-run-storage`,
  `--auto-cleanup-keep-latest`, `--auto-cleanup-older-than`,
  `--auto-cleanup-max-total`, `--runs-dir`.

`--max-concurrency` and `--simultaneous-limit` are aliases for the suite request
ceiling. `--default-concurrency` sets per-check parallelism. Use
`--checks json,tools,gpu` to select the JSON, tool and GPU checks.
`--json` remains an alias for `--output-format json`.

Manage reports with `giraffe runs list`, `giraffe runs cleanup` and
`giraffe runs keep RUN_DIR`. Cleanup is still a preview
until `--yes` is supplied.

## Local UI access and containers

Each UI launch generates a new access token. Opening `/?token=...` exchanges it
for an HttpOnly, SameSite=Strict cookie named `giraffe_token_<port>` and redirects
to `/`. Distinct names let two UI instances on different ports stay signed in.
All `/api/` routes,
including bootstrap, event polling and downloads, require that cookie or an
`X-Giraffe-Token` header. A plain report download link works after opening the
access link. For curl, send `-H 'X-Giraffe-Token: YOUR_TOKEN'`. Static assets are
public; opening `/` without authentication shows instructions to open the access
link. Keep that link private. Cold-start execution and requests setting a restart
target require `giraffe ui --allow-restart-command`. Unused restart commands may
remain in configurations for ordinary runs, editing, preview and copied CLI
commands. Ordinary CLI runs retain their existing explicit cold-start flow.

Cookies are scoped to the host, not the port: other local HTTP servers on the
same host receive these cookies when you visit them. Port-specific names prevent
overwriting another UI instance's cookie; they do not isolate local servers from
each other. On a shared machine, avoid visiting untrusted servers on the same
host while signed in, or use a separate browser session or header-only API
access. See [cookie origin rules](https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Same-origin_policy).

The UI sends a Content-Security-Policy restricting scripts and connections to its
own origin. Web configurations retain environment-variable credential references;
there is no environment-variable name allowlist.

The container runs as a non-root user. Build and expose the UI with:

```sh
docker build -t giraffe .
docker run --rm -p 127.0.0.1:8765:8765 giraffe ui --host 0.0.0.0
```

Wildcard binds (`0.0.0.0` or `::`) print a token link using `localhost`. The Docker
example publishes the port only on the host's loopback interface. To expose it
beyond localhost, deliberately change the published address and open the token
link using your host's address; use a trusted network. Non-loopback binding
prints a warning. Anonymous visits to `/` show access instructions; API requests
and report data still require authentication. Mount a writable directory at
`/work` to persist runs across containers.

## Optional Hugging Face tokenizer

The core install uses built-in tiktoken sizing when automatic model-tokenizer
resolution is unavailable. Its encoding data is bundled, so built-in sizing needs
no internet or writable cache. It includes FastAPI and Uvicorn for the UI, without
transformers or torch. Install `giraffe-llm[hf-tokenizer]` to use a model's own
tokenizer. Explicitly configuring an HF tokenizer without the extra fails with
an install hint; automatic resolution silently falls back to built-in sizing.
The UI verifies a typed **Token ID / tokenizer** before continuing. **Automatic**
and **builtin** need no setup check; Automatic resolves when the run starts.

## Verify idle unloading

Use `giraffe idle-unload` when your model controller can publish its own residency
and request activity to a local file. Giraffe reads only that file. It skips
preflight, discovery and inference, so even a gateway that counts status checks
as traffic sees no requests from the check.

Stop other clients and probes, start the publisher below, then load the model
with one request. Wait for a fresh snapshot showing the request finished.
Start the command while the model is still loaded and **before** the idle timeout.

```sh
giraffe idle-unload --state-file ./chat.json --model chat \
  --idle-timeout 60 --observe-for 75 --json
```

Both times are whole seconds **since the last completion**, including time before
Giraffe started. Here the expected unload window is 60 through 75 seconds,
inclusive. Allow time for the controller's timer and teardown. Choose
`1 <= idle-timeout < observe-for <= 86400`. Giraffe waits for the first sample
covering the end, allowing up to two extra seconds for delivery. Use
`--json` or `--output-format json` for the outcome, exit code and a
`result` with the timing, source, stable `reason_code` and readable reason.
See [command outcomes](states.md#idle-unload-command-outcomes).

### Publish model state

**Publish every half second**, including after unload. Samples more than
two seconds old, gaps over two seconds and future timestamps invalidate the
check. Use a private local directory, one writer and the same clock as Giraffe.

Adapt this POSIX example to your controller's in-memory state. Take one coherent
reading under the same lock that protects admission, completion and lifecycle
events. On Windows, use `giraffe.run_files.replace_run_file(pending, path)`
in place of `pending.replace(path)` to handle concurrent readers.

```python
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

def publish(state, path=Path("chat.json")):
    with state.lock:
        snapshot = {
            "model": state.model,
            "load_id": state.load_id,
            "observed_at_ms": time.time_ns() // 1_000_000,
            "idle_since_ms": state.last_completion_ms,
            "idle_activity_count": state.idle_activity_count,
            "activity_count": state.activity_count,
            "in_flight": state.in_flight,
            "resident": state.resident,
            "unloaded_at_ms": state.unloaded_at_ms,
        }
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "snapshot"
        pending.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
        pending.replace(path)
```

Publish one regular file of at most 16 KiB with exactly these fields and, if
needed, the pair below. Each timestamp is an integer Unix time in milliseconds.

- `model` is the exact model name. Give each load a unique string `load_id`
  that survives unload and changes on reload or controller restart. Clear
  the previous idle timestamp and counter snapshot on each new load. Wait
  for a request to finish on that load before establishing a new idle start.
- Increment `activity_count` on **every** admission or timer reset, including
  gateway probes between samples. Track active requests in `in_flight`.
- When a request finishes and `in_flight` reaches zero, record `idle_since_ms`
  and copy `activity_count` into `idle_activity_count` under the same lock.
  Keep this copy fixed until the next such completion. Both counters must be
  positive integers and equal from the first sample through the last. This
  catches even a timer reset between completion and Giraffe's first read.
- `resident` is a boolean from the runtime. Keep `unloaded_at_ms` null while
  loaded, then record the actual unload completion time. A live process can
  outlast its model. If you lack these events or complete traffic coverage,
  this source is unsuitable. Never refresh timestamps on cached telemetry.

To verify GPU memory release as well, add `--min-release-bytes 1073741824`
for a 1 GiB minimum drop from the initial to the closing sample. Include a
stable string `process_id` identifying the dedicated serving process incarnation
(e.g. PID plus start time) and its nonnegative integer `process_gpu_bytes` in
every sample. Whole-device totals cannot establish this drop. GPU memory
can keep changing until the closing sample, including during the two-second
delivery allowance. Only the unload event has to fall inside the configured
window. Without this option the result covers residency alone. Neither
observation proves why the model unloaded.

## Scale-down continuity

Use `examples/scale-down.yaml` for an existing endpoint with at least two replica
incarnations. Set its model, inference URL and read-only `collector_url`, and
choose traffic and grace settings appropriate to that deployment. The
[workload guide](workloads.md#scale-down-continuity) specifies the evidence schema
and fixture requirements.

```sh
giraffe validate --config examples/scale-down.yaml
giraffe preview --config examples/scale-down.yaml
giraffe run --config examples/scale-down.yaml
```

Preview reports the scenario's worst-case request/time allowance and any tighter
global limits. During the run, wait for **armed**: baseline answers succeeded and
real long-answer text has arrived. Keep those answers active through the removal.
The operator performs one removal externally and marks it in the active run;
Giraffe never chooses, provisions or deletes a replica. The marker is intent, not
proof that draining or process termination occurred.

For a standalone CLI run, use its live run directory:

```sh
giraffe mark-scale-down RUN_DIR --event-id removal-1 --replica-id REPLICA_INCARNATION --source operator --wait-seconds 5
```

The command reads the live nonce and target, submits a bounded atomic marker, and
waits for the worker acknowledgment. **Accepted**, **rejected** and
**submitted without acknowledgment** are different outcomes. Repeating an
accepted event returns its original acknowledgment; a conflicting event cannot
replace it. An early rejection can be retried with the same event ID after the
scenario arms, and the retry waits for its own worker acknowledgment. An unarmed,
finished, wrong-target or old-nonce submission is rejected. One marker is accepted
per scenario.

In the UI, configure the scale-down check, wait for its armed state and use
**Mark removal**. The API equivalent is
`POST /api/runs/{identifier}/scale-down/event`; use the current `nonce` and `target`
from live run status, with this JSON body:

```json
{"event_id":"removal-1","nonce":"CURRENT_RUN_NONCE","target":"service","replica_id":"REPLICA_INCARNATION","source":"operator"}
```

`replica_id` is optional when unknown; complete backend evidence must still
identify one removed incarnation. Optional `operator_at` records operator time;
the CLI equivalent is `--operator-at 2026-11-05T12:34:56+00:00`. It defaults to
null; use the same timestamp when retrying an accepted event. Worker receipt and
acceptance times remain separate. Existing API authentication
and origin restrictions apply.

Inspect all three result rows and their request/event evidence in the live view
and saved report. A failed original response remains a failure even if subsequent
traffic succeeds. A client budget cancellation is labeled separately. Historical
reproduction preserves the prior evidence but starts with a fresh nonce and
requires a new external event. Automatic baseline comparison between different
external removals is unsupported.
