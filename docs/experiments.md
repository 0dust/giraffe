# Compare repeated measurements and recheck saved results

[Back to the documentation](README.md)

## Compare speculative decoding off and on

Measure whether enabling speculation changes endpoint performance on a scored
workload while preserving correctness and reliability. Start with A/A runs to
see how much the same setting varies. Then run both arm orders to check whether
the observed direction depends on which setting went first. For the workflow
requirements, see [issue #90](https://github.com/0dust/giraffe/issues/90).

### Set up the workload and deployment

From the repository root, use the [off config](../examples/experiments-speculation-off.yaml),
the [on config](../examples/experiments-speculation-on.yaml), and the
[scored support pack](experiments/support-pack.json). The three
fixtures check exact answers or a JSON object. Giraffe scores the answers at
the selected load. This small pack exercises the workflow and measures only
these repeated requests. Use representative questions and response lengths to
answer a question about your own traffic.

Use a vLLM server you manage with streaming usage enabled for benchmark
responses. The example uses `Qwen/Qwen2.5-1.5B-Instruct` on port 8000. Edit
both configs together for your endpoint and served model. Pin the same
model and tokenizer revisions, quantization, vLLM version, hardware, parallelism,
batching, scheduler, generation defaults, and cache policy in both arms. Record
their effective values as deployment evidence when available. Keep the workload,
request options, deadlines, client and network path fixed.

The two launch commands below show the argument difference. Apply each setting
yourself through your normal deployment process. The example YAML's
`deployment.launch_command` records the launch you used. Keep it in sync
with the actual launch, including other options. In both arms the
`intended_change` selector names only
`serving.launch_arguments.--speculative-config`. See
[vLLM's speculative-decoding settings](https://docs.vllm.ai/en/stable/features/speculative_decoding/)
and the [supported launch selectors](workloads.md#deployment-metadata).

**A with speculation off**

```sh
vllm serve Qwen/Qwen2.5-1.5B-Instruct --max-model-len 4096 --max-num-seqs 8
```

**B with n-gram speculation on**

```sh
vllm serve Qwen/Qwen2.5-1.5B-Instruct --max-model-len 4096 --max-num-seqs 8 \
  --speculative-config '{"method":"ngram","num_speculative_tokens":3}'
```

The selector describes intent. A simultaneous change such as
`--max-num-seqs 16` can confound the comparison. Read the full redacted
deployment diff for additional changes and unknowns. Captured metadata and
sampled discovery have limited scope and cannot verify all settings, continuity
between samples, or replicas. The model operand in the recorded launch can be
redacted even if the served model is known from other evidence.

Check both arms before applying either setting. These commands send no test
traffic.

```sh
for arm in off on; do
  giraffe validate --config "examples/experiments-speculation-$arm.yaml" \
    --request-pack docs/experiments/support-pack.json
  giraffe preview --config "examples/experiments-speculation-$arm.yaml" \
    --request-pack docs/experiments/support-pack.json
done
```

Both previews should show one window at 2 scheduled requests per second for 30
seconds, or 60 scheduled requests. The point ID is
`load_primary_combinations_short_short_constant_r2` at target `vllm`. Find it
in the preview's `request_plan.load_test.points` and the saved report's Load
check `metrics.points`. Load acceptance requires at least 20 valid responses,
zero errors in the measured error population, and 100% correct scored answers.
The first-answer and completion limits of 2,000 ms and 10,000 ms apply to each
response. Choose limits before collecting data. See the
[Load test criteria and clocks](workloads.md#load-test).

### Collect A/A, A→B, and B→A runs

Decide the pairs and repetition count before reading the results. Run one
Giraffe job at a time. Before **every** run below, including consecutive runs
with the same arm, apply that server setting, wait until the model is ready,
and repeat the same preparation. For this recipe, start a fresh process, wait
10 seconds after readiness, then start Giraffe without sending any extra
inference requests. For a warmed workload, choose the same warm-up requests,
order and wait times in advance and apply them to every run. Record the
preparation, cache policy and any change in other traffic. An isolated server
reduces interference. If other traffic cannot be controlled, record that
uncertainty.

Define these shell functions once from the repository root. Each output
directory must be new or empty.

```sh
run_a() {
  giraffe run --config examples/experiments-speculation-off.yaml \
    --request-pack docs/experiments/support-pack.json \
    --output "runs/speculation/$1"
}

run_b() {
  giraffe run --config examples/experiments-speculation-on.yaml \
    --request-pack docs/experiments/support-pack.json \
    --output "runs/speculation/$1"
}
```

| Pair | First run, after preparation | Second run, after preparation |
| --- | --- | --- |
| A/A 1 | `run_a aa1-a1` | `run_a aa1-a2` |
| A/A 2 | `run_a aa2-a1` | `run_a aa2-a2` |
| AB 1 | `run_a ab1-a` | `run_b ab1-b` |
| BA 1 | `run_b ba1-b` | `run_a ba1-a` |
| AB 2 | `run_a ab2-a` | `run_b ab2-b` |
| BA 2 | `run_b ba2-b` | `run_a ba2-a` |

Keep each saved report, including failures and incomplete attempts. The
comparison accepts saved run directories or report JSON files. Each pair takes
the A path first, then the B path, including pairs where B ran first. In A/A,
the labels refer to the first and second runs using the same A configuration.
Each run contributes to at most one pair per comparison. Copies and extra
measurement windows from the same run do not create independent repetitions.

Compare the A/A controls first. Use `AB` as the chronological order of the
two files for each control.

```sh
giraffe experiment --target vllm --point load_primary_combinations_short_short_constant_r2 \
  --pair AB runs/speculation/aa1-a1 runs/speculation/aa1-a2 \
  --pair AB runs/speculation/aa2-a1 runs/speculation/aa2-a2
```

Then compare the off/on pairs. Pass `--json` to the same command to export
the structured result. Save the redacted arm configurations, exact request
pack, deployment evidence, preparation notes, pairing command, run IDs and
all reports together.

```sh
giraffe experiment --target vllm --point load_primary_combinations_short_short_constant_r2 \
  --pair AB runs/speculation/ab1-a runs/speculation/ab1-b \
  --pair BA runs/speculation/ba1-a runs/speculation/ba1-b \
  --pair AB runs/speculation/ab2-a runs/speculation/ab2-b \
  --pair BA runs/speculation/ba2-a runs/speculation/ba2-b
```

The two-report [baseline comparison](running.md#compare-with-a-baseline) also
works on the saved runs, with A as the baseline even for BA. Its regression
tolerance can allow a slowdown to pass.

```sh
giraffe compare runs/speculation/ba1-b --baseline runs/speculation/ba1-a
```

### Read the evidence

- Start with each arm's acceptance outcome and the pair's qualification. Check
  scheduled or planned work, dispatch, sent requests, transport completions,
  valid responses, scored responses and recorded work. A dispatch may end
  before the request leaves the client. A completed transport can carry an
  invalid response. An incompatible workload or incomplete window can leave
  the pair without a comparative delta. For example, if B delivers only 40
  of the 60 scheduled requests because the client could not keep up, a higher
  token rate alone leaves the comparison inconclusive.
- Use `--skip-preflight` for both arms or neither. Even a target tested later
  can warm the server during preflight. For targets sharing a scheme, host
  and port, Giraffe withholds deltas when recorded inference preflights,
  earlier workload order or traffic during the window differ. Giraffe checks
  what share of measured requests each competing request overlapped from
  dispatch to completion. This measures client activity. It cannot establish whether
  the server processed those requests simultaneously. Giraffe also checks
  paths, API versions and effective inference header bindings for participating
  targets. Different recorded proxy settings also prevent a match. Verify
  environment proxy settings separately, since the report records only the
  explicit proxy configuration.
  Header names are case-insensitive. The comparison checks the variable names
  in `headers_env` and `api_key_env`. It cannot detect a change in the value
  behind the same variable name. Both reports must include complete request
  counts, even when you skip preflight. Rerun any arm missing those counts.
  Check separately for other clients and shared hardware behind different
  addresses, which the reports cannot rule out.
- Recompute the observed rates from their counts and the point's sending
  time plus actual drain time. Look for completions during drain and changes in
  output lengths. At a fixed offered rate, both arms may finish all requests
  and differ primarily in timing or drain. A 30-second sending window with
  2 seconds of drain and 60 completions measures 60 / 32, or 1.875
  completions/s. Dividing by the sending time yields a different rate.
  Differences in lengths, completions and drain can explain the arithmetic.
  Their underlying cause can remain unknown even in A/A controls.
- Read first-answer and completion timing, generation pace, throughput,
  errors and correctness with their sample counts and point scope. Report
  correct, timely answers/s only with a configured timing limit and measured
  scoring, timing and observation time. Partial scoring limits the result to
  the scored subset. If failures leave different questions or materially
  different mixes among valid responses, Giraffe withholds timing and
  correctness differences for the affected groups and the overall point.
  Delivery rates and error rates still describe the attempted work. Comparing
  answer lengths requires comparable completions and complete output token
  counts. Positive deltas favor B for objective metrics. The
  calculation is B minus A for higher-is-better metrics and A minus B for
  lower-is-better metrics. Check the pair order and the A/A spread before
  interpreting a small change or relying on the direction of a single pair.
  Keep invalid and inconclusive attempts in the record. The experiment
  reports observed differences with no automatic setting recommendation. Its
  exit code 0 means analysis finished. Use the pair qualification and each
  run's acceptance status when interpreting the result.
- Read speculation telemetry in each report's **Server observations**.
  vLLM draft, proposal and acceptance counters describe activity over valid
  scrape intervals and can include requests from other clients. High token
  acceptance does not establish speedup. Server isolation alone does not
  establish request-linked attribution. For SGLang the latest fresh
  scheduler gauges describe one sample at a time. A workload-window acceptance
  rate would require additional evidence. See
  [speculative-decoding telemetry and coverage](workloads.md#serving-statistics).

The historical variation reported in [issue #195](https://github.com/0dust/giraffe/issues/195)
remains unexplained without the original reports and their workload settings.
The calculations above illustrate how to read new reports. This recipe carries
no live vLLM performance result.

## Alternate two models in one run

Use `giraffe compare-models` to compare the answer times of two models when the
server or laptop drifts during the run. One run sends the same questions to both
models in alternating order, then reports a median ratio and a win count for
each question.

Save a run configuration with exactly two targets. The first is A and the second
is B:

```yaml
targets:
  - name: small
    url: http://127.0.0.1:11434/v1
    model: llama3.2:1b
  - name: large
    url: http://127.0.0.1:11434/v1
    model: llama3.2:3b
```

```bash
giraffe compare-models --config compare.yaml --preview
giraffe compare-models --config compare.yaml --rounds 8
giraffe compare-models --config compare.yaml --rounds 8 --json > comparison.json
```

The questions are the ones Answer correctness sends: the built-in questions, your
`custom_fixtures`, or a request pack from the configuration or `--request-pack`.
Each round sends every question to both models, one request at a time. The model
that goes first alternates by round and by question.

An unmeasured warm-up request goes to the same model before every measured
request. It asks for a one-word answer that isn't one of the measured questions,
and keeps the time limit, output limit and options of the question it precedes,
except tools and `response_format`. On a server that holds one model at a time,
the load happens during the warm-up and stays out of the measured time, so the
time limit must also cover a model load. Each switch costs a full load, so the run
takes longer. Giraffe names the model in each request and leaves loading it to the
server. If a model never answers a warm-up, the result says so. The server's own
message appears only in the terminal, not in the JSON result, and
`retention: none` hides it. A server set to unload a model after every reply, such
as Ollama with `keep_alive: 0`, isn't supported because the measured request would
load it again.

### Read the comparison

- **Median ratio** is the middle value of B time / A time over the complete
  pairs. Above 1, A was faster. The time is the full request, from sending it to
  the last byte.
- **Faster** counts the pairs each model won. A ratio near 1 with mixed wins shows
  no clear difference.
- **Complete pairs** need a valid reply from both models. A failed request, a
  timeout or a failed warm-up removes only that pair. A pair with one reply cut at
  the output limit is also left out, because its time is to the limit. Pairs with
  both replies cut stay in and are counted separately. When both targets use one
  endpoint, a pair is also left out if both replies report the same model, because
  the server may have ignored the requested name. A pair is left out too if a
  warm-up and the measured request after it report different models, because the
  measured time may include a model load. In the JSON result, `left_out` on
  each pair gives the reason.
- **Output tokens**, including reasoning, show whether a model was faster because it
  wrote less. Giraffe asks a streaming server to report them. Set
  `stream_options: null` under `request_options` for a server that rejects the field.
- **Correct answers** cover every measured reply. Questions that need a judge show
  as not scored.

Each question needs at least 6 complete pairs. With 6, two equally fast models
have a 3% chance of one winning every pair; with 5, it is 6%. With fewer the
question is inconclusive, though its numbers are still shown. The whole result is
`measured` with exit code 0 only when every question has enough pairs and every
round finished. Otherwise it is `inconclusive` with exit code 2. Ctrl+C reports the
pairs finished so far with exit code 130. `measured` means there was enough
evidence, not that one model is better.

A server that ignores the requested model but repeats its name in the reply can't be
detected. Rounds repeat the same questions, so a prompt cache can make later rounds
faster for both models. To see how much your setup varies by itself, use the same
model for both targets.

Request options, output and time limits, `max_requests`, `max_duration_seconds`,
`stop_after_errors`, `max_memory_mb` and each target's `starting_gpu_memory` limit
apply as in `giraffe run`. Passing `max_memory_mb` or `max_duration_seconds` during
any request makes the result inconclusive, even if that request finishes. Warm-ups
count toward `max_requests`, and each model gets half of it. The command ignores
`checks`, `samples`, concurrency settings, `overlap_models`, `restart_target`,
`expected_placement`, metrics and judging. It prints the result without saving a run folder, and it isn't
available in the UI.

## Recheck First answer from a saved report

Run First answer once to collect ordinary serial timing, or use a supported
saved result containing the First answer check. For example, on the A server,
save a run with a 500 ms p95 limit and response retention set to none.

```sh
giraffe run --config examples/experiments-speculation-off.yaml --checks first_output \
  --first-output-ms 500 --retention none --output runs/speculation/first-answer
```

Then ask whether those same observations meet an 800 ms p95 limit. Use
`--target` to select one target from a multi-target report. Use `--json` for
the equivalent machine-readable reassessment.

```sh
giraffe recheck runs/speculation/first-answer --target vllm --first-output-ms 800
```

The command works offline and shows the original and revised First answer
limits, p95, eligible count, verdict and reason. The saved report and its
original CI outcome stay intact. Stored response bodies are unnecessary when
the report retains the required measurement evidence. A 500 ms failure can
become inconclusive at 800 ms if the original check stopped before collecting
enough evidence. Reports missing compatible evidence explain why a recheck
is unavailable. Exit code 0 means the reassessment ran. Read the revised
verdict to see whether the check passed.

First answer rechecks require timing evidence bound to the run ID and
target name. If the report lacks that evidence, rerun First answer.

The first-answer deadline used by Load is an individual response limit.
Rechecking the serial p95 does not regrade Load or predict how a new model,
timeout or request pattern would behave. Those changes require fresh traffic.

## Recheck Answer correctness from a saved report

Use a saved run that measured Answer correctness on the built-in deterministic
questions. This works for serial and concurrent runs with compatible evidence,
including runs saved with response retention set to none.

```sh
giraffe recheck runs/answer-correctness --min-correctness 0.9
```

Supply a fraction from 0 to 1. For a multi-target report, add `--target NAME`.
The result shows both verdicts, the accuracy of scored answers, and how many
requests were attempted, completed, scored and correct. Saved scores and
evidence determine what relaxing the minimum can establish. This option
supports built-in Answer correctness only. JSON, custom fixtures, request
packs, judged answers and loaded questions require other evidence.

If the report cannot establish that answers overlapped under the inherited
concurrency setting, the same caveat applies to both verdicts. A passing
accuracy check alone cannot establish server concurrency.

Choose one limit per recheck. Use `--json` for structured output. Both
rechecks read the original report and leave its saved verdict and CI outcome
intact.

## Analyze saved runs in the browser

History lists runs directly inside the selected directory. For the example
above, start the UI from the repository root with the recipe’s output directory.

```sh
giraffe ui --runs-dir runs/speculation
```

Open a completed run from **History**. Choose **Recheck saved result**, then
select the check, target and new limit. The original and revised results
appear side by side.

From a saved Load run, choose **Compare Load pairs**. Select a target and
point, then choose the A and B runs for each pair and tell Giraffe which one
ran first. The result includes matched pairs and explains why a pair could
not be compared. Both actions use saved evidence without sending requests to
an inference endpoint.
