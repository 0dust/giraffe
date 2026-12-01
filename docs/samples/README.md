# Sample reports

The recorded runs behind the README examples. Each section links its evidence.
The orders-under-load ZIP holds full reports; open one in the Giraffe UI by
copying its folder into your runs directory, or with
`giraffe report <folder> --html`. Viewing a report sends no inference requests.

## Orders under load: one Ollama setting, before and after

[Download all three reports](orders-under-load.zip?raw=true) ·
[Counts, percentiles, protocol and run IDs](orders-under-load-evidence.json) ·
[Six prompts and expected answers](order-extraction-questions.json)

This is the example on the README. An order-extraction app needs the correct
`order_id`, `status` and integer `quantity` in a JSON answer, within 6 seconds.
The six authored sample orders and the 6-second limit illustrate an application
requirement; they are not customer traffic or a customer service-level agreement.

The November 30, 2026 runs used Qwen2.5 32B Instruct (Q4_K_M) on Ollama 0.40.17,
on an Apple M5 Pro with 64 GB of memory, with Giraffe built from `main`. Each load
stage ran for 60 seconds. The only change between the two compared runs was
`OLLAMA_NUM_PARALLEL`, from 1 to 4. For each run, Ollama was restarted with the
setting and every prompt was sent twice, serially, to warm the prompt cache. The
four-slot run was compared with the one-slot run saved as a baseline. Both used the
same URL, model, prompts, limits and Giraffe configuration.

| At four requests in flight | One Ollama slot | Four Ollama slots |
| --- | ---: | ---: |
| Correct JSON answers | 34 / 34 | 63 / 63 |
| Responses over 6 seconds | 32 / 34 | 0 / 63 |
| Median completion | 7.82 s | 3.81 s |
| p95 completion | 8.35 s | 4.49 s |
| Slowest completion | 8.46 s | 4.83 s |
| Load test | Failed | Passed |

At one request in flight, both runs answered every request correctly within
2.3 seconds. The baseline comparison reported no material regression and the
four-request stage newly accepted. Giraffe's comparison also warns that the
baseline server ran one request at a time against four requested, so the two
timing populations differ; that difference is the change being tested. These
runs do not establish a maximum capacity or a general effect of this setting.

The README animation is a third run, recorded on December 1 from the browser
UI's home page with the one-slot setting. It loads
[the setup](orders-under-load.zip?raw=true): the same six prompts and 6-second
limit, with response validity, first answer and 60-second load stages at 1, 2,
3, 4, 6 and 8 requests in flight, after the same warm-up. All 206 load answers
were correct. The 1-request stage passed; the 3, 4, 6 and 8-request stages
failed with 9, 32, 33 and 35 responses over 6 seconds. The 2-request stage is
inconclusive because the one-slot server never overlapped streams. Playback is
compressed and each frame has a step caption above it; the UI frames are not
edited apart from a cursor overlay. Every report is in the download.

### Cold caches after a restart

An earlier four-slot attempt skipped the warm-up and was compared with an earlier
one-slot baseline. It passed both load stages, but Giraffe reported a material
regression: the median time to the first answer in the quiet serial phase rose
from 82.5 ms to 381.2 ms. Afterwards, on the warm server, the same serial prompts
took about 80 ms. With four slots, each slot started without the cached prompt.
That attempt is not used as the README result, and its report is not included.

## Ollama context comparison

[All 45 matched recall cases](context-recall-evidence.json) ·
[Complete input and response for the illustrated request](context-request-evidence.json)

These November 17 runs used the same Qwen2.5 7B Q4_K_M model with Ollama 0.40.16
on a Colab T4. The server reported context 4096 without an override; the second
configuration set `OLLAMA_CONTEXT_LENGTH=8192`. All 45 quiet-phase recall requests
have matching prompt hashes across the two runs.

| Quiet-phase recall answers | Context 4096 | Context 8192 |
| --- | ---: | ---: |
| Correct | 26 / 45 | 44 / 45 |
| Wrong | 19 / 45 | 1 / 45 |

The same 18 medium/long cases changed from wrong to correct. One short recall
case failed at both settings. These are synthetic questions from one pass per
configuration, not an estimate of general model accuracy. Other checks in both
complete runs failed. The later loaded phase repeated these prompts and is not
an independent replication; it is excluded from the headline counts.

These records are retained as a synthetic test example. They are not a
production-workload comparison. The README cites the counts above.

### Inspect one answer

The question asks for Entry 9239's badge code, `ZM-5744`. At context 4096 the
recorded answer was `NR-9239`, despite HTTP 200 and a normal stop. At context 8192
the same request returned `ZM-5744`.

**Context 4096 — wrong answer.**

![Expected ZM-5744; recorded NR-9239](../assets/readme/ollama-default-recall-medium-d0-0-ui.jpg)

**Context 8192 — correct answer.**

![Expected and recorded ZM-5744](../assets/readme/ollama-ctx8k-recall-medium-d0-0-ui.jpg)

These original UI captures show an excerpt of the input. The linked matched
request retains the full synthetic register. This corrected answer also took
longer; this example does not claim a speed improvement.

## Tool-call mismatch

[Recorded request and expected call](tool-call-evidence.json)

The prompt requests cancelled orders for customer `C-41442`. The model returns a
valid `search_orders` call with `C-41422`. The response protocol passed; the
expected-argument check failed. There was no assistant-text requirement.

This is one streamed request from the November 17 Qwen2.5 7B Q8_0 / llama.cpp /
Colab T4 experiment, not a general conclusion about Q8.
Giraffe checked the tool call without executing it.

## Provenance

The context and tool-call records keep each source report's SHA-256 hash and run
ID. The orders-under-load ZIP holds the full reports with local paths replaced;
requests, answers, scores and timings are unchanged. The context screenshots are
JPEG conversions at 1280 pixels wide.
