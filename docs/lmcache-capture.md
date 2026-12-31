# Capturing LMCache events

Giraffe can show which cached tokens came from LMCache. It needs a small event
file written by the LMCache MP server. This guide creates that file for one
worker or for a tensor-parallel group.

[The capture script](../scripts/capture_lmcache.py) is a standalone file.
Installing Giraffe with pip does not include it. Copy it into the LMCache server
environment and run it there in place of your usual server command. Append your
normal MP server arguments after `server`. Use a new output file in a private
directory.

For one worker, run

```sh
python capture_lmcache.py --workers 1 --output events.jsonl server
```

For a tensor-parallel group, set `--workers` to the number of workers
participating in **each retrieval**.

```sh
python capture_lmcache.py --workers 2 --output events.jsonl server
```

If two workers each retrieve their shard of a 1,024-token prefix, the request
reused **1,024 tokens**. The script writes that as one retrieval, because
summing both events would double the count.

To investigate partial chunks, add `--chunk-geometry` before `server`.

```sh
python capture_lmcache.py --workers 1 --chunk-geometry --output events.jsonl server
```

This records the effective chunk size for each request and the count of
complete chunks from the lookup result. The only metadata saved from
`mp.lookup` is `chunk_size`. Token IDs and chunk hashes stay out of the file.
Subscribing to this event makes LMCache unpack the prompt's token IDs on
every lookup, which can increase latency on long prompts. The option is off
by default. Keep it off for latency comparisons unless you need this evidence.

Start vLLM as usual. Then run Giraffe with `--lmcache-events` and the path to the
same file. See [Inspecting LMCache restores](workloads.md#inspecting-lmcache-restores)
for how to read the results.

Keep the MP EventBus enabled. The script subscribes at startup in this
process only. It requires the events and fields available in
[LMCache f581e6f5](https://github.com/LMCache/LMCache/tree/f581e6f5/lmcache/v1/mp_observability).
The file includes request IDs, timestamps and counts. Keep it private.

The JSON Lines capture keeps the lookup and the first submission for each
session. Here is one completed transfer.

```json
{"ts": 1798432375.44, "session": "example", "type": "mp.retrieve.end", "meta": {"num_tokens": 1024, "workers": 2}}
```

The timestamp is the last worker's completion time. Each worker must have a
distinct `engine_id`. Token counts, model names and cache salts must agree.
A missing worker leaves a submission without a completed count. Conflicting
events leave the count unavailable. The script keeps up to 4,096 unfinished
groups and discards the oldest pending state when that limit is reached.

Use one capture for one worker or one tensor-parallel group, with one logical
retrieval per request. Keep separate captures for independent replicas.
Repeated transfers for the same session remain separate, so a reader can flag
them as ambiguous. A transfer count alone cannot identify which storage tier
supplied the tokens.
