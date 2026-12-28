# Capture one LMCache restore across workers

If two tensor-parallel workers each retrieve their shard of a 1,024-token
prefix, the request reused **1,024 tokens**. Summing both events would double
the count.

Run [the capture script](../scripts/capture_lmcache.py) from this checkout
in the LMCache server environment. Use a new file in a private directory.
Replace `2` with the number of workers participating in **each retrieval**.
Append your normal MP server arguments after `server`.

```sh
python scripts/capture_lmcache.py --workers 2 --output events.jsonl server
```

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

Use this with one tensor-parallel group and one logical retrieval per request.
Keep separate captures for independent replicas. Repeated transfers for the
same session remain separate, so a reader can flag them as ambiguous. A
transfer count alone cannot identify which storage tier supplied the tokens.
