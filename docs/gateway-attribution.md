# Gateway usage attribution

[Documentation index](README.md) · [Checks](checks.md)

Gateway attribution is optional and independent of simulated users. The bounded
[LiteLLM example](../examples/litellm-attribution.yaml) sends four requests using two
existing virtual keys and reads `/spend/logs/v2`; run it with
`giraffe run --config examples/litellm-attribution.yaml` after setting the three
named environment variables and the served model. It needs an existing LiteLLM
database with spend logging and an observer credential authorized to read both
identities. Giraffe makes only GET requests to the evidence endpoint and does not
create keys, change gateway settings, or reset counters. LiteLLM's available
reader permissions depend on the deployment; a supplied admin credential remains
privileged even though this check only reads.

`targets[].test_identities` contains labels and `api_key_env`/`headers_env`
references. A selected probe identity replaces all target authentication and
custom headers and ignores ambient cookies; `{}` explicitly means anonymous.
Missing references never fall back to the shared key. Identity probes retain
numeric response evidence, not answer text or arbitrary server identifiers.
Ordinary requests continue to use the target's shared credentials.
On marked probes, Giraffe reserves the `x-litellm-trace-id`, `x-litellm-session-id`, and
`x-litellm-spend-logs-metadata` headers and the `litellm_session_id` body field for
generated correlation markers.

The LiteLLM reader sends a bounded UTC date window covering the probes and
settle period on every page. The adapter requires generated request metadata, the matching session
marker, a gateway API-key hash, and complete final prompt/completion token counts.
Each alias must use a distinct virtual key. The adapter recognizes Bearer authorization
and LiteLLM's `x-litellm-api-key` header, and compares key hashes only in memory.
Repeated log rows count once. The final read is scheduled at 85% of
`settle_seconds` to leave time for the request within the collection limit. It must complete
within the run budget before evidence qualifies. For streamed requests, usage
must arrive with or after the finish event. Missing rows, log lag beyond the
bounded wait, changed or ambiguous rows, capped or inconsistent pagination, and
missing final token usage leave the result **unverified**. The adapter uses
marked spend-log rows, so shared counter resets cannot produce a pass. Results separately name
**not selected**, **unavailable**, **unsupported**, **unverified**, and observed
**mismatch**; a verified result covers only the marked requests observed.
Unconfigured or unsupported attribution remains visible and optional in mixed runs.
Shared-key workloads, including Recovery, finish on all targets before attribution. Attribution uses
the remaining request budget. In a request-capped mixed run, Giraffe checks the
reader's status with a bounded GET before sending identity probes.
Exports retain the reader settings and identity references. Changes to the reader,
check settings, or participating references affect attribution comparisons only.
References alone cannot establish that the underlying credential values stayed the same.

The adapter follows LiteLLM's documented
[spend-log API](https://docs.litellm.ai/docs/proxy/cost_tracking) and
[request headers](https://docs.litellm.ai/docs/proxy/request_headers). Controlled
fixtures test that contract; a successful run against your actual gateway is
needed to establish deployment compatibility and attribution.
