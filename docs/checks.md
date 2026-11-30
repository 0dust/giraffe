# Checks

[Documentation index](README.md) · [Back to the README](../README.md)

Every run selects checks from this catalog. The four defaults are `access, serving, correctness, first_output`; select additional checks for your endpoint.

| Check · CLI ID | What it checks |
| --- | --- |
| Endpoint response · `access` | Connection, authentication and ordinary inference |
| Response validity · `serving` | Complete, valid, nonempty responses |
| First answer · `first_output` | Time to the first useful answer |
| Generation · `generation` | Answer rate, response time and stream pauses |
| Load test · `load` | Correctness and timing under selected traffic patterns |
| Context recall · `context` | Recall of known facts across long inputs |
| Answer correctness · `correctness` | Answers against expected values |
| JSON correctness · `json` | Expected fields, types and values |
| Cancellation & timeouts · `cancellation` | Caps, stop behavior, client cancellation and follow-up requests |
| Recovery after load · `recovery` | Heavy traffic followed by matched light probes |
| Scale-down continuity · `scale_down` | Active responses, backend draining and survivor capacity during one external replica removal |
| GPU metrics · `gpu` | Available GPU telemetry |
| Prompt cache evidence · `prefix` | Reported cache reuse against independent controls |
| Concurrent conversations · `sessions` | Recall and timing across concurrent conversations |
| Multi-user · `multi_user` | Persistent users sharing request slots, with individual delivery and timing outcomes |
| Gateway quotas & priorities · `gateway_policy` | [Opt-in LiteLLM policy observations](gateway-policy.md) with separate identities, bounded traffic and continued peer service |
| Gateway usage attribution · `gateway_attribution` | Marked requests and final token counts matched to existing LiteLLM spend logs |
| Gateway access policy · `gateway_access` | Declared allow/deny cases using existing test identity references |
| Answer consistency · `consistency` | Answer agreement across repeated requests |
| Tool-call correctness · `tools` | Tool-call structure, names and expected arguments |

## Server observations

The catalog includes verdict checks and two server observations: **GPU metrics** and
**Prompt cache evidence**. Both remain in the selected checks and baseline configuration.
Missing GPU telemetry and missing or inactive prefix caching do not change the
verdict. GPU hardware faults and an exceeded configured temperature limit can
still fail the run. Prompt cache evidence never fails the run.

## Gateway checks

Gateway access is an optional LiteLLM check with explicit expected allow and deny
cases. Configure it in the UI or run the [example](../examples/gateway-access.yaml)
after supplying existing test identity environment references. Network failures
and unsupported error formats remain unverified; no keys or privileges change.
See the [access-policy guide](gateway-access.md) for supported evidence and limits.

Gateway usage attribution matches marked requests and their final token counts
to an existing LiteLLM deployment's spend logs. See
[Gateway usage attribution](gateway-attribution.md) for setup, evidence rules
and limits.

## Defaults, output and result states

When selected, generation uses a **5,000 ms stream-gap limit** if no generation
limit is supplied; this catches stalls without imposing a token speed. Set
`--stream-gap-ms` or YAML `limits.stream_gap_ms` to override it; an explicit YAML
`stream_gap_ms: null` disables this fallback. Recovery can pass
on correctness and error rate without a timing limit; timing remains an observation.

Use `--json` (an alias of `--output-format json`) for machine-readable CLI output.
Use `--structured-output` to add the structured-JSON check, and `--verbose` to show
diagnostic stages and RAM measurements. JSON reports retain those measurements.

Results are **pass**, **fail**, **inconclusive**, **skipped** or **blocked**. Missing delivery or measurement evidence stays inconclusive. Inspect the request evidence before attributing a failure to your inference server.

The [states reference](states.md) lists every status, run state, stop reason and
exit code.
