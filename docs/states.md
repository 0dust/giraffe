# States and lifecycles

## Run verdict and check status

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `pass` | Acceptance criteria met. | Yes |
| `fail` | Acceptance criteria failed. | Yes |
| `inconclusive` | Evidence cannot establish a result. | Yes |
| `skipped` | Check was not evaluated. | Yes |
| `blocked` | A prerequisite prevented evaluation. | Yes |

Where you see it: `report.json` `overall` and `checks[].status`, CLI JSON `outcome`.

| Exit code | Meaning |
| --- | --- |
| `0` | `pass` |
| `1` | `fail` |
| `2` | `inconclusive` |
| `3` | `blocked` |
| `4` | Usage or configuration error |
| `130` | Cancelled (Ctrl+C) |

- A `skipped` overall verdict exits 2.
- Exit 3 wins over the verdict when a required check is blocked or a target had a client error, so `outcome` can be `fail` with exit code 3.
- A guard can block a valid configuration before the suite starts; no run report is written. The CLI JSON
  object then has `outcome` `blocked`, the guard's `message` and `reasons`, one entry in the shape of
  `checks[].reasons`: `{"code": "blocked_before_start", "params": {"blocker": ...}}`. `blocker` is
  `preflight_failed` (the object also names the `target`), `tokenizer_unavailable` or `open_file_limit`
  (the object also lists the guard's `errors`). `--junit` and `--summary-md` show each selected check as
  blocked with the same message.
- `--fail-on` never changes exit 3 or 130.

| Check status | JUnit mapping |
| --- | --- |
| `fail` | `failure` |
| `blocked` | `error` |
| `skipped`, `inconclusive` | `skipped` |

### Check verdict reasons

In `report.json`, `checks[].reasons` is an ordered list of machine-readable
objects with a `code` and `params`. The first entry names the cause that set
the final check status. Later entries add context. Use `checks[].status` to
read the verdict. Passing checks omit `reasons`. An inconclusive result can
also omit it when its check type lacks structured reasons or the report was
saved before those reasons were added.

For example, a First answer failure based on two timing violations outside
client scheduling delays can report this entry:

```json
{"code": "timing_limit_exceeded", "params": {"violations": 2, "qualified": true}}
```

Configuration identifiers in reason parameters are limited to 256 characters.
If an imported baseline run ID exceeds that limit, the baseline regression
reason omits the ID. The baseline check still carries the full ID in
`metrics.baseline_run_id`.

Cancellation reports five section statuses in `metrics.cancellation_results`.
The overall result can pass when all five pass. Its reasons list any verified
mechanism failures in verdict order, starting with `server_stop_failed` when
matching server evidence shows that a cancelled request kept running. When the
server-stop section determines an inconclusive verdict, its code is
`backend_unverified`. An unrun cap probe is `cap_not_run`, an incomplete set of
follow-ups is `followup_not_run`, and unscored completed answers are
`missing_judgments`.

The interaction checks report these verdict reasons, among others. Check
metrics retain the supporting per-case evidence.

| Check | Example reason | Evidence |
| --- | --- | --- |
| Prefix | `prefix_reuse_not_observed` | A majority of planned repeats did not show reuse. Prefix is observational, so a failing evaluation is reported as inconclusive. |
| Knee discovery | `knee_not_established` | The tested levels did not establish a reliable throughput plateau. See the measured curve and stop reason. |
| Sessions | `session_concurrency_below_two` | The configured concurrency did not allow two conversations to overlap. |
| Consistency | `strict_consistency_violated` | Completed answers varied within a level or against the level-1 comparison. |
| Tools | `tool_fixture_failed` | One or more fixture and delivery-mode cases failed. The reason lists the failed components and counts the cases. |

Multi-user reports established failures in summary order. A failed per-user
criterion uses `user_criteria_failed`, including a failed recovery comparison.
Fairness uses `delivery_fairness_failed` with the highest failed ratio, its
limit, and the window role when one exists. A failed matched noisy-neighbor
comparison uses `noisy_neighbor_interference_failed`. A failed cancellation
follow-up uses `followup_failed` with the simulated user ID. Measurement-only
runs use `missing_acceptance_limit`. Missing acceptance evidence uses
`multi_user_evidence_incomplete`.

Expected placement (`placement`, present only when a target sets
`deployment.expected_placement`) uses `placement_mismatch` with `expected` and `observed`
when the runtime reports another placement. It uses `placement_unverified` with `expected`
and a `cause` when no verdict is possible: `not_observed`, `replicas_unresolved`,
`identity_mismatch` or `split_not_conclusive`.

Load reports the reason for the leading cause of its verdict first, then the
remaining causes shown under Details. Reasons with identical codes and parameters
appear once. A blocked condition can lead with `context_exceeded` and the known
context window in tokens, or `internal_error` when execution failed. Inconclusive
conditions can report `load_not_delivered` with the delivery cause, the highest
requested level, and the highest evidenced overlap in that cause group. Each
maximum is computed independently. Other inconclusive reasons include
`incomplete_delivery` with counts of scheduled work that was never sent and
`interference_comparison` with the missing comparison prerequisite. An established
slowdown over the configured limit uses `interference_slowdown_exceeded`. If
client scheduling delay overlaps that slowdown, the condition is inconclusive
with `client_delayed`. Per-condition and per-shape evidence remains in
`metrics.points`. A condition cut short by a run stop names that stop with the same
code as the other checks, such as `error_threshold_reached` or
`memory_limit_reached`. `endpoint_unresponsive` can describe an abort of that target
while other targets continue. `run_stopped` remains for stops without a code of
their own, with the cause in `stop_kind`.

Gateway access uses `access_policy_mismatch` with the number of cases that differ
from the declared policy. Without a mismatch, it lists each distinct cause that left
a case unverified, in case order. Gateway policy labels each sentence of its summary,
such as `policy_limit_exceeded` or `rejection_not_attributed_to_policy`. Gateway
attribution uses `attribution_mismatch` for a difference and
`attribution_evidence_incomplete` when some marked requests lack matching evidence.
Access and attribution name a run stop with the same code as the other checks. When a
failed restart skips the gateway probes, all three checks report `restart_not_ready`
and its cause. A configuration problem that alone leaves the verdict inconclusive, such as
`access_matrix_incomplete` or `priority_default_pool_declared`, stays first.
Case rows, policy users, and identities remain in the check metrics.

## Baseline comparability

`report.json` exposes `baseline.targets[].comparability` and the worst target verdict
at `baseline.comparability`. These describe like-for-like evidence, independently
of regression `status` or absolute acceptance.

| Verdict | Meaning |
| --- | --- |
| `comparable` | No comparison reasons were recorded. |
| `not_comparable` | At least one reason establishes incompatible work or evidence. |
| `unknown` | Reasons only establish missing or unknown evidence. |

A target is `not_comparable` if any `reason_details[].code` maps to that verdict;
otherwise it is `unknown` if any code maps to unknown, and `comparable` with no
reasons. A Load acceptance point whose `acceptance_change` is `work_changed` also
bounds the target verdict, even though such points add no `reasons` entry. Its own
`load_test.points[].comparability` is `not_comparable` when both runs record different
work and `unknown` when request evidence is missing.
Most codes ending in `_differs` require evidence recorded on both sides. When one
run lacks or has invalid evidence, the matching `_unknown`, `_missing` or
`_incomplete` code names that run in `side` based on the saved manifests before
defaults are filled in. For `cancellation_grading_differs`, differing grading
versions or missing or invalid required grading withhold only the affected
target's cancellation comparisons. Runs with the same valid grading version can
compare different cancellation results. For `grading_differs`, only results that
depend on those answers are withheld: correctness rates, Load acceptance decided
by correctness, and every Multi-user result, because Multi-user counts a wrong
answer as an error. Timing and error comparisons for other checks still apply.
When several items (turns, users, requests, recovery phases) are compared, a
difference confirmed on both runs for any item wins over missing evidence on
another: the code is `_differs`. Only with no confirmed difference does missing
evidence give the `_unknown` or `_incomplete` code.
Missing per-request evidence, such as a request hash, stream flags or token counts,
never counts as changed work. Some `reasons` text covers both cases ("differs or lacks
evidence"); the code tells them apart.
Noisy-neighbor exposure is compared per logical short request (the same prompt and
settings). If any repeat of that work lacks evidence in either run, a changed exposure
there is `user_delivery_incomplete`. Work with complete evidence in both runs can still
confirm a difference, for example when it was exposed in only one of them. Changed
proportions between requests stay incomplete while any request lacks evidence. A run left
with no matched short request that overlapped heavy work is always incomplete, because a
run that stopped early or lost its control requests looks the same. A baseline
saved before runs recorded these gaps (`unresolved_probe_request_ids`) cannot confirm a
difference.
The report uses the worst target verdict:
`not_comparable` > `unknown` > `comparable` (empty targets are `comparable`).
In gateway-access-only comparisons, `reasons` and `comparability` cover only
access reasons, including target identity; unrelated shared-workload reasons do
not participate. `comparable` can coexist with an `inconclusive` comparison
`status`, for example when there are too few samples to conclude a regression.
`reasons` prose stays for people; agents should read `comparability` and
`reason_details[].code`. Details about one side include `side: "current"` or
`side: "baseline"`; setting and field names use `key`.
Unrecorded reasons retain the `comparison_unavailable` fallback and log a warning
in production; strict test mode raises, so new reason paths must declare a code.
`giraffe describe` exposes `baseline_comparability`, `baseline_reason_codes`,
`load_acceptance_changes` and `load_level_comparisons` in its `states` block.

| Code | Verdict | Meaning |
| --- | --- | --- |
| `setting_missing` | `unknown` | Recorded setting is missing. |
| `setting_unknown` | `unknown` | Recorded setting cannot be established. |
| `target_unknown` | `unknown` | Target identity key is missing from either run. |
| `config_invalid` | `unknown` | Recorded configuration is invalid. |
| `request_pack_unknown` | `unknown` | Request pack identity is missing. |
| `multi_user_policy_unknown` | `unknown` | Multi-user summary or window policy is missing. |
| `fixture_pack_unknown` | `unknown` | Fixture pack identity is missing, invalid, or recorded by only one run. |
| `custom_fixtures_unhashed` | `unknown` | Custom fixture content has no recorded hash. |
| `gateway_access_missing` | `unknown` | Baseline gateway access check is missing. |
| `gateway_access_settings_unknown` | `unknown` | Gateway access settings are missing or invalid. |
| `gateway_access_workload_version_unknown` | `unknown` | Gateway access workload version is missing or invalid. |
| `load_samples_missing` | `unknown` | Request samples are absent from one load run. |
| `user_fairness_unknown` | `unknown` | Per-user fairness evidence is missing or unqualified. |
| `user_delivery_incomplete` | `unknown` | Per-user delivery or scenario evidence is incomplete. |
| `comparison_unavailable` | `unknown` | Unrecorded or undeclared comparison reason fallback. |
| `setting_differs` | `not_comparable` | Recorded setting differs. |
| `limit_constrained` | `not_comparable` | Changed run limit constrained executed work. |
| `target_differs` | `not_comparable` | Recorded target identity values differ. |
| `schema_differs` | `not_comparable` | Report schema is unsupported. |
| `timing_method_differs` | `not_comparable` | Client timing measurement methods differ. |
| `outcome_counting_differs` | `not_comparable` | Request outcome counting rules differ; rerun the side with the older rule (`side`). |
| `outcome_counting_outdated` | `not_comparable` | Both reports use an older outcome counting rule; rerun both runs. |
| `run_aborted` | `not_comparable` | Run was aborted. |
| `evaluation_failed` | `not_comparable` | Answer evaluation failed. |
| `config_unsupported` | `not_comparable` | Recorded configuration version is unsupported. |
| `request_source_differs` | `not_comparable` | Effective request source differs. |
| `request_pack_differs` | `not_comparable` | Request pack identity differs. |
| `judge_incomplete` | `unknown` | Judge results are incomplete. |
| `multi_user_policy_differs` | `not_comparable` | Multi-user summary or window policy differs. |
| `cancellation_grading_differs` | `not_comparable` | Required cancellation grading versions differ or the grading is missing or invalid. |
| `grading_differs` | `not_comparable` | Compared answers were graded under different rules; rerun the side with the older rules (`side`). |
| `answer_scoring_differs` | `not_comparable` | Answer scoring rules differ and the older run left repeated-text replies unscored; rerun the older side (`side`). |
| `fixture_pack_differs` | `not_comparable` | Fixture pack identity differs. |
| `target_absent` | `not_comparable` | Target is absent from the baseline. |
| `gateway_access_settings_differs` | `not_comparable` | Gateway access settings differ. |
| `gateway_access_transport_differs` | `not_comparable` | Gateway access transport settings differ. |
| `gateway_access_workload_version_differs` | `not_comparable` | Gateway access workload versions differ. |
| `user_delivery_differs` | `not_comparable` | Per-user work differs. |
| `user_delivery_zero_baseline` | `unknown` | Zero baseline delivery prevents relative comparison. |
| `user_slots_differs` | `not_comparable` | Changed available slots constrained scheduled offers. |
| `load_work_excluded` | `not_comparable` | Load work cannot be compared. |
| `scale_down_unsupported` | `not_comparable` | Separate scale-down events cannot be compared. |
| `knee_unsupported` | `not_comparable` | Knee discovery can measure different concurrency levels in each run. |
| `user_fairness_differs` | `not_comparable` | Per-user fairness work or overlap differs. |

### Load acceptance changes

Where you see it: `baseline.targets[].load_test.points[].acceptance_change`.
These preserve the existing acceptance comparison independently of comparability.

| Value | Meaning |
| --- | --- |
| `not_established` | Acceptance is not established. |
| `not_tested_in_current` | Level was not tested in the current run. |
| `not_tested_in_baseline` | Level was not tested in the baseline. |
| `work_changed` | Work changed or cannot be matched; acceptance change is not attributable. `comparability` tells which. |
| `unchanged_accepted` | Tested load remains accepted. |
| `unchanged_not_accepted` | Tested load remains not accepted. |
| `lost` | Previously accepted tested load now fails. |
| `gained` | Previously failing tested load is now accepted. |
| `accepted_baseline_not_established` | Accepted now; baseline acceptance was not established. |
| `not_established_in_current` | Preservation is unverified in the current run. |
| `not_established_in_baseline` | Baseline acceptance was not established. |

`baseline.targets[].load_test.points[].comparison` says whether the comparison
verdict covers the level. When the two runs' requests do not match, `unmatched`
gives the reason. An unmatched level that the baseline sent requests at makes the
comparison inconclusive unless a regression was found. `comparability`
reflects only `work_changed` levels, so read `comparison` for a level that one run
did not send or whose request mix shifted.

| Value | Meaning |
| --- | --- |
| `compared` | Requests match, and acceptance or at least one metric was compared. |
| `partial` | Requests do not match, but at least one metric was still compared. |
| `acceptance_only` | Only one run sent requests, but whether each run accepted the level was still compared. |
| `excluded` | Requests do not match, and nothing was compared. |
| `insufficient` | Requests match, but there is too little evidence to conclude. |

`comparison_summary.load_levels` holds the same coverage as sentences. The CLI,
run page, HTML export and JUnit show them unchanged. `giraffe compare --output-format
json` returns them as `comparison.load_levels`.

## Gateway policy qualification

Where you see it: check `metrics.gateway_policy.qualification`, paired with the
check status the gateway policy evaluator returns. These are final conclusions, not run phases.
`GATEWAY_POLICY_QUALIFICATIONS` and `GATEWAY_POLICY_STATUSES` declare the complete pairs.

| Value | Meaning | Terminal? | Check status |
| --- | --- | --- | --- |
| `unverified` | Evidence or window assumptions cannot establish enforcement. | Yes | `inconclusive` |
| `unavailable` | Policy is absent or the selected capability is unsupported. | Yes | `inconclusive` |
| `observed_failure` | Qualified evidence contradicts the declared allowance. | Yes | `fail` |
| `observed` | Attributed rejection and continued peer service establish the bounded observation. | Yes | `pass` |
| `unexercised` | No dispatched policy traffic, no attributed rejection, or no continued peer service. | Yes | `inconclusive` |

A would-be `observed` / `pass` becomes `unverified` / `inconclusive` when request
preparation or output-budget exclusions exist. Failure evidence retains its verdict.
`unavailable` is optional unless gateway policy is the only selected check; all other
qualifications remain required. Reasons and `interpretation` are prose, not enums.
`peer_continuation`, `overlap_observed`, `comparable_actual_work`, `complete`,
`identities_distinct` and `response_cache_hit_reported` are booleans, not qualifications.
There is no additional summary vocabulary: `settings` retains declared configuration,
`users` retains counts and evidence, and `stop_reason` retains its original reason text.
Run-level blockers in `check_finalization.py` apply afterwards: a client setup error makes a
non-failing check `blocked`, and an interruption makes a passing check `inconclusive`.
They change the final check verdict, not the qualification.

## Gateway access observation

Where you see it: `metrics.gateway_access.cases[]`. `GATEWAY_ACCESS_EXPECTED`
declares the policy-side `expected` values `allow` and `deny`.
`GATEWAY_ACCESS_OBSERVATIONS` declares the observed decisions.
`GATEWAY_ACCESS_CASE_STATUSES` maps observed decision to expected decision to status.

| Value | Meaning | Terminal? | Case status |
| --- | --- | --- | --- |
| `allow` | Qualified assistant completion, refusal, or metered reasoning completion. | Yes | `pass` for expected `allow`; otherwise `fail` |
| `deny` | Recognized gateway authentication or model-access denial. | Yes | `pass` for expected `deny`; otherwise `fail` |
| `unverified` | Unrun or unsupported/incomplete evidence. | Initial and final | `inconclusive` for either expectation |

`denial_kind()` has a separate `GATEWAY_ACCESS_DENIAL_KINDS` vocabulary:

| Value | Meaning | Terminal? | Effect |
| --- | --- | --- | --- |
| `unknown` | The response does not prove a supported denial. | Yes | Does not establish `deny` |
| `authentication` | Recognized LiteLLM HTTP 401 authentication denial. | Yes | Establishes `deny` with matching request evidence |
| `model_access` | Recognized LiteLLM HTTP 403 model-access denial. | Yes | Establishes `deny` with matching request evidence |

Case `reason` uses `GATEWAY_ACCESS_REASONS`. Reasons describe evidence; they do not
independently determine a verdict. The observation/expectation table above does.

| Value | Meaning | Terminal? | Observation / status rule |
| --- | --- | --- | --- |
| `not_run` | No completed case probe. | Initial and final | `unverified` |
| `request_cancelled` | Probe cancelled. | Yes | `unverified` |
| `identity_changed` | Credentials changed after preflight. | Yes | `unverified` |
| `identity_unavailable` | Declared credentials are unavailable. | Yes | `unverified` |
| `fallback_reported` | Gateway reported attempted fallback routing. | Yes | `unverified` |
| `model_group_mismatch` | Resolved model group differs. | Yes | `unverified` |
| `valid_completion` | Qualified valid assistant answer. | Yes | `allow` |
| `assistant_refusal` | Qualified nonempty assistant refusal. | Yes | `allow` |
| `metered_reasoning_completion` | Full output cap accounted for by reasoning. | Yes | `allow` |
| `gateway_authentication` | Qualified authentication denial. | Yes | `deny` |
| `gateway_model_access` | Qualified model-access denial. | Yes | `deny` |
| `incomplete_or_unsupported_response` | No supported access proof. | Yes | `unverified` |
| `request_not_dispatched` | Probe could not reach transport dispatch. | Yes | `unverified` |
| `auth_header_unverified` | Credential headers could not be qualified. | Yes | `unverified` |
| `identity_conflict` | Opposite expectations share credentials. | Yes | `unverified` |
| `unsupported_profile` | Access profile is unsupported. | Yes | `unverified` |
| `run_deadline` | Run duration prevented the probe. | Yes | `unverified` |
| `run_stopped` | Another run stop prevented the probe. | Yes | `unverified` |
| `request_budget_exhausted` | Request budget prevented the probe. | Yes | `unverified` |

Rows retain their original decisions and reasons; aggregation does not fold them.
Any failed case makes the check fail. A pass requires both expected `allow` and
expected `deny`, with every case verified; otherwise the check is inconclusive.
A preparation failure downgrades a would-be check pass. Run-level blockers in
`check_finalization.py` apply afterwards: a client setup error makes a non-failing check
`blocked`, and an interruption makes a passing check `inconclusive`. They change the final
check verdict, not the case rows. The summary's `qualification` is explanatory prose,
independent of gateway policy qualification above.

## Traffic offer outcomes

`OFFER_OUTCOMES` is the union of the traffic and multi-user offer vocabularies.
It is independent of request outcomes: an offer can exist without an HTTP attempt.
`TRAFFIC_OFFER_OUTCOMES` contains the six values below. `OFFER_TRANSIENT_OUTCOMES`
is only `dispatching`; `OFFER_TERMINAL_OUTCOMES` contains every other union value.
Here terminal means eligible for final accounting, not immutable: dispatch can still
revise `started` and cancellation can still revise `cancelled`.

| Value | Meaning | Terminal? | Load-test summary effect |
| --- | --- | --- | --- |
| `not_offered` | Initial entry or offer that never dispatched. | Initial and final | Counts in its result group's `not_offered` and `not_sent`; if no earlier `blocked`, `fail`, `client_delay` or cut-short reason applies to that group, the group is `inconclusive` with `incomplete_delivery` |
| `dispatching` | Slot acquired, coroutine not yet entered. | No | Counted as `not_offered` |
| `started` | Dispatch coroutine entered; transport dispatch is not yet established. | Yes, revisable | Not counted from the ledger; `dispatched` comes from request records |
| `cancelled` | Dispatch coroutine was cancelled. | Yes, revisable | Not counted from the ledger; the request record's cancellation provenance sets its outcome |
| `dropped_local` | No immediate local slot. | Yes | Counts in its result group's `local_drops` and `not_sent`; same group rule as `not_offered` |
| `dropped_late` | Scheduled arrival missed its lag tolerance. | Yes | Counts in its result group's `late_arrivals` and `not_sent`; same group rule as `not_offered` |

These effects apply per result group. A point takes the worst status among its result
groups (`fail`, then `blocked`, then `inconclusive`, then `pass`); its `reason` and
`reason_code` come from the first group, in group order, with that status. A point can
therefore report another group's reason, for example `insufficient_responses`, while the
group with dropped offers shows `incomplete_delivery`. A local preparation failure can then
turn a passing point into `inconclusive` with `not_dispatched`, and an interference
comparison can change the status and reason; the code then comes from the first group with
the new status, or is `comparison` if none has it.

Every traffic ledger write is guarded against `OFFER_TRANSITIONS`, including the
idempotent `not_offered` write. Initialization fills the ledger with `not_offered`.

| From | Allowed writes |
| --- | --- |
| `not_offered` | `not_offered`, `dispatching`, `dropped_local`, `dropped_late` |
| `dispatching` | `started`, `dropped_late`, `not_offered` |
| `started` | `cancelled`, `dropped_late`, `not_offered` |
| `cancelled` | `not_offered` |
| `dropped_local` | None |
| `dropped_late` | None |

Tasks cancelled before coroutine entry become `not_offered`. Explicit traffic also
maps cancellation without a request record to `not_offered`. A normal cancellation
with a record retains `cancelled`. Load-test result groups (`load_test.py`) fold
`dispatching` into `not_offered`; drop counts stay separate. The point sums its groups' `local_drops`,
`late_arrivals` and `not_sent`, and has no `not_offered` count.
Offer `started` is not the count of proven endpoint attempts. Request record outcome
counts retain the independent per-module rules in the request outcome section.

## Multi-user offer outcomes

`MULTI_USER_OFFER_OUTCOMES` contains five final accounting values. `offered` and
`dispatched` are separate boolean flags: reservation sets `offered`; the transport
start callback sets `dispatched`. Initialization uses `not_offered` with both false.

| Value | Meaning | Terminal? | Summary / verdict effect |
| --- | --- | --- | --- |
| `dispatched` | Transport start callback ran, regardless of the raw traffic value. | Yes | Counts one dispatched offer; request evidence determines verdict |
| `dropped_local` | No dispatch and raw traffic outcome is a local drop. | Yes | Counts a local drop |
| `dropped_late` | No dispatch and raw traffic outcome is a late drop. | Yes | Counts a late drop |
| `unissued` | No dispatch/drop, but the offer was reserved. | Yes | Counts reserved work without an endpoint attempt |
| `not_offered` | No dispatch/drop and offer was not reserved. | Initial and final | Counts work beyond the budget/stop boundary |

Final mapping uses that table's order: `dispatched` flag first, then raw drop value,
then `offered` flag for `unissued`, else `not_offered`. Final values are guarded
against the multi-user subset. Counts preserve `planned = offered + not_offered` and
`offered = dispatched + dropped_local + dropped_late + unissued`. Traffic's `dispatching`
folding is deliberately not used for multi-user accounting.

Any `dropped_local`, `dropped_late`, `unissued` or `not_offered` offer in a measurement
window marks that user's coverage `partial` (or `unexercised` with no attempts).
The user and the window each become `inconclusive` unless they already failed.

With fewer than two users, fairness is `not_applicable`. Otherwise, fairness reports
the undelivered schedule. Recovery checks each phase separately. If a phase is missing,
was cut short, lacks a start or end time, or has an incomplete drain, recovery reports
incomplete coverage and skips the schedule check for that phase. For other phases,
recovery reports any undelivered schedule.

The gateway policy, gateway access, traffic and multi-user guards always log a warning.
Under `STRICT_TRANSITIONS` in tests they also record the violation, and the test fails
when it ends; the run itself behaves as in production. These guards run inside workload
tasks that contain exceptions on purpose, so raising there would change the run instead
of failing the test.
The declarations and sorted JSON-serialisable mappings appear in `describe()`.

## Check phases

| Phase | Meaning | Allowed next phases |
| --- | --- | --- |
| `inference` | Check workload is pending or running. | `inference`, `judging`, `done` |
| `judging` | Inference finished; judge scoring is pending. | `judging`, `done` |
| `done` | No work remains for this check. | `done` |

Every configured check starts in `inference` for each target. When inference finishes,
`correctness` and `load` enter `judging` if the request pack contains
judge-scored specs and judging is still pending. Other checks go directly to `done`.
After judging, all checks become `done`.

`unfinished` is a separate flag: a check can be `done` and still be unfinished
because it stopped early. The phase is internal runner state, not a report field.
These values are not exposed in `giraffe describe`; its `judged_checks` lists the checks that wait for judging.

## Request status

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `completed` | Response processing completed. | Yes |
| `failed` | Request failed. | Yes |
| `timeout` | Request timed out. | Yes |
| `cancelled` | Request was cancelled. | Yes |

Where you see it: `report.json` `requests[].status`, `evidence.jsonl`.

`valid` is true only for `completed` requests whose response was usable. Request outcomes distinguish invalid responses from excluded cases such as reasoning-budget exhaustion.

## Request outcomes

Each record declares its derived `outcome` in `report.json` and `request_completed`
events. This is an output field, derived from the request evidence when loading old
reports too. The first matching row below wins; correctness (`score`) is a separate
axis and does not change the outcome.

| Precedence | Outcome | Meaning | Counting class |
| --- | --- | --- | --- |
| 1 | `not_dispatched` | Preparation failed before the request could be sent; explicitly marked `not_dispatched: true`. Missing dispatch timing alone does not establish this. | Excluded |
| 2 | `intentional_stop` | `intentional` is true: a designed client cancel, deadline, chunk limit, or timeout override stopped the request. | Excluded |
| 3 | `cancelled` | Status is `cancelled` without an intentional stop; `termination_reason` describes the run, user (`user_stop`), shutdown (`server_shutdown`), memory, or external stop. | Excluded |
| 4 | `timeout` | Status is `timeout` without an intentional stop. | Error |
| 5 | `budget_exhausted` | The reasoning-budget predicate identifies exhaustion without a useful answer, including matching `failed` records. | Excluded |
| 6 | `failed` | Status is `failed` and no earlier outcome matched, including connection errors. | Error |
| 7 | `invalid` | Status is `completed` and `valid` is false. | Error |
| 8 | `ok` | Status is `completed` and `valid` is true. | Evaluated success |

Errors are `invalid + failed + timeout`. Evaluated requests are `ok + errors`;
error rate is `errors / evaluated`, or null when evaluated is zero. Excluded
outcomes (`intentional_stop`, `cancelled`, `budget_exhausted`, `not_dispatched`)
are reported separately and enter neither numerator nor denominator.
`giraffe describe` exposes `request_outcomes`, `request_outcome_errors`, and
`request_outcome_excluded` in its `states` block.

Preparation failures are Giraffe-side failures. They count toward the live failed
count and `stop_after_errors`, while staying outside the server error rate. A
check, load point or group, traffic stage, or multi-user window or user containing
one cannot pass. Only a passing result becomes inconclusive; all other statuses
keep their status and existing failure, blocked, execution-error, or skipped
explanations. A measurement with no acceptance criteria remains `measured` and
includes the preparation warning. The shared reason is: "N request(s) could not be prepared
locally and were not sent; fix the request inputs and rerun."

### Module rules

The shared outcome and error denominator leave these deliberate additions:

| Module | Additional rule |
| --- | --- |
| Runner | Serving failures exclude stress-scenario timeouts and context rejections. The live failed count includes preparation failures and `score is False`; probe scenarios are otherwise excluded. Designed deadline/cancel probes remain intentional stops when their request timeout fires first. |
| Multi-user | User-visible errors also include `score is False` and truncated conversation turns. Missing terminal turns remain in that error denominator. Intentional rows remain outside timing-attainment attempts. Preparation failures still stop the run at the error threshold and prevent affected users and windows from passing; existing throughput and comparison failures retain their verdicts, while measurement-only results stay measured with the warning. |
| Load test | Offer-ledger `not_sent` stays separate. Any cancellation still makes a group inconclusive. |
| Scale down / gateway policy | Preparation failures and reasoning-budget exhaustion are not server errors and cannot establish a pass. Observed server or policy failures still take precedence. Scale down additionally requires clean stream termination, a recognized terminal finish reason, and no response-level error. Gateway HTTP 429 evidence is classified against the declared policy. |

New manifests declare `outcome_counting_version: 2`. A saved report file without the
key loads as version 1, which covers every report saved before this rule. A comparison needs both sides on the current version, because older counts depend
on retained response bodies: identical results saved with different `retention` can
count differently. If one side is older, the reason is `outcome_counting_differs`
with `side` naming it ("rerun the baseline" or "rerun the current run"). If both are
older, the reason is `outcome_counting_outdated` ("rerun both runs"). Both are
`not_comparable`.

New manifests also declare `answer_scoring_version: 2`; a manifest without the key
used version 1, which left every unmatched `exact` or `contains` answer at the output
cap unscored. When the versions differ and the older run has unscored `exact` or
`contains` replies that [repeat text until the output cap](running.md#response-warnings),
the affected correctness comparisons are withheld with `answer_scoring_differs`.
Reports whose saved configuration has no `prefill` key may predate that warning, so
their saved reply text is checked instead. If `retention` removed the text, such a
reply counts as possibly repeated when it had at least 64 characters. Timing and
delivery still compare, except in `multi_user`, where a wrong answer is also a
request error.

## Run state

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `queued` | Accepted, not started (reserved; current builds go straight to running). | No |
| `running` | Run is executing. | No |
| `stopping` | Stop requested, saving partial results. | No |
| `completed` | A report was saved; the verdict may still be fail. A stopped run is `completed` with `abort_reason` set. | Yes |
| `interrupted` | The process died or was shut down. A partial report may exist; recover with the command documented in [Resource limits](resources.md#recovering-an-interrupted-run). | Until recovery |
| `error` | The run could not be saved or recovered. | Yes |

Where you see it: `.web.json` `state`, run API `state`.

CLI-owned runs write `running`, `completed`, `interrupted` or `error`. They never report `stopping`.

### Transitions

| From | To |
| --- | --- |
| `queued` | `running`, `stopping`, `completed`, `interrupted`, `error` |
| `running` | `stopping`, `completed`, `interrupted`, `error` |
| `stopping` | `completed`, `interrupted`, `error` |
| `interrupted` | `completed`, `error` |
| `completed` | `error` |
| `error` | `interrupted` |

An interrupted run can recover on the next server start, or on a later pass of the server's recovery sweep, to `completed` or `error`.
After the server gives up recovering a run, `giraffe report <run-dir> --html` can manually recover its retained evidence and move `error` to `interrupted`.
The API reports `error` for a completed run whose saved report is unreadable. This does not rewrite `.web.json`.
Repeated writes of the same run state are allowed.

### Error kinds

Every writer of `.web.json` `error` also sets `error_kind`, so reconciliation never matches on message text. Internal; not part of `giraffe states`.

| Kind | Written when |
| --- | --- |
| `recovery_failed` | An evidence recovery attempt failed |
| `writer_stopped` | The owning process died before a report was saved |
| `server_stopped` | The local server stopped mid-run |
| `status_unsaved` | The final status could not be saved |
| `html_export` | `report.html` failed; `report.json` is complete |
| `report_cleanup` | Cleanup after publishing failed; `report.json` is complete |
| `report_unsaved` | `report.json` failed; `summary.json` was written when the disk allowed it |
| `run_failed` | The run raised before export |
| `finalization_failed` | Server finalization raised |

Reconciliation derives state from the files on disk. A valid `report.json` clears the recovery keys `recovery_attempts` and `recovery_retry_at`, and clears `error`, `error_id` and `error_kind` for `recovery_failed`, `writer_stopped`, `server_stopped`, `status_unsaved` and `report_unsaved`, and for `html_export` once `report.html` exists. Error keys are cleared only when the row leaves `error`; an `error` row always keeps its explanation. A valid `report.json` also sets `stop_kind` and `abort_reason` from the report and outranks `summary.json` everywhere: reconciliation (and server recovery) removes a superseded `summary.json`, and a leftover one is ignored. An intact `evidence.jsonl` (its first line is a complete header or record; an empty or truncated journal is not intact) keeps the run recoverable even when `summary.json` exists; any other `error` row (for example a given-up recovery) stays `error` until recovered explicitly. Only an in-progress row (`queued`, `running`, `stopping`) with a live owner is left alone. Reconciliation and recovery never write, lock or remove anything under `.baselines`, and read run metadata files (`.web.json`, `summary.json`) only up to 1 MiB.

## Evidence recovery

Evidence recovery has one state per run directory, separate from the run lifecycle. The server's recovery sweep and every surface below use the same decision:

| State | Meaning | What to do |
| --- | --- | --- |
| `none` | Nothing needs recovery: there is no intact `evidence.jsonl` (missing, empty, or truncated before its first complete line), a valid `report.json` (or one from another schema) owns the outcome, the journal was released, or a live writer owns the run. | Read the report or summary when available. |
| `pending` | An intact, unreleased journal the server will rebuild into a report, with no failed attempt yet. A journal that cannot be read right now also reads `pending`: each failed read counts as a failed attempt. A dead writer still labeled `queued`, `running` or `stopping` reads `pending` before the sweep updates its run state. | Wait for the server's recovery sweep (it runs at start and periodically for the server's lifetime), or run `giraffe report RUN_DIR` with an export option. |
| `retrying` | As `pending`, after at least one failed attempt. | The server retries at `retry_at`; `giraffe report RUN_DIR` can also try. |
| `given_up` | An intact, unreleased journal the server will not rebuild: the maximum attempts failed, the folder is not one the server adopts (its `.web.json` `id` does not name the folder, for example a renamed or copied run), or the run is in a state recovery never starts from (for example a `completed` run whose `report.json` is corrupt). The journal stays protected from cleanup. | Run `giraffe report RUN_DIR` with an export option (no attempt limit; it never replaces an existing `report.json`, so move a corrupt one aside first, as its error says), or release the journal with `giraffe runs keep RUN_DIR --off`, then [preview and apply cleanup](resources.md#recovering-an-interrupted-run). A folder the server does not adopt cannot record a release: the release fails with an error, and `giraffe report RUN_DIR` is the manual step. |

Run detail, history, events, `/api/storage` and `giraffe runs list` include a `recovery` object:

| Field | Meaning |
| --- | --- |
| `state` | One of `none`, `pending`, `retrying`, `given_up`. |
| `attempts` | Failed automatic recovery attempts; 0 for `none`. Invalid stored counts (booleans, negative numbers, non-integers) read as 0. |
| `max_attempts` | The automatic attempt limit, 5. |
| `retry_at` | ISO-8601 UTC time of the next automatic attempt for `retrying`, else null. An invalid or out-of-range stored time reads as null, and the server retries on its next pass. |

Rules that affect what you see:

- **Competing publishers.** The server and `giraffe report` hold the run folder's report lock through recovery publication and metadata reconciliation. A second recovery uses the complete report already on disk. A run's final export can supersede a recovered report. Reconciliation then records the replacement's run ID and stop fields.
- **Report validity.** `report.json` owns the evidence when it is a valid report (or one from another schema). A missing, corrupt or truncated report does not. One that exists but cannot be read right now is unknown: it is never replaced, no attempt is counted, and recovery reads `none` until it can be read again.
- **Cleanup protection.** Cleanup removes a run that has an `evidence.jsonl` only when `report.json` owns it or that exact journal version was released. Otherwise the journal stays protected.
- **Release.** `giraffe runs keep RUN_DIR --off` and `POST /api/runs/{id}/keep` with `{"keep": false}` release the current journal version whenever `report.json` does not own it. The server then never rebuilds that journal automatically. When no release can be recorded (a folder the server does not adopt), they fail with an error (HTTP 409).
- **Journal check before saving.** The server rechecks the selected journal revision, release, and recovery state before publishing. An open evidence writer or a changed revision defers the rebuild without consuming a retry. Publication holds the journal lock until cleanup finishes. A writer starting during that commit opens the journal after cleanup. Recovery keeps journals created by older versions, whose writers can still have the file open.

Successful recovery clears `recovery_attempts` and `recovery_retry_at`, and the failed attempt's `error`, `error_id` and `error_kind` (by `error_kind` `recovery_failed`); other errors stay.

Retry attempts belong to the run, not to a journal version: appending to or replacing a released journal protects it from cleanup again and restores the earlier outcome. A run that had given up reads `given_up` with its attempts again; a run that was still retrying reads `pending` or `retrying` and the server recovers it. `giraffe report RUN_DIR` is a manual rebuild: it ignores the release and the attempt count, and never replaces an existing `report.json`.

## Stop reasons

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `cancelled by user` | Explicit user stop. | Yes |
| `server shut down` | The local server shut down, or the CLI received SIGTERM, before the run finished. | Yes |
| `run cancelled` | Stopped by a timeout or forced task cancellation rather than an explicit user stop. | Yes |
| `maximum run duration reached` | Run duration limit reached. | Yes |
| `maximum request budget reached` | Request budget reached. | Yes |
| `error threshold reached` | Error threshold reached. | Yes |
| `rate limit threshold reached` | A target returned `stop_after_errors` consecutive HTTP 429 responses on ordinary requests. | Yes |

Where you see it: `report.json` `abort_reason`.

Memory-limit and endpoint-abort reasons are free text.

Compare the fixed strings exactly; treat any other non-empty value as a stop.

### Stop causes

| Kind | Fixed text or free text | Soft? |
| --- | --- | --- |
| `user` | `cancelled by user` | No |
| `shutdown` | `server shut down` | No |
| `cancelled` | `run cancelled` | No |
| `duration` | `maximum run duration reached` | No |
| `request_budget` | `maximum request budget reached` | Yes |
| `error_threshold` | `error threshold reached` | No |
| `rate_limit` | `rate limit threshold reached` | No |
| `endpoints_unresponsive` | free text | No |
| `memory` | free text | No |

The first non-soft cause wins; a request budget is soft and can be replaced by a non-soft cause, while a soft cause never replaces an existing cause.
Polling checks a requested stop (user or shutdown, whichever came first), duration, all endpoints unresponsive, error threshold, then rate limit threshold in that order; memory sampling resolves those pending stops before latching memory, and outer cancellation latches the requested stop if there is one or cancellation otherwise.

After inference finishes, a user stop or a shutdown latches only when no cause exists: it never replaces a request budget. Requested-stop polling, forced cancellation, and the judging stop path follow the same phase rule. The duration, unresponsive-endpoint, error-threshold and rate-limit checks apply only until inference finishes, so a memory stop during judging latches `memory` even after the inference deadline.
For example, with `max_requests=1`, cancelling during judging leaves `observations.stop_cause.kind` as `request_budget` and sets `observations.judging.stop_reason` to `cancelled`. With no earlier cause, a judging-only user stop latches `user`.
See [Judging stop and vote error reasons](#judging-stop-and-vote-error-reasons) for the separate judging outcome.

`report.json` `observations.stop_cause` is the raw latched cause as `{"kind", "text", "scope"}`, or null when no cause was latched. It records the cause across inference and judging. A user or shutdown cause can have `scope: "gateway"`; other causes have null scope.
`abort_reason` is the verdict-relevant stop text: it may be null for a budget-only or optional memory stop. On `run_stopping`, it is raw cause text; on `run_finished`, it is verdict text. A recovered report's `abort_reason` is free text describing the interruption and recorded request count, not a fixed stop reason; read its `observations.stop_cause.kind` for the cause.

Every `run_stopping` and `run_finished` event includes both `abort_reason` and `stop_kind`, including explicit nulls. A web cancel acknowledgment carries the already-announced cause or null; it does not predict what the worker will latch. During inference, the runner's own `run_stopping` follows. The last `run_finished.stop_kind` is authoritative. If cancellation arrives during evidence-journal close, the runner has already emitted its final event; the later web terminal event carries the phase-correct latched cause and updated `abort_reason`, superseding that earlier event.

Top-level `stop_kind` is also present in run detail, run list rows, every events response (live feed, journal, and reset), final and interrupted CLI JSON output, and `.web.json` metadata for web, CLI, recovered, and `giraffe report` runs. Summary-only export failures carry it too. Live API surfaces expose the announced non-soft cause, or explicit null when none has been announced. Once the runner announces `run_finished`, its fields become the live cause on both web and CLI, including a soft request budget during export. CLI writes those finished fields to `.web.json` while the run is still `running`; before any announcement, initial CLI metadata can omit them. Cancel acknowledgments for active runs mirror the live fields; terminal cancel responses retain their state-only contract. Final surfaces use the latched cause, including a soft request budget. A saved report is authoritative over metadata. Journal causes bypass the bounded evidence queue; recovery uses the last complete cause line.
`giraffe describe` and GET `/api/capabilities` expose `stop_kinds`, `stop_soft_kinds`, and the fixed-text-to-kind map `stop_reason_kinds` in `states`.

## Condition lifecycle

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `waiting` | Condition has not started. | No |
| `running` | Condition is being observed. | No |
| `finished` | Condition observation finished. | Yes |

Where you see it: `observations.targets.*.conditions[].status` before aggregation.

After aggregation, the lifecycle value moves to `lifecycle_status`; the aggregate vocabulary is documented below.

Recovered condition rows use status `interrupted`.

### Transitions

| From | To |
| --- | --- |
| `waiting` | `running`, `finished` |
| `running` | `running`, `finished` |
| `finished` | `running` |

Repeated dispatch groups can restart a finished condition.

## Scale-down phase

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `baseline` | Collecting baseline samples. | No |
| `waiting_for_output` | Waiting for active long-answer output. | No |
| `armed` | Ready to accept an external removal marker. | No |
| `observing` | Observing the marked removal. | No |
| `post_removal` | Measuring after confirmed removal. | No |
| `finalizing` | Completing pending work and collecting final evidence. | No |
| `finished` | Scale-down observation finished. | Yes |

Where you see it: `.scale-down-status.json` `phase`.

### Transitions

| From | To |
| --- | --- |
| `baseline` | `waiting_for_output`, `finalizing`, `finished` |
| `waiting_for_output` | `armed`, `finalizing`, `finished` |
| `armed` | `observing`, `finalizing`, `finished` |
| `observing` | `post_removal`, `finalizing`, `finished` |
| `post_removal` | `finalizing`, `finished` |
| `finalizing` | `finished` |
| `finished` | None |

A phase write the table does not declare is still saved, and logged as a warning; the test suite fails on it.

Phases normally follow the declared order. Cleanup may skip to `finalizing`; the runner can force `finished`.

## Connection test result

| Value | Meaning |
| --- | --- |
| `connected` | A test request completed successfully. |
| `unverified` | The configured model can be tried, but model discovery could not verify it. |
| `needs_model` | A model must be selected before a test request can run. |

Where you see it: POST `/api/targets/test-connection` response `status`.

`connected` and `unverified` are usable connection results for the context-window cache gate. Errors are HTTP errors, not an additional status.

| Value | Meaning |
| --- | --- |
| `unavailable` | Context-window discovery could not obtain usable metadata. |
| `no_window` | Discovery completed without a context-window value for this model. |

Where you see it: the same response's `context_window_reason`. It is null when a context window is found.

## Token-evidence probe

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `not_probed` | No compatibility probe result has been observed. | No |
| `probing` | A probe was refused; another bounded probe may try a different set of options. | No |
| `observed` | A stream completed; inspect the field states for usable evidence. | Yes |
| `unavailable` | Probing could not complete, exhausted its attempts, or had no remaining budget. | Yes |

Where you see it: `report.json` `observations.targets.*.token_evidence.status`.

| From | To |
| --- | --- |
| `not_probed` | `probing`, `observed`, `unavailable` |
| `probing` | `probing`, `observed`, `unavailable` |
| `observed` | `observed` |
| `unavailable` | `unavailable` |

The probe scheduler stops requesting probes after an observed or unavailable result; those terminal values remain unchanged.

| Value | Meaning |
| --- | --- |
| `unverified` | No completed probe establishes support. |
| `supported` | A completed probe returned the requested token boundaries or both usage counts. |
| `partial` | A completed probe returned only one of the two usage counts. |
| `not_returned` | A completed probe omitted the requested evidence. |
| `rejected` | The endpoint named the option when it refused a probe, or it refused a probe with the option and then completed one without it. |

Where you see it: `report.json` `observations.targets.*.token_evidence.logprobs` and `.usage`.

These are target probe field states. Request-local copies in `requests[].workload.token_evidence` can additionally qualify fields as `non_streamed`, `disabled_by_request`, or `shape_unverified`.

## Restart observation

| Value | Meaning | Terminal? |
| --- | --- | --- |
| `blocked` | Restart is not ready: the hook could not run or readiness failed. `reason` explains which. | On failure |
| `hook_completed` | The configured hook succeeded; inference readiness is still being checked. | No |
| `ready` | A readiness poll and inference request succeeded. | Yes |

Where you see it: `report.json` `observations.targets.*.restart.status`.

| From | To |
| --- | --- |
| `blocked` | `hook_completed` |
| `hook_completed` | `ready`, `blocked` |
| `ready` | None |

An observation starts `blocked`. Hook failures leave it there; only a successful hook enters readiness checking. A final `blocked` result is not retried within that observation.

## Telemetry snapshot and discovery status

| Value | Meaning | Discovery? |
| --- | --- | --- |
| `available` | Recognized metric samples were returned. | Yes |
| `stale_samples` | Only stale source samples were returned. | Yes |
| `absent_families` | Metrics format was recognized but relevant families were absent. | Yes |
| `unsupported_format` | Metrics format or runtime profile was not recognized. | Yes |
| `empty_response` | The response contained no usable statistics. | Yes |
| `connection_failure` | Collection failed or timed out. | Yes |
| `run_stopped` | Collection could not start before stop or deadline. | No |
| `authentication_denied` | The runtime metrics endpoint returned HTTP 401 or 403. | Yes |
| `endpoint_absent` | The runtime metrics endpoint returned HTTP 404. | Yes |
| `response_limit` | The response exceeded the bounded body size. | Yes |

Where you see it: `report.json` `observations.targets.*.serving_telemetry.snapshots[].status`, nested `.host.status`, and `observations.targets.*.runtime_metrics_discovery.status`.

Discovery remembers runtime scrape outcomes except `run_stopped`, which returns before discovery is recorded. Host scrapes do not update runtime discovery. `available`, `stale_samples`, and `absent_families` are usable collection outcomes and do not count toward `serving_telemetry.failures`; this does not make stale or missing measurements fresh evidence. Same-origin discovery is retried only after `available` or `stale_samples`; other remembered outcomes are reused without another attempt.

## Prompt processing speed

| Value | Meaning |
| --- | --- |
| `measured` | At least one eligible request supplied a rate for the prompt length and condition. |
| `unavailable` | The run lacks eligible timing and token counts for that length and condition. |

The Prompt processing speed check records the state in
`metrics.prefill.lengths[].conditions.cold.state` and
`metrics.prefill.lengths[].conditions.cache_hit.state`. **Unique prompt** and
**Exact repeat** describe planned traffic. **Cold** and **Cache hit** require
supporting reuse counts. The condition's `excluded` counts explain gaps in
measured rates.

On vLLM, `metrics.prefill.lengths[].server_wide.state` uses the same two values
for the server-wide rate, and `server_wide.reason` explains why it is unavailable.

| Value | Meaning |
| --- | --- |
| `no_engine_timing` | The request lacks request-linked engine timing. |
| `no_engine_build` | The response lacks a well-formed, consistent llama.cpp build fingerprint. |
| `mixed_engine_builds` | Otherwise eligible rates for the condition come from different engines or llama.cpp build fingerprints. |
| `inconsistent_timing` | Timing or counts are invalid, timing and usage counts conflict, or prefill time exceeds a measured first generated token, reasoning, answer or completion time beyond the timing tolerance. |
| `partial_reuse` | Reuse exceeds 10% for a unique prompt or falls below 50% for an exact repeat. |
| `failed` | The request failed to complete successfully. |
| `cancelled` | The request was cancelled after sending. |
| `context_rejected` | The endpoint rejected the request for context length. |
| `context_truncated` | Ollama counted under 75% of the prepared input tokens, so it shortened the prompt to fit its context window. |
| `window_exceeded` | The prepared prompt plus output cap exceeds the known context window. |
| `not_sent` | The planned request was left unsent. |

## Gateway attribution state

| Value | Meaning | Check status |
| --- | --- | --- |
| `not_selected` | Attribution was not selected. | `skipped` |
| `unavailable` | The configured evidence endpoint or credentials were unavailable. | `inconclusive` |
| `unsupported` | No supported adapter or read-only spend-log interface was available. | `inconclusive` |
| `unverified` | Evidence could not establish complete attribution. | `inconclusive` |
| `verified` | Every marked request matched its identity and final token counts. | `pass` |
| `mismatch` | Marked requests had different identity or token attribution. | `fail` |

Where you see it: `report.json` `observations.targets.*.gateway_attribution.state` and the attribution check's `metrics.state`.

Every declared state maps to the check status in the table. An undeclared state is a programming error.

## Condition aggregate status

| Value | Meaning |
| --- | --- |
| `waiting` | The condition has not started. |
| `running` | The condition is active or has requests in progress. |
| `passed` | An explicit passing verdict or all completed requests establish success. |
| `failed` | An explicit failing verdict or request failures establish failure. |
| `inconclusive` | The condition completed without a supported verdict. |
| `skipped` | The condition was not evaluated or stopped before any request started. |
| `stopped` | The condition started but ended early due to a run stop. |

Where you see it: `report.json` `conditions[].status` and condition API/event `aggregate_status`. The original lifecycle value is retained as `lifecycle_status`.

| Check verdict | Aggregate status |
| --- | --- |
| `pass` | `passed` |
| `fail` | `failed` |
| `blocked`, `inconclusive` | `inconclusive` |
| `skipped` | `skipped` |

An explicit verdict takes precedence over stop-reason classification.

## Condition stop reasons

| Value | Meaning |
| --- | --- |
| `run stopped` | A user stop, a shutdown or a cancellation ended the condition. |
| `time limit reached` | The run deadline ended the condition. |
| `request budget reached` | No request budget remained. |
| `check stopped early` | Another stop cause, including memory limits or an unresponsive endpoint, ended the condition. |

Where you see it: condition rows and condition API/event `reason`.

Aggregation compares these fixed values exactly. For reason text emitted by source-hashed workloads, it also retains the case-insensitive markers `run stopped`, `time limit`, `request budget`, `cancelled`, `shut down`, and `aborted`. A stopped condition aggregates to `stopped` if any request started, or `skipped` otherwise, unless an explicit verdict or request failure takes precedence.

## Tokenizer source and calibration

Load calibration records in `observations.targets.*.load_test.calibrations[]` and
context preparation records in `observations.targets.*.context_calibration.preparations[]`
use these `tokenizer_source` values.

| Value | Meaning |
| --- | --- |
| `target_model` | Selected from the served model name. |
| `remembered_mapping` | Selected from a previously successful endpoint and model mapping. |
| `server_model_root` | Selected from server model metadata. |
| `hub_resolution` | Resolved to an exact or repository-suffix Hugging Face Hub match. |
| `builtin_fallback` | Automatic resolution or loading fell back to the built-in tokenizer. |
| `configured` | Selected from an explicit tokenizer setting, or inferred from a tokenizer setting when preparation has no recorded source. |
| `builtin` | Explicitly selected built-in tokenizer, or the default when neither a tokenizer setting nor a source is recorded. |

Use `auto` in configuration to request automatic selection. The local
calibration record's `status` is `calibrated` or `unavailable`. Its optional
`reason_code` is null or one of the following values.

| Value | Meaning |
| --- | --- |
| `tokenizer_unavailable` | Local tokenizer preparation could not complete. |
| `minimum_prompt_length` | Calibration succeeded with the minimum prompt, which exceeded the requested token target. |
| `input_sizing_unavailable` | Bounded sizing attempts could not reach an acceptable prompt length. |
| `context_window_exceeded` | The minimum context prompt plus reserved output exceeded the window. |

The `reason` field is explanatory text. The `states` keys are
`tokenizer_sources`, `tokenizer_calibration_statuses` and `tokenizer_calibration_reasons`.

## Model residency

`observations.targets.*.deployment.model_residency` has two ordered phases,
`before_preparation` and `after_preparation`. Each has its own `state`.

| Value | Meaning |
| --- | --- |
| `unknown` | Runtime inventory was unavailable, invalid, disabled, unsupported or not yet collected. |
| `resident` | The requested model appeared in a valid runtime inventory. |
| `not_resident` | A valid runtime inventory did not list the requested model. |

Both phases retain their source, collection time and scope. The reproduction
export retains these observations, and the HTML report includes them in its
deployment snapshot. See [Model residency around preparation](workloads.md#model-residency-around-preparation)
for what the inventory can establish. The `states` keys are `residency_phases`
and `residency_states`.

## Plan confidence

The plan's duration estimate uses `low`, `medium` or `high` for `confidence`.
Unknown duration components, uncertain observations or an empty estimate lead
to `low`. Otherwise, confidence is `high` when fixed duration accounts for at
least 80% of the duration midpoint and drain uncertainty accounts for at most
20%. Of the remaining estimates, those with a range wider than the midpoint
have `low` confidence and the rest have `medium` confidence. The `states` key is
`plan_confidence`.

## Judging stop and vote error reasons

When a judging summary is saved, `observations.judging.stop_reason` is null
for normal completion, `cancelled` for a stop signal or cancellation, or
`phase_deadline` when judging reaches its own time limit. Read
`observations.stop_cause` for the separately latched run stop. For example,
when the judging phase reaches its time limit after inference completes normally,
`stop_reason` is `phase_deadline` and `stop_cause` can be null.

A judge vote's `error_category` uses these values.

| Value | Meaning |
| --- | --- |
| `cancelled` | The judge request or judging phase was cancelled. |
| `phase_deadline` | The vote was unfinished when judging reached its phase deadline. |
| `not_evaluated` | An unfinished vote had no recorded judging stop reason. |
| `timeout` | The individual judge request timed out. |
| `http_error` | The judge request failed with an HTTP error response. |
| `request_failed` | The judge request otherwise failed or produced an invalid record. |
| `truncated_response` | The judge response reported a length limit. |
| `invalid_completion` | The judge response did not report a normal finish. |
| `invalid_verdict` | The judge output failed the verdict JSON contract. |
| `client_initialization` | The judge client could not initialize. |

The `states` keys are `judging_stop_reasons` and `judge_vote_error_reasons`.

A request's `score_code` uses these values. It is absent for other results.

| Value | Meaning |
| --- | --- |
| `truncated` | The reply reached the output cap before a complete answer, so it is unscored. |
| `reasoning_only` | The reply contains reasoning but no final answer, so it is unscored. |
| `repeated_text` | The reply repeated text until the output cap. It is wrong if `score` is false, otherwise unscored. |

## Reading states from a program

`giraffe describe` and GET `/api/capabilities` include a `states` block with vocabularies, transitions, stop reasons and exit codes, plus `recovery_states` and `recovery_max_attempts`.
Its `exit_codes` maps verdicts to codes and includes `cancelled`, `usage_error` and `default` keys. Stop reasons are open to free text.

Guards for tokenizer source and calibration, residency state, plan confidence,
judging stop reason and vote errors log undeclared values. In strict test mode,
they also record a violation for pytest to report during teardown.

Run detail, history, events, start and cancel responses include `terminal`.
It is true for `completed`, `interrupted` and `error`: no process is working on the run.

Run detail, history and events also include `recoverable`: true exactly when `recovery.state` is `pending` or `retrying` (see [Evidence recovery](#evidence-recovery)); such a run can still become `completed` or `error`. A valid report finishes recovery even if journal cleanup failed or a crash left the journal behind. To wait for a final state, poll until `terminal` is true and `recovery.state` is `none` or `given_up`, with your own time limit. `given_up` ends automatic recovery; manual recovery can still move the run to `interrupted` with recovery `none`.

The web metadata helper, CLI run writer, and storage metadata updater check run-state writes against the transition table above. A write the table does not declare is still saved, and logged as a warning; the test suite fails on it.

POST `/api/runs/{id}/cancel` includes `result`:

| Value | Meaning |
| --- | --- |
| `stopping` | This call requested a stop. |
| `already_stopping` | The active run was already stopping. |
| `already_finished` | The outcome is already decided. With `terminal: false`, the report is still being saved and the cancel changed nothing: wait for `terminal: true`. |
| `not_owned` | The run is in progress but this server does not own it. |

## Server admission

Server activities are `run_active`, `run_starting`, `run_stopping` and `connection_test_running`.
The first listed blocker wins. HTTP admission conflicts listed in this table carry `X-Giraffe-Error-Code`
with the blocking activity code on their 409 responses; other 409s are outside this contract, and existing status and detail text stay the same.
`recovery` is the background recovery pass, not an HTTP endpoint. It never gets a 409: while any of its blockers is present it skips the pass and keeps the run pending, and the retry loop recovers the run once the server is idle.

| Operation | Ordered blockers |
| --- | --- |
| `start_run` | `run_active`, `run_stopping`, `connection_test_running` |
| `test_connection` | `run_active`, `run_starting`, `connection_test_running` |
| `tokenizer_preview` | `run_active` |
| `compare` | `run_active` |
| `recovery` | `run_active`, `run_starting`, `run_stopping` |

Activity meanings:

- `run_active`: the server holds an active run. This includes the run API state `stopping`: after `POST /api/runs/{id}/cancel` returns `state: stopping` with `terminal: false`, every HTTP operation in the table gets 409 `run_active`, and background recovery is deferred until the server is idle.
- `run_starting`: a run start has been received and is waiting for, or holding, the start lock while it validates and prepares. It is reserved before the start waits behind cleanup or comparison, so a later connection test cannot overtake an earlier start.
- `run_stopping`: worker wind-down. The server has released the active run, so its API state is already terminal, but the previous run's worker thread is still finishing.
- `connection_test_running`: a connection test is in flight.

Test-connection and tokenizer preview are allowed during worker wind-down (`run_stopping`) because neither starts another measurement run. They are not allowed during the API `stopping` state, which is still `run_active`.
Tokenizer preview is allowed during a connection test: the UI resolves the tokenizer automatically while the user may be testing the connection, and both only read.
Test-connection is allowed during storage cleanup and saved-report comparison when no run start is waiting, because neither touches targets.

## Idle-unload command outcomes

[`idle-unload`](running.md#verify-idle-unloading) reports one verdict on stdout.

- `pass` (0) requires an unload within the configured window and any requested
  process GPU memory drop at the closing sample.
- `fail` (1) means complete evidence shows the model stayed loaded past the
  window, unloaded late or missed the requested memory drop.
- `inconclusive` (2) covers an unconfirmed initial load, an early unload,
  traffic, a changed load or missing or inconsistent evidence. A sample age
  or gap over two seconds also invalidates the observation.
- Invalid options exit 4. Interruption exits 130.

Each JSON verdict includes a command-specific `result.reason_code`.
Success reports `unloaded`. Failures report `still_resident`, `late_unload` or
`release_below_minimum`. Inconclusive reasons include `activity_changed`,
`telemetry_gap`, `process_changed` and `memory_unavailable`.

## Scale-down command outcomes

`mark-scale-down` has its own outcomes and exit codes: `accepted` exits 0, `rejected` exits 1, and `submitted_without_acknowledgment` exits 2.

Source of truth: `src/giraffe/states.py`.

## Metric availability

Performance values retain a state; unavailable values also give a cause, a reason and a next step when one applies.

| State | Meaning |
| --- | --- |
| `measured` | Recorded observations support the value. |
| `estimated` | Recorded observations support an estimate. |
| `not_measured` | No measurement was made. |
| `not_collected` | The required check, configuration or collector was absent. |
| `not_applicable` | The measure does not apply to this workload. |
| `insufficient_evidence` | Evidence is missing or too sparse. |
| `not_supported` | The endpoint cannot supply the required evidence. |
| `not_observed` | The event was not observed. |
| `no_baseline` | No baseline report is attached. |

Only `measured` and `estimated` carry a value; every other state has a null value. `states.check_metric_state` enforces this on every metric row.

| Cause | Meaning |
| --- | --- |
| `check_not_selected` | The check that supplies the measure was not selected. |
| `data_missing` | Required request or exporter fields are missing. |
| `too_few_samples` | Too few observations support the measure. |
| `not_applicable` | The workload has no such measurement. |
| `endpoint_unsupported` | The endpoint does not expose the required evidence. |
| `not_configured` | A required setting is absent. |
| `collector_unavailable` | The collector could not provide usable evidence. |
| `not_observed` | An event did not occur; this may be a healthy outcome. |
| `unknown` | No specific cause could be determined from the recorded evidence. |

## Request accounting

`REQUEST_BUDGET_EXEMPTIONS` declares `preflight` and `restart_readiness`: sent
inference traffic that does not charge the request limit.
`SETUP_PROBE_SCENARIOS` declares `readiness` and `performance_evidence_probe`:
setup records excluded from saved measurement observations. Exemption follows the
explicit `budget_exemption` argument, not its scenario name. Both declared
vocabularies are included in the `states` block from `giraffe describe` and
GET `/api/capabilities`.

`observations.request_counts` and the latched `stop_cause` are coalesced outside
the bounded evidence queue and written after record batches, at periodic sync,
and at close. Recovery uses the last complete snapshot of each: request counts
are marked `complete: false`, or `available: false` when no counts snapshot was
recorded; the stop cause retains its raw kind, text and scope.
An interrupted run's request counts are never marked `complete: true`, even when the live counters were exact; the server keeps them available but marks them `complete: false`.
Run-level KPI explanations classify the stop from the recorded `stop_cause` kind, falling back to stop text only for reports that carry none.
