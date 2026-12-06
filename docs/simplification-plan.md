# Giraffe simplification plan (origin/main da770d6a, 2026-12-07)

## Baseline (measured on origin/main)

| Metric | Now | Target (2-4x) |
|---|---|---|
| src Python LOC | 47,824 (88 modules) | 12-20k |
| static JS+CSS | 5,634 | 2-2.5k |
| branches (if/for/try/match/boolop/comprehension) | 16,886 | 4-7k |
| functions / classes | 1,933 / 214 | n/a |
| pyright strict errors | 30,434 | 0 (ratchet) |
| ruff C901 / PLR0912 / PLR0915 / PLR0913 | 192 / 121 / 90 / 80 | 0 |
| tests LOC | 127,452 (409 files) | ~30k |

Hot spots: runner.py 3,840 (`_Run` ~1,275, `_checks` ~580 with 67 `check_id ==` branches), reporting.py 3,728 (~3,000 of it baseline comparison), web.py 3,439, app.js 3,716, models.py 2,820 (~138 `| None = None` fields), storage.py 1,979.

## Abstractions questioned

| Current abstraction | Verdict | Replacement |
|---|---|---|
| Check behaviour spread over models `CHECK_OPTION_FIELDS`/`CHECK_LIMIT_FIELDS` dicts, planning.py, `_target`, `_checks`, `_verdict_summary`, capabilities.py, app.js `check.id===` x41 | Accidental | `CheckConfig` discriminated union (`kind` tag). One module per check: `plan(cfg) -> list[RequestSpec]` (pure) and `judge(cfg, records) -> Verdict`. |
| planning.py (1,780): second model of every check's request count/timeouts | Accidental | `len()`/`sum()` over the same `plan()` that executes. Delete module. |
| 7 request senders (load_test x2, multi_user x2, scale_down, traffic, `_Run.request`) + 4 window executors | Accidental | One `send(spec) -> RequestRecord`, two schedulers: closed-loop (concurrency N) and open-loop (arrival times). Load / multi-user / traffic become scheduler configs + judges. |
| ~8 percentile/aggregate paths (stats, latency x2, telemetry, performance, multi_user_metrics, session_metrics, gateway_policy) | Accidental | One `stats.py`: `summarize(values) -> Distribution`. |
| `RequestRecord` bag (status string + optional fields + 14 PrivateAttrs) | Accidental | `Completed \| Failed \| TimedOut \| Cancelled \| NotSent` union. Runtime-only state leaves the persisted model. |
| `CheckResult.status` string + optional remediation/metrics dicts | Accidental | `Verdict = Pass \| Fail \| Inconclusive \| Skipped \| Blocked`, each variant carries its own typed data. |
| Explanation text inferred after the fact (availability.py, summary_model, summary_text, terminal_summary, `_comparison_reason*`) | Accidental (issue #260) | `Reason` typed union recorded at the source; one `render(reason) -> str`. |
| 9 representations of a run result (RunReport with `dict[str, Any]` bags, report.json chunkers x3, evidence.jsonl, metadata/ReportFacts, performance dict, summary model, comparison_summary, HTML/CI/export payloads) | Accidental | One frozen `RunResult`. Derived numbers computed on read. Terminal / HTML / CI / export / web wire are thin views. |
| Baseline comparison (~3,000 LOC of string reason codes) | Feature essential, form accidental | `Fingerprint` = frozen subset of config; comparable iff equal, else show differing fields. Generic diff over a typed metric table. ~400 LOC. |
| states.py (577): `Final` string constants + transition tables | Accidental | `Literal` / `StrEnum` on the models; exhaustiveness from pyright `reportMatchNotExhaustive`. Delete module. |
| storage.py: flock + heartbeat + PID identity (Darwin ctypes) + revision cache + recovery selection + ownership + reconciliation | Mostly accidental | Run dir = append-only `evidence.jsonl` + `report.json` written by temp+rename at end + one flock for liveness. Finished iff report.json exists; crashed run = replay JSONL. ~250 LOC. |
| Same setting re-declared in up to 8 places (cli_parser, invocation allowlist, handoff, configuration_errors labels, app.js x4, planning field map) | Accidental | Pydantic `Field(description=, ge=, le=)` is the only declaration. UI renders from `model_json_schema()`. CLI: config file + `--set`. |
| web.py: `create_app` closure, `_ReportCache`, 7 lock sites, re-derived run state from event files, run-metadata duplicate of cli.py | Mostly accidental | Thin FastAPI over the same library calls; state read from run dir; one active run worker + SSE. |
| app.js hand-built template strings, per-check branches | Accidental | Form rendered from JSON schema + check registry; result views render `RunResult`. |
| `_windows_files.py`, per-OS RAM probes | Windows stays | One small cross-platform lock helper; per-OS probes kept minimal. |

## Typing and lint rules (AI-code guardrails)

Ratchet, not big-bang: CI records counts per rule; a PR may only lower them. New modules must be at zero from the first commit.

ruff (`[tool.ruff.lint]`):
- `select = ["E","W","F","I","B","UP","SIM","RET","ARG","ANN","FBT","BLE","TRY","PL","C90","ERA","T20","PIE","PERF","TC","RUF","S110","TID"]`
- `mccabe.max-complexity = 8`; `pylint.max-branches = 8`, `max-returns = 4`, `max-statements = 40`, `max-args = 4`, `max-nested-blocks = 3`
- `ANN401` on (no `Any`); `TID251` bans `typing.Any`, `typing.cast`, `builtins.getattr`/`hasattr` with literal names via custom check below.

pyright (`typeCheckingMode = "strict"`) plus: `reportMatchNotExhaustive`, `reportUnnecessaryIsInstance`, `reportUnnecessaryComparison`, `reportUnreachable`, `reportImplicitOverride`, `reportPrivateUsage` all `error`.

Custom checks (one ~100-line script in CI; rules with no ruff/pyright equivalent):
1. File ≤ 400 lines; function ≤ 60 lines.
2. No `dict[str, Any]` / `dict[str, object]` in model fields.
3. ≤ 3 optional (`X | None`) fields per model, otherwise split into a union.
4. No string-literal `getattr`/`hasattr`; no `isinstance` chains of length ≥ 3 (use `match` on a union).
5. No `Final` string constants used as enums (use `Literal`/`StrEnum`).
6. No module-level mutation of registries at import time.

## Decisions (user, 2026-12-07)

1. Keep all features. Target is restructure only (~2.3-2.8x).
2. CLI = `giraffe run config.yaml --set dotted.path=value` plus a few common flags (url, model, checks). No per-setting flag code. UI form renders from the same pydantic schema. Parity holds.
3. Rewrite starts now. Open PRs re-apply onto the new structure afterwards.
4. Windows stays supported: one small cross-platform lock helper replaces `_windows_files.py` + storage PID/heartbeat code.

## Sequence (each step one PR, green, net negative LOC, ratchet lowered)

1. Lint ratchet in CI (config + custom script + baseline counts). Small.
2. Core types: `Verdict`, `RequestRecord` union, `Reason` union; delete states.py.
3. `CheckConfig` union + per-check `plan`/`judge`; delete planning.py, `_checks` ladder, `CHECK_*_FIELDS`.
4. One `send` + two schedulers; fold load_test, multi_user, traffic, scale_down senders.
5. One `RunResult` + thin views + `Fingerprint` comparison; collapse reporting/performance/availability/summary_*.
6. Storage collapse (JSONL + atomic report + flock).
7. Surfaces: schema-driven UI form, thin web.py, CLI per decision 2.
8. Tests: keep boundary tests (CLI, HTTP, fake-server end-to-end); delete tests of deleted internals; per-check `judge` unit tests.

Estimate (all features kept): ~53k → ~19-23k LOC (2.3-2.8x).

Old saved runs, baselines and report files stop loading after steps 2, 5 and 6 (alpha, no back-compat; clear error).

Biggest risk: undocumented special cases (pack correctness overriding `min_samples`, context calibration "unavailable", rate-limit separation for serving). Each step keeps the existing end-to-end tests for its checks green before deleting internals tests.
