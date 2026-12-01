# Giraffe 0.1.0a3

## Upgrading from alpha 2

- Keep alpha 2 available to inspect its saved runs. It wrote report schema 4. Alpha 3 reads schema 6. Rerun the workload with alpha 3 and save a fresh baseline before measuring a deployment change. Baseline matching now uses explicit workload versions.
- Use configuration version 2. Replace legacy check IDs such as `capacity`, `concurrency`, and `arrivals` with `load`, and move their settings under `load_test`. Check the result with `giraffe validate --config giraffe.yaml`. [Load test guide](workloads.md)
- Update integrations that read terminal output, Markdown summaries, or request counts. Terminal and Markdown sections changed. In the JSON report, `observations.request_counts` replaces `observations.request_budget_used`. Use `budget_counted` for the request limit and `sent` for requests handed to the transport.

## What changed

- Every run saves a standalone `report.html` with the completed run view from the UI. Open it to inspect checks, requests, performance, and comparisons. Use `--no-html` to skip that export.
- The terminal and CI summaries lead with the main finding. They explain unavailable measurements, and JUnit records a failure when a baseline regression is the only failing result.
- Response timing separates client connection wait from response latency. Repeated request timeouts trigger a warning during the run.
- Baseline comparisons report which measurements can be compared and give reasons for exclusions. Run APIs also expose the recovery state for interrupted runs.
