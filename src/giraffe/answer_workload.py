"""Schedule the deterministic answer checks and the request-pack passes."""

from .fixtures import deterministic_options
from .models import RequestSpec, RunConfig


def answer_specs(effective: RunConfig, check_id: str, correctness_fixtures: list[RequestSpec],
                 builtin_fixtures) -> list[RequestSpec]:
    """The questions an answer check sends without a request pack, under its effective settings."""
    fixtures = builtin_fixtures(effective)[check_id]
    if check_id == "correctness":
        for spec in correctness_fixtures:
            if spec.workload.get("request_source") != "custom_fixtures":
                continue
            timeout = spec.request_timeout_seconds
            timeout_check = effective._request_timeout_check if timeout is None else None
            setting = (f"custom_fixtures ({effective.custom_fixtures}, fixture {spec.fixture_id}).request_timeout_seconds"
                       if timeout is not None else None)
            fixtures.append(spec.model_copy(update={
                "max_tokens": spec.max_tokens if spec.max_tokens is not None else effective.max_output_tokens,
                "deadline_source": "check" if timeout_check else "run",
                "timeout_check": timeout_check,
                "timeout_setting": setting,
                "request_timeout_seconds": effective.request_timeout_seconds if timeout is None else timeout,
            }))
    return [spec.model_copy(update={"options": deterministic_options(effective, spec.options)})
            for spec in fixtures]


async def run_answer_checks(run, target, client, enabled, correctness_fixtures: list[RequestSpec],
                            *, resolve_check, builtin_fixtures) -> None:
    config = run.config
    for check_id in ("correctness", "json"):
        if check_id not in enabled:
            continue
        effective = resolve_check(config, check_id)
        if check_id == "correctness" and run.pack_specs:
            await run.group(target, client, run.pack_specs, "pack_control",
                            count=len(run.pack_specs), checks=[check_id])
            if "load" not in enabled:
                await run.group(target, client, run.pack_specs, "pack_loaded",
                                count=max(len(run.pack_specs), effective.concurrency),
                                concurrency=effective.concurrency, checks=[check_id])
        else:
            specs = answer_specs(effective, check_id, correctness_fixtures, builtin_fixtures)
            await run.group(target, client, specs, f"{check_id}_c{effective.concurrency}",
                            count=max(effective.samples, len(specs)),
                            concurrency=effective.concurrency, checks=[check_id])
        run.finish_checks(target.name, {check_id})
