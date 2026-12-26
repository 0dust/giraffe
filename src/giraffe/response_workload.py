"""Materialize and run one resolved shared response batch."""

from .fixtures import generation_fixtures, short_fixtures
from .models import RequestSpec, RunConfig
from .response_plan import ResponseBatch


def response_specs(config: RunConfig, batch: ResponseBatch) -> list[RequestSpec]:
    resolved = config.model_copy(update={
        "max_output_tokens": batch.max_output_tokens,
        "request_timeout_seconds": batch.request_timeout_seconds,
    })
    build = short_fixtures if batch.fixture_key == "short" else generation_fixtures
    return [spec.model_copy(update={"deadline_source": "check" if batch.timeout_check else "run",
                                    "timeout_check": batch.timeout_check})
            for spec in build(resolved)]


async def execute_batch(run, target, client, batch: ResponseBatch) -> None:
    checks = ["generation"] if batch.scenario == "generation" else ()
    await run.group(target, client, response_specs(run.config, batch), batch.scenario, count=batch.count, checks=checks)
