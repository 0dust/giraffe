"""Planned skin cells follow the executor's first-use order, not catalogue order."""

import pytest

from giraffe.conditions import planned_conditions
from giraffe import runner
from tests.test_runner import FakeClient, config


@pytest.mark.asyncio
async def test_mixed_plan_follows_executed_conditions_without_reordering_the_run(monkeypatch):
    monkeypatch.setattr(runner, 'LLMClient', FakeClient)
    monkeypatch.setattr(FakeClient, 'delay', .001)
    monkeypatch.setattr(FakeClient, 'scenarios', [])
    monkeypatch.setattr(FakeClient, 'closed', [])
    settings = config(checks=['generation', 'cancellation', 'recovery', 'prefix', 'sessions', 'consistency'],
        max_requests=500, context_limit=2048, sustained_seconds=.01,
        prefix={'prefix_chars':32, 'repeats':2, 'history_turns':2},
        sessions={'sessions':1, 'concurrency':1, 'modes':['fixed'], 'delay_seconds':0},
        consistency={'levels':[1,2], 'shapes':['short'], 'prompts_per_shape':2, 'repetitions':2},
        test_options={'cancellation':{'cleanup_seconds':.001, 'deadline_probe_ms':1}})
    plan = [row['condition_id'] for row in planned_conditions(settings)]
    result = await runner.run_suite(settings)
    observed = list(dict.fromkeys(record.condition_id for record in result.requests if record.condition_id in plan))
    assert len(observed) >= 12  # The fixture must actually exercise the mixed phases.
    assert observed == [identifier for identifier in plan if identifier in observed]


def test_prefill_load_sessions_and_consistency_plans_follow_workload_execution_order():
    settings = config(checks=['prefix', 'prefill', 'load', 'sessions', 'consistency'],
        prefill={'input_tokens': [1024]},
        prefix={'prefix_chars':32, 'repeats':2, 'history_turns':2},
        sessions={'sessions':1, 'concurrency':1, 'modes':['fixed']},
        consistency={'levels':[1], 'shapes':['short'], 'prompts_per_shape':2, 'repetitions':2})
    rows = planned_conditions(settings)
    checks = list(dict.fromkeys(row['check_id'] for row in rows))
    assert checks == ['prefix', 'prefill', 'load', 'sessions', 'consistency']
    prefill = {row['condition_id']: row['condition']['label'] for row in rows if row['check_id'] == 'prefill'}
    assert prefill['prefill_cold_1024'] == 'Unique prompt · 1,024 tokens'
    assert prefill['prefill_cache_hit_1024'] == 'Exact repeat · 1,024 tokens'


def test_tool_plan_puts_conversations_then_all_contracts_before_forced_diagnostics():
    from tests.test_tool_contract import fixture
    from tests.test_tool_conversations import fixture as conversation

    settings = config(checks=['tools'], forced_tool_diagnostic=True,
        tool_checks={'fixtures':[fixture(fixture_id='first'), fixture(fixture_id='second')],
                     'conversations':[conversation()], 'modes':['complete','stream']})
    assert [row['condition_id'] for row in planned_conditions(settings)] == [
        'tools_weather-result_complete', 'tools_weather-result_stream',
        'tools_first_auto_complete', 'tools_first_auto_stream',
        'tools_second_auto_complete', 'tools_second_auto_stream',
        'tools_first_forced_complete', 'tools_first_forced_stream',
        'tools_second_forced_complete', 'tools_second_forced_stream',
    ]


@pytest.mark.parametrize('overlap_models', [False, True])
def test_every_target_finishes_each_shared_and_deferred_gateway_phase(monkeypatch, overlap_models):
    import asyncio

    from giraffe.models import GatewayAccess, RunConfig
    from tests.test_gateway_attribution import config as attribution_config
    from tests.test_gateway_policy import configuration as policy_config
    from tests.virtual_clock import run_virtual

    base = attribution_config()
    policy_settings = policy_config()
    target = base.targets[0]
    target.test_identities.update(policy_settings.targets[0].test_identities)
    settings = RunConfig(
        targets=[target, target.model_copy(update={"name": "other"})],
        checks=["correctness", "gateway_access", "gateway_policy", "gateway_attribution"],
        gateway_access=GatewayAccess(profile="litellm", cases=[
            {"name": "allow", "identity": "alice", "expected": "allow"},
            {"name": "deny", "identity": "bob", "expected": "deny"},
        ]),
        gateway_policy=policy_settings.gateway_policy,
        gateway_attribution=base.gateway_attribution,
        overlap_models=overlap_models,
        max_duration_seconds=5,
    )
    completed = {phase: set() for phase in ("shared", "access", "policy", "attribution")}
    names = {target.name for target in settings.targets}

    async def complete(phase, target, previous=None):
        if previous:
            assert completed[previous] == names
        if target.name == "other":
            await asyncio.sleep(.01)
        completed[phase].add(target.name)

    async def shared(run, target, fixtures, **deferred):
        assert deferred == dict(defer_access=True, defer_policy=True, defer_attribution=True)
        await complete("shared", target)

    async def access(run, target):
        await complete("access", target, "shared")

    async def policy(run, target):
        await complete("policy", target, "access")

    async def attribution(run, target, *, deferred):
        assert deferred is True
        await complete("attribution", target, "policy")

    monkeypatch.setattr(runner, "_target", shared)
    monkeypatch.setattr(runner, "_deferred_access", access)
    monkeypatch.setattr(runner, "_deferred_policy", policy)
    monkeypatch.setattr(runner, "_deferred_attribution", attribution)
    run_virtual(monkeypatch, runner.run_suite(settings))
    assert completed == dict.fromkeys(completed, names)
