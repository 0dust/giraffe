"""Pin generated request plans, independently of module source formatting."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from giraffe import concurrent_load, load_test, logprob_workload, multi_user, prefill, runner, workloads
from giraffe.deployment import fixture_hash
from giraffe.fixtures import builtin_fixtures
from giraffe.models import SHAPES, LoadTestSettings, MultiUser, RunConfig, ScaleDownConfig
from giraffe.scale_down import resolve_fixtures
from giraffe.workload_versions import WORKLOAD_VERSIONS


NONCE = "0" * 32
PINNED = {
    "knee": (8, "72ab4832169b652eda5a14c3faa93fefb94f4412e6ca36efbd09ad5a9243e52e"),
    "prefix": (1, "721d473c4755c1ffd6c23b4fd4606805923e034c79b5452f6108b1a6072d025a"),
    "prefill": (2, "f9f81bce5bd72a2ce2bf1a49e69f2a5b8aa3e42408250efa8db3285142fc9a69"),
    "consistency": (1, "e370b46d376d786cb54035d025c6400a8c701f66431d352ba5f1602c98e0856f"),
    "tools": (1, "a6cea9e42a2277e0ed896442835f247ffe991b0c0e73cf5c2bdc59cf0ff7001d"),
    "fixed_sessions": (1, "84e2056aa1e6fb8068c2848480478dfdc4e39f41e1e66512d2d37a4a02815b1d"),
    "session_plan": (1, "9d8e586754a51e7257d31ebe033b5f90f505b00719a127e249f587f74bc56c68"),
    "multi_user": (1, "6346d9c3563f03fa6e5b985eda335be879b1793a2c23f9a21489a800237209bc"),
    "scale_down": (1, "3403a497536a5c37c6a28f46c7ec3a6e09c71b20ee11bec196c93e5497041541"),
    "load_test": (1, "54312335e85492c74373b7ce05a06566db78a30316b4ecba872e6f082dfe30f3"),
    "logprob": (1, "20a0ab8ec361396ff16a7380f0eb7bf218d9a979c69ea3b8e7297346ec2c6f35"),
}
# No pure request builder exists for these workloads: their RequestSpecs are
# constructed inside asynchronous execution, with run/response/credential state.
VERSION_ONLY = {"cancellation": 1, "gateway_access": 1, "gateway_policy": 1, "tool_conversations": 1}


def _config(**settings):
    return RunConfig(targets=[{"name": "service", "url": "http://localhost:8000/v1", "model": "test"}],
                     **settings)


def _requests(specs):
    # Scoring expectations, IDs and reporting metadata never reach the server.
    fields = {"messages", "max_tokens", "stream", "options", "cancel_after_ms",
              "cancel_after_chunks", "request_timeout_seconds", "identity",
              "requested_input_tokens", "requested_output_tokens"}
    return [spec.model_dump(mode="json", include=fields) for spec in specs]


def _prefix():
    config = runner._check_config(_config(checks=["prefix"]), "prefix")
    return _requests(list(workloads.prefix_requests(config, nonce=lambda: NONCE)))


def _prefill():
    config = runner._check_config(_config(checks=["prefill"], prefill={"input_tokens": [1024, 4096]}), "prefill")
    return _requests(
        request
        for length, filler in ((1024, 3800), (4096, 16000))
        for request in prefill.length_requests(
            config, length,
            [prefill.prompt_messages(filler, f"{index:032d}") for index in range(config.prefill.cold_repeats)],
            [length] * config.prefill.cold_repeats, tokenizer="test", token_count_scope="chat_template",
        )
    )


def _consistency():
    config = runner._check_config(_config(
        checks=["consistency"],
        consistency={"prompts_per_shape": len(workloads.COPY_PASSAGES) + 1,
                     "shapes": ["short", "long"]},
    ), "consistency")
    return [_requests([spec]) for _, _, spec in list(workloads.consistency_requests(config))]


def _tools():
    config = runner._check_config(_config(checks=["tools"], forced_tool_diagnostic=True), "tools")
    return _requests([
        workloads.tool_request(config, fixture, mode, forced=forced)
        for forced in (False, True)
        for fixture in workloads.resolved_tool_fixtures(config)
        for mode in workloads.resolved_tool_modes(config)
    ])


def _fixed_sessions():
    config = runner._check_config(_config(checks=["sessions"]), "sessions")
    return _requests(request for mode in config.sessions.modes
                     for index in range(config.sessions.sessions)
                     for request in workloads.fixed_session_requests(config, config.sessions, mode, index))


def _load_guard_cases():
    settings = LoadTestSettings()
    return settings, load_test.test_points(settings)


def _load_test():
    settings, points = _load_guard_cases()
    config = _config(checks=["load"])
    calibration = {(size, variant): {"filler_chars": 400}
                   for size in ("short", "medium", "long") for variant in ("short_answer", "long_output")}
    return {
        "arrivals": [{"schedule": load_test.planned_arrivals(settings, point)}
                     for point in points],
        "requests": [_requests([load_test.build_spec(SimpleNamespace(config=config), settings,
                                                    point, shape, calibration, nonce=NONCE)])
                     for point in points for shape in load_test.point_shapes(settings, point)],
    }


def _multi_user_cases():
    settings = MultiUser()
    config = _config()
    load_settings = LoadTestSettings(profile=settings.profile,
                                     request_timeout_seconds=config.request_timeout_seconds)
    calibration = {(size, "short_answer" if output == "short" else "long_output"): {"filler_chars": 400}
                   for size, output in (shape.split("_") for shape in SHAPES)}
    for shape in SHAPES:
        for level in settings.levels:
            point = {"id": f"multi_user_{level}_measurement", "type": "combinations", "workload": "combinations",
                     "pattern": "concurrent", "level": level, "rate": None, "bursts": False, "source": "primary"}
            yield config, load_settings, point, shape, calibration


def _multi_user_plan_settings():
    return [
        MultiUser(),
        MultiUser(
            scenarios=["repeated_requests", "arrivals", "recovery", "noisy_neighbors", "cancellation"],
            levels=[2, 5], shapes=list(SHAPES), warmup_seconds=1, duration_seconds=3,
            think_time_seconds={"values": [0, .25], "weights": [1, 1]},
            arrivals={"requests_per_second": 2, "activations": {"user-02": .5},
                      "bursts": [{"user_id": "user-01", "at_seconds": 1, "requests": 3,
                                  "spacing_seconds": .25},
                                 {"user_id": "user-02", "at_seconds": 1, "requests": 2}]},
            noisy_neighbors={"heavy_profiles": ["long_short", "short_long", "long_long"]},
        ),
        MultiUser(scenarios=["noisy_neighbors"], levels=[2],
                  noisy_neighbors={"heavy_user_ids": ["user-02"]}),
        MultiUser(conversations={}),
        MultiUser(conversations={"profile": "performance", "modes": ["live"], "workloads": [
            {"name": "chat", "turns": ["First", "Next"], "weight": 1},
            {"name": "summary", "turns": ["Read", "Summarize"], "weight": 2},
        ]}),
    ]


def _multi_user_window_plan(window):
    # Only execution inputs: omit placeholder timing, counters and accounting.
    fields = {"id", "scenario", "population", "phase", "planned_duration_seconds", "role",
              "requests_per_second", "control_window_id", "sustained_window_id", "control_work_count",
              "work_sequence_start", "trigger", "heavy_profile", "heavy_user_ids", "selected_user_id"}
    user_fields = {"user_id", "profile", "conversation_workload", "think_time_plan", "cohort", "activation_seconds"}
    offer_fields = {"index", "user_id", "profile", "cohort", "offset_seconds", "origin", "burst_index"}
    return {**{key: value for key, value in window.items() if key in fields},
            "users": [{key: value for key, value in user.items() if key in user_fields}
                      for user in window["users"]],
            **({"offers": [{key: value for key, value in offer.items() if key in offer_fields}
                           for offer in window["offers"]]} if "offers" in window else {})}


def _multi_user_plan(settings):
    # execute() consumes these exact windows, with include_offers=True by default.
    observation = multi_user._planned_observation(settings)
    return {"population": observation["population"],
            "windows": [_multi_user_window_plan(window) for window in observation["windows"]]}


def _multi_user():
    return {"plans": [_multi_user_plan(settings) for settings in _multi_user_plan_settings()],
            "requests": _requests(load_test.build_spec(SimpleNamespace(config=config), settings, point, shape,
                                                       calibration, nonce=NONCE)
                                  for config, settings, point, shape, calibration in _multi_user_cases())}


async def _session_plan():
    from tests.test_workload_builder_dispatch import sampled_guard_requests

    plans, requests = await sampled_guard_requests()
    from giraffe.session_sampling import session_plan
    from giraffe.models import Sessions

    fixed = Sessions(sampling={"think_time_seconds": {"values": [0, .25], "weights": [1, 1]}})
    return {"sampled_schedule": [plan["turns"] for plan in plans],
            "fixed_schedule": [plan["turns"] for plan in session_plan(fixed)],
            "requests": _requests(requests)}


def _scale_down():
    return _requests(resolve_fixtures(ScaleDownConfig(target="service"), builtin_fixtures(_config())))


def _logprob():
    config = runner._check_config(_config(checks=["consistency"], consistency={"logprobs": {}}), "consistency")
    templates = logprob_workload.logprob_fixtures(config, builtin_fixtures(config))
    return _requests(request for shape in config.consistency.shapes
                     for level in dict.fromkeys([1, *config.consistency.levels])
                     for phase, rounds in (("priming", config.consistency.logprobs.priming_rounds),
                                           ("measured", config.consistency.repetitions))
                     for repeat in range(rounds)
                     for request in logprob_workload.logprob_requests(config, templates, shape, level, phase, repeat))


def _knee():
    from giraffe.knee import requests, window_orders, window_size
    from giraffe.knee_search import choose, confirmation_level

    config = _config(checks=["knee"])
    specs = requests(config, [])
    rates, plan = {}, []
    while (level := choose(rates, config.knee_cap)[0]) is not None:
        sizes = []
        previous = 0
        while (count := window_size(config, level, len(specs), previous=previous)) is not None:
            assert count > previous
            sizes.append(count)
            previous = count
        plan.append((level, sizes))
        rates[level] = min(level, 5)
    # Include the confirmation traffic after the initial crossing.
    estimate = choose(rates, config.knee_cap)[1]
    points = [{"concurrency": level} for level in rates]
    sizes_by_level = dict(plan)
    while (level := confirmation_level(points, estimate)) is not None:
        points.append({"concurrency": level})
        plan.append((level, sizes_by_level[level][1]))
    return [_requests(order) for order in window_orders(specs)], plan


BUILDERS = {"knee": _knee, "prefix": _prefix, "prefill": _prefill, "consistency": _consistency, "tools": _tools,
            "fixed_sessions": _fixed_sessions, "session_plan": _session_plan, "multi_user": _multi_user,
            "scale_down": _scale_down, "load_test": _load_test, "logprob": _logprob}


async def _digest(name):
    import inspect

    value = BUILDERS[name]()
    if inspect.isawaitable(value):
        value = await value
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _failure(name):
    return (f"The {name} workload's generated requests changed. If a server would see different requests, "
            f"bump WORKLOAD_VERSIONS['{name}'] in src/giraffe/workload_versions.py, then update PINNED here. "
            "If they did not change, the digest inputs are too broad.")


@pytest.mark.parametrize("name", PINNED)
async def test_generated_requests_match_workload_version(name, local_tokenizer):
    digest = await _digest(name)
    assert WORKLOAD_VERSIONS[name] == PINNED[name][0], _failure(name)
    assert digest == PINNED[name][1], _failure(name)


@pytest.mark.parametrize("name", VERSION_ONLY)
def test_workload_without_pure_request_builder_has_explicit_version(name):
    assert WORKLOAD_VERSIONS[name] == VERSION_ONLY[name], _failure(name)


def test_all_workloads_have_guards():
    assert set(WORKLOAD_VERSIONS) == set(PINNED) | set(VERSION_ONLY)


def test_module_comments_do_not_affect_workload_fingerprint(monkeypatch):
    from giraffe.runner import build_workload_identity

    config = _config(checks=["load"])
    identity, shared = build_workload_identity(config)
    before = fixture_hash(identity)

    def no_module_bytes(*args, **kwargs):
        raise AssertionError("Workload identity must not read module source bytes")

    monkeypatch.setattr(Path, "read_bytes", no_module_bytes)
    after_identity, after_shared = build_workload_identity(config)
    assert fixture_hash(after_identity) == before
    assert after_shared == shared


@pytest.mark.parametrize(("checks", "settings", "names"), [
    (["serving"], {}, set()),
    (["cancellation"], {}, {"cancellation"}),
    (["recovery"], {}, set()),
    (["load"], {}, {"load_test"}),
    (["prefill"], {}, {"prefill"}),
    (["multi_user"], {}, {"multi_user"}),
    (["sessions"], {}, {"fixed_sessions"}),
    (["sessions"], {"sessions": {"sampling": {}}}, {"fixed_sessions", "session_plan"}),
    (["consistency"], {}, {"consistency"}),
    (["consistency"], {"consistency": {"logprobs": {}}}, {"logprob"}),
    (["gateway_access"], {}, {"gateway_access"}),
    (["gateway_access"], {"gateway_access": {}}, {"gateway_access"}),
    (["tools"], {}, {"tools"}),
    (["gateway_policy"], {}, {"gateway_policy"}),
    (["scale_down"], {"scale_down": {"target": "service"}}, {"scale_down"}),
])
def test_identity_versions_follow_selected_workloads(checks, settings, names):
    from giraffe.runner import build_workload_identity

    identity, _ = build_workload_identity(_config(checks=checks, **settings))
    assert identity["workload_versions"] == {name: WORKLOAD_VERSIONS[name] for name in names}
    if "multi_user" in checks:
        assert identity["multi_user_window_policy"] == "completed-output-v1"


def test_unselected_settings_do_not_add_workload_versions():
    from giraffe.runner import build_workload_identity

    config = _config(checks=["serving"], sessions={"sampling": {}}, multi_user={},
                     consistency={"logprobs": {}}, gateway_access={})
    identity, _ = build_workload_identity(config)
    assert identity["workload_versions"] == {}


def test_tool_conversation_version_requires_configured_conversations():
    from giraffe.models import ToolChecks, ToolConversationFixture
    from giraffe.runner import build_workload_identity
    from giraffe.tool_checks import default_tool_fixture

    default = default_tool_fixture()
    fixture = ToolConversationFixture(
        fixture_id="weather-conversation", messages=default.messages, tools=default.tools,
        steps=[{"expected_calls": [{"name": "get_weather", "arguments": {"city": "Delhi"},
                                     "result": {"observation_id": "{{observation_id}}"}}]}],
        final_content=[{"mode": "contains", "value": "{{observation_id}}"}],
    )
    config = _config(checks=["tools"], tool_checks=ToolChecks(conversations=[fixture]))
    identity, _ = build_workload_identity(config)
    assert identity["workload_versions"] == {"tool_conversations": WORKLOAD_VERSIONS["tool_conversations"]}
    assert identity["resolved_tool_checks"]["conversations"] == [fixture.model_dump(mode="json")]


@pytest.mark.parametrize("shared_checks", [["serving"], ["load"]])
def test_shared_identity_removes_gateway_versions_and_filters_selected_builders(shared_checks, monkeypatch):
    from giraffe.runner import build_workload_identity

    base, _ = build_workload_identity(_config(checks=shared_checks))
    config = _config(checks=[*shared_checks, "gateway_access"], gateway_access={})
    full, shared = build_workload_identity(config)
    assert "generator" not in full["workload_versions"]
    assert shared["shared_workload_fixture_sha256"] == fixture_hash(base)
    monkeypatch.setitem(WORKLOAD_VERSIONS, "gateway_access", 2)
    changed, changed_shared = build_workload_identity(config)
    assert fixture_hash(changed) != fixture_hash(full)
    assert changed_shared == shared
    monkeypatch.setitem(WORKLOAD_VERSIONS, "prefix", 2)
    generator_changed, generator_shared = build_workload_identity(config)
    assert fixture_hash(generator_changed) == fixture_hash(changed)
    assert generator_shared == changed_shared


def test_workload_version_bump_changes_selected_identity(monkeypatch):
    from giraffe.runner import build_workload_identity

    config = _config(checks=["load"])
    before, _ = build_workload_identity(config)
    monkeypatch.setitem(WORKLOAD_VERSIONS, "load_test", 2)
    after, _ = build_workload_identity(config)
    assert fixture_hash(before) != fixture_hash(after)


def test_cancellation_identity_tracks_eligible_target_and_ignores_dormant_evidence_settings():
    from giraffe.runner import build_workload_identity

    def identity(local, options):
        targets = [
            {"name": name, "url": f"http://{'localhost' if name == local else 'gpu-box'}:30000",
             "model": "test", "metrics_profile": "sglang"}
            for name in ("first", "second")
        ]
        config = RunConfig(checks=["cancellation"], targets=targets,
                           test_options={"cancellation": options})
        return build_workload_identity(config)[0]

    trace = {"trace_file": "/server/traces.jsonl"}
    eligible = identity("first", trace)
    swapped = identity("second", trace)
    assert eligible["server_stop_targets"] == {"first": "sglang"}
    assert swapped["server_stop_targets"] == {"second": "sglang"}
    assert fixture_hash(eligible) != fixture_hash(swapped)
    assert identity(None, trace) == identity(None, {})
    assert identity("first", trace | {"server_log": "/unused.log"}) == eligible


def test_gateway_settings_preserve_shared_comparability_but_selected_builder_version_does_not(monkeypatch):
    from giraffe.reporting import _settings_reasons
    from giraffe.runner import build_workload_identity
    from tests.test_reporting import make_report

    def report(profile):
        config = _config(checks=["serving", "prefix", "gateway_access"],
                         gateway_access={"profile": profile})
        result = make_report()
        result.manifest["config"] = config.model_dump(mode="json")
        identity, shared = build_workload_identity(config)
        result.manifest["fixture_pack"].update(workload_fixture_sha256=fixture_hash(identity), **shared)
        return result

    baseline = report("litellm")
    current = report("other-gateway")
    reason = "Fixture pack identity differs."
    assert reason not in _settings_reasons(current, baseline)
    assert reason not in _settings_reasons(baseline, current)

    monkeypatch.setitem(WORKLOAD_VERSIONS, "prefix", 2)
    changed = report("other-gateway")
    assert reason in _settings_reasons(changed, baseline)
    assert reason in _settings_reasons(baseline, changed)


def test_fixed_session_guard_covers_prompt_changes(monkeypatch):
    before = hashlib.sha256(json.dumps(_fixed_sessions(), sort_keys=True).encode()).hexdigest()
    original = workloads.session_prompt
    monkeypatch.setattr(workloads, "session_prompt",
                        lambda *args: original(*args).replace("bakery name", "bakery code"))
    after = hashlib.sha256(json.dumps(_fixed_sessions(), sort_keys=True).encode()).hexdigest()
    assert before != after


@pytest.mark.parametrize("checks", [["load"], ["load", "serving", "first_output", "generation", "context"]])
def test_prefix_bump_does_not_change_load_identity(checks, monkeypatch):
    from giraffe.runner import build_workload_identity

    config = _config(checks=checks)
    before, _ = build_workload_identity(config)
    monkeypatch.setitem(WORKLOAD_VERSIONS, "prefix", 2)
    after, _ = build_workload_identity(config)
    assert fixture_hash(before) == fixture_hash(after)


@pytest.mark.parametrize(("checks", "settings", "changes"), [
    (["sessions"], {}, True),
    (["load"], {}, False),
    (["multi_user"], {"multi_user": {"conversations": {}}}, True),
    (["sessions"], {"sessions": {"workloads": [{"name": "unused", "turns": ["Hi", "More"]}]}}, True),
    (["multi_user"], {"multi_user": {"conversations": {
        "workloads": [{"name": "unused", "turns": ["Hi", "More"]}]}}}, True),
    (["sessions"], {"sessions": {"profile": "performance", "modes": ["live"],
                                 "workloads": [{"name": "chat", "turns": ["Hi", "More"]}]}}, False),
])
def test_fixed_sessions_version_follows_prompt_consumers(checks, settings, changes, monkeypatch):
    from giraffe.runner import build_workload_identity

    config = _config(checks=checks, **settings)
    before, _ = build_workload_identity(config)
    monkeypatch.setitem(WORKLOAD_VERSIONS, "fixed_sessions", 2)
    after, _ = build_workload_identity(config)
    assert (fixture_hash(before) != fixture_hash(after)) is changes


@pytest.mark.parametrize("sampling", [None, {"think_time_seconds": {"values": [0, .25]}}])
def test_multi_user_session_plan_version_follows_all_conversations(sampling, monkeypatch):
    from giraffe.runner import build_workload_identity

    config = _config(checks=["multi_user"], multi_user={"conversations": {"sampling": sampling}})
    before, _ = build_workload_identity(config)
    monkeypatch.setitem(WORKLOAD_VERSIONS, "session_plan", 2)
    after, _ = build_workload_identity(config)
    assert (fixture_hash(before) != fixture_hash(after)) is True


def test_consistency_guard_covers_second_copy_passage(monkeypatch):
    before = _consistency()
    passages = list(workloads.COPY_PASSAGES)
    passages[1] = passages[1].replace("brass key", "glass key")
    monkeypatch.setattr(workloads, "COPY_PASSAGES", tuple(passages))
    assert fixture_hash(_consistency()) != fixture_hash(before)


def test_prefix_guard_covers_same_length_label_change(monkeypatch):
    before = _prefix()
    monkeypatch.setattr(workloads, "LABEL_INSTRUCTION", workloads.LABEL_INSTRUCTION.replace("K7P4", "K7P5"))
    assert fixture_hash(_prefix()) != fixture_hash(before)


class CaptureRun:
    def __init__(self, config):
        self.config = config
        self.records = []
        self.requests = []
        self.unfinished = {config.targets[0].name: set()}
        self.observations = {config.targets[0].name: {}}
        self.planned = []
        self.finished = []

    def allowed(self, target):
        return True

    def plan_condition(self, target, scenario, **kwargs):
        self.planned.append(scenario)

    def start_condition(self, target, scenario, *args, **kwargs):
        self.planned.append(scenario)

    def finish_condition(self, target, scenario, *args, **kwargs):
        self.finished.append(scenario)

    async def request(self, target, client, request, *, on_start=None):
        from giraffe.models import RequestRecord

        if on_start:
            on_start()
        self.requests.append(request.model_copy(deep=True))
        record = RequestRecord(id=str(len(self.requests)), target=target.name,
                               fixture_id=request.fixture_id, scenario=request.scenario,
                               check_ids=request.check_ids, started_at="", status="completed",
                               valid=True, output="K7P4")
        self.records.append(record)
        return record


async def test_prefix_builder_matches_sent_requests(monkeypatch):
    config = _config(checks=["prefix"], prefix={"prefix_chars": 128, "repeats": 3, "history_turns": 3},
                     test_options={"prefix": {"max_output_tokens": 48, "request_timeout_seconds": 7}})
    monkeypatch.setattr(workloads.uuid, "uuid4", lambda: SimpleNamespace(hex=NONCE))
    run = CaptureRun(config)
    await workloads.prefixes(run, config.targets[0], None)
    expected = list(workloads.prefix_requests(runner._check_config(config, "prefix"), nonce=lambda: NONCE))
    assert len(run.requests) == 9
    assert _requests(run.requests) == _requests(expected)
    # Admission and reporting metadata must survive extraction too.
    assert run.requests == expected
    assert run.planned == run.finished == ["prefix_shared", "prefix_independent", "prefix_history"]
    history = run.requests[-3:]
    assert [len(request.messages) for request in history] == [1, 3, 5]
    assert history[-1].messages[1] == {"role": "assistant", "content": "K7P4"}


async def test_consistency_builder_matches_sent_requests():
    config = _config(checks=["consistency"], consistency={
        "shapes": ["short", "long"], "prompts_per_shape": len(workloads.COPY_PASSAGES) + 1,
        "levels": [2], "repetitions": 2, "temperature": .25, "seed": 17,
    }, test_options={"consistency": {"max_output_tokens": 80, "request_timeout_seconds": 7}})
    run = CaptureRun(config)
    await workloads.consistency(run, config.targets[0], None, {})
    expected = list(workloads.consistency_requests(runner._check_config(config, "consistency")))
    for level in (1, 2):
        first_per_prompt = {}
        for request in run.requests:
            if request.workload["level"] == level:
                key = (request.workload["input_bucket"], request.workload["prompt_index"])
                first_per_prompt.setdefault(key, request)
        assert list(first_per_prompt) == [(shape, index) for shape, index, _ in expected]
        assert _requests(first_per_prompt.values()) == _requests([spec for _, _, spec in expected])
    assert run.planned == run.finished


async def test_tool_builder_matches_sent_requests():
    config = _config(checks=["tools"], forced_tool_diagnostic=True)
    run = CaptureRun(config)
    await workloads.tools(run, config.targets[0], None)
    effective = runner._check_config(config, "tools")
    expected = [workloads.tool_request(effective, fixture, mode, forced=forced)
                for forced in (False, True)
                for fixture in workloads.resolved_tool_fixtures(effective)
                for mode in workloads.resolved_tool_modes(effective)]
    assert len(run.requests) == 4
    assert _requests(run.requests) == _requests(expected)
    assert run.planned == run.finished


async def test_label_instruction_changes_only_prefix_guard(monkeypatch, local_tokenizer):
    before = {name: await _digest(name) for name in BUILDERS}
    monkeypatch.setattr(workloads, "LABEL_INSTRUCTION", "\nReturn the box label K7P4 only.")
    after = {name: await _digest(name) for name in BUILDERS}
    assert {name for name in BUILDERS if before[name] != after[name]} == {"prefix"}


def test_multi_user_guard_covers_long_output_instruction(monkeypatch):
    before = fixture_hash(_multi_user())
    original = concurrent_load.prompt

    def changed(chars, variant, **kwargs):
        text = original(chars, variant, **kwargs)
        # Append a marker so the test does not depend on the prompt's wording.
        return f"{text}\nTest-only long-output marker." if variant == "long_output" else text

    monkeypatch.setattr(concurrent_load, "prompt", changed)
    assert fixture_hash(_multi_user()) != before


def test_load_guard_covers_dispatch_arrival_offsets(monkeypatch):
    before = fixture_hash(_load_test())
    original = load_test.planned_arrivals

    def changed(settings, point):
        offers, overflow = original(settings, point)
        return [{**offer, "offset_seconds": offer["offset_seconds"] / 2} for offer in offers], overflow

    monkeypatch.setattr(load_test, "planned_arrivals", changed)
    assert fixture_hash(_load_test()) != before


def test_fixed_session_guard_covers_appended_assistant_history(monkeypatch):
    before = fixture_hash(_fixed_sessions())
    original = workloads.session_history

    def changed(*args):
        history = original(*args)
        history[-1]["content"] = history[-1]["content"].lower()
        return history

    monkeypatch.setattr(workloads, "session_history", changed)
    assert fixture_hash(_fixed_sessions()) != before


async def test_session_plan_guard_covers_prepared_filler(monkeypatch, local_tokenizer):
    from giraffe import local_tokenizer as sizing

    before = await _digest("session_plan")
    original = sizing.prepare_messages

    async def changed(run, target, scenario, build_messages, *args, **kwargs):
        def messages(chars):
            return [{**message, "content": message["content"].replace("neutral", "typical")}
                    for message in build_messages(chars)]
        return await original(run, target, scenario, messages, *args, **kwargs)

    monkeypatch.setattr(sizing, "prepare_messages", changed)
    assert await _digest("session_plan") != before


def test_logprob_guard_covers_final_top_logprobs(monkeypatch):
    before = fixture_hash(_logprob())
    original = logprob_workload.logprob_requests

    def changed(*args):
        requests = original(*args)
        for request in requests:
            request.options["top_logprobs"] += 1
        return requests

    monkeypatch.setattr(logprob_workload, "logprob_requests", changed)
    assert fixture_hash(_logprob()) != before


def test_multi_user_guard_covers_population_assignment(monkeypatch):
    from giraffe import multi_user

    before = fixture_hash(_multi_user())
    original = multi_user.population_plan

    def changed(settings):
        population = original(settings)
        population[0]["profile"] = "short_long"
        return population

    monkeypatch.setattr(multi_user, "population_plan", changed)
    assert fixture_hash(_multi_user()) != before


def test_multi_user_guard_covers_offer_offsets(monkeypatch):
    from giraffe import multi_user

    before = fixture_hash(_multi_user())
    original = multi_user._offer_plan

    def changed(window, settings):
        offers = original(window, settings)
        for offer in offers:
            offer["offset_seconds"] /= 2
        return offers

    monkeypatch.setattr(multi_user, "_offer_plan", changed)
    assert fixture_hash(_multi_user()) != before


def _fixture_content(specs):
    fields = {
        "fixture_id", "scenario", "check_ids", "messages", "scorer", "expected", "expected_provided",
        "schema_", "max_tokens", "stream", "options", "cancel_after_ms", "cancel_after_chunks",
        "context_position", "input_chars", "request_timeout_seconds", "requested_input_tokens", "workload",
    }
    return [spec.model_dump(mode="json", include=fields) for spec in specs]


def _builtin_fixture_cases():
    from giraffe.fixtures import traffic_fixtures

    default = _config(checks=["serving"])
    cancellation = RunConfig(
        targets=[{"name": "service", "url": "http://localhost:8000/v1", "model": "test",
                  "metrics_profile": "sglang"}],
        checks=["context", "correctness", "json", "cancellation"], structured_json=True,
        context_limit=153, max_output_tokens=6, request_timeout_seconds=7,
        request_options={"temperature": .25},
        test_options={"cancellation": {"trace_file": "/server/traces.jsonl", "cancel_after_chunks": 7}},
    )
    tight = _config(checks=["context"], context_limit=128, max_output_tokens=40, stream=False)
    yield from ((f"default/{group}", specs) for group, specs in builtin_fixtures(default).items())
    yield from ((f"overrides/{group}", specs) for group, specs in builtin_fixtures(cancellation).items())
    yield "tight/context", builtin_fixtures(tight)["context"]
    yield "tight/long", builtin_fixtures(tight)["long"]
    yield from ((f"traffic/{group}", specs) for group, specs in traffic_fixtures(cancellation).items())


# Captured from ea7c995e before moving the questions to package resources.
# Sorted object keys ignore JSON formatting. Request and message arrays retain their order.
BUILTIN_CONTENT = {
    "default/short": "c43867fe7bcd051f20cf3a7525f3bb8c8dadc093e43c3ef58e0ea6dcbf734d18",
    "default/long": "2ec24de092ae4a82f76c5b58cd330aa5425fbe1aa08365799cd06e61ce33eb89",
    "default/context": "5ca0fcf3289235d0d402b0f0647987a6971da69c288e4a83f02bb66fb961d8f4",
    "default/correctness": "0adef080e5a44fc25c11bbaf4e794e5839e5f7cf3368b740a9b642e2684a5dbe",
    "default/json": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
    "default/limits": "1ff3bab336a26a69a4dc9cc75be278c5a323c0c61a6b8c9415b7f80a4d157173",
    "default/sustained": "6a5f70cff0bf3f1cffa0d40a9c960fc929ca685bc2f29b280718571aa6beb921",
    "default/generation": "bee362e2dc8af65f6beeb7423424b116bfd1737a3e57df64daf593d6fca021e1",
    "overrides/short": "a2b5a94d24446e4c5596d9f72a8b5f3985d9ce898667c1a306b0bcb244d3d560",
    "overrides/long": "d8dc01e6f91fcafc0d8e246ec2c0ebb28ae906ba152afa15a90388f2ac6c5295",
    "overrides/context": "93659c0035f26fd027f3613ada3120d53cc4163916a97f2e748ea55781e08908",
    "overrides/correctness": "aac298504622e9c1efd533d05f0495f6cd9109a2bb815700382efb18f148677b",
    "overrides/json": "0a80fb03b9a1bbf8290ed18d36eace05409827acc1526a558ff3211c165338ce",
    "overrides/limits": "8fb5bac2520b1095bc12d2565f667059d074afc09d8c91a3430b1ded2cd4eaa8",
    "overrides/sustained": "9616d665271cfae52bf8259900368da44afcd4284f19c7a847eee3f4b7fbc35d",
    "overrides/generation": "bae1bf504870c881aafde46c5dd70d9aaaf8d7726ea765e8c97d651d76f60ed7",
    "overrides/backend_cancellation": "35a3c2b161de31e5c198b76a9dd389c3b79b05dbf19f721081f03036d68f4c18",
    "tight/context": "a9c2c86d97ffe9d305f8e04dc0bb384374b8329ca5b80466b80efedfc07fa5b4",
    "tight/long": "11a7024de2297dc389611177cd897a1eeecac44381d01acfd43e52f100e0c11e",
    "traffic/short": "a2b5a94d24446e4c5596d9f72a8b5f3985d9ce898667c1a306b0bcb244d3d560",
    "traffic/long_input": "ce9f3d515a3a501ba3224af32a140b357b2fbaad3910d62647c088417e2bf511",
    "traffic/long_output": "437c04127f77b89a9f9cea1096c172328959f9a3982b6b604e90dd36b0d7938f",
}


def test_builtin_fixture_content_is_preserved():
    actual = {label: fixture_hash(_fixture_content(specs)) for label, specs in _builtin_fixture_cases()}
    assert actual == BUILTIN_CONTENT


@pytest.mark.parametrize("edit", ["formatting", "prompt", "expected", "order"])
def test_builtin_content_guard_distinguishes_json_formatting_from_case_edits(monkeypatch, edit):
    from giraffe import question_data

    name = "correctness.json"
    original_text = question_data.text
    pack = json.loads(original_text(name))
    first = pack["cases"][0]
    if edit == "prompt":
        message = first["messages"][0]
        message["content"] = "X" + message["content"][1:]
    elif edit == "expected":
        first["expected"] = "X" + first["expected"][1:]
    elif edit == "order":
        pack["cases"].reverse()
    edited = json.dumps(pack, indent=4, sort_keys=True)
    assert edited != original_text(name)

    monkeypatch.setattr(question_data, "text", lambda resource: edited if resource == name else original_text(resource))
    question_data._pack.cache_clear()
    try:
        specs = builtin_fixtures(_config(checks=["correctness"]))["correctness"]
    finally:
        question_data._pack.cache_clear()
    matches_baseline = fixture_hash(_fixture_content(specs)) == BUILTIN_CONTENT["default/correctness"]
    assert matches_baseline is (edit == "formatting")


@pytest.mark.realtime(reason="Context sizing uses the bundled tokenizer worker and its real timeout")
@pytest.mark.parametrize("request_options", [{}, {"temperature": .25}])
async def test_prepared_context_preserves_fallback_messages_and_sampling(request_options):
    from giraffe.context_workload import prepare_context_fixtures
    from tests.test_local_tokenizer import _context_run

    config, run = _context_run(2048, 409)
    config.request_options = request_options
    specs = await prepare_context_fixtures(run, config.targets[0], config, builtin_fixtures(config)["context"])
    assert any("prompt_variant" in spec.workload for spec in specs)
    assert fixture_hash(_fixture_content(specs)) == "7fde0b92d87858e88a37d7ccd502ddb8eecddcc1074663349bb18be15ec3f7a4"


def test_mixed_builtin_requests_and_report_identity_are_preserved(monkeypatch, local_tokenizer):
    from giraffe.correctness_history import fixture_keys
    from giraffe.planning import count_plan
    from tests.test_runner import FakeClient
    from tests.virtual_clock import run_virtual

    class RecordingClient(FakeClient):
        calls = []
        closed = []
        scenarios = []

        async def execute(self, spec, **kwargs):
            self.calls.append(spec.model_copy(deep=True))
            record = await super().execute(spec, **kwargs)
            if spec.fixture_id == "correctness.arithmetic.v1":
                record.output = "24"
            return record

    monkeypatch.setattr(runner, "LLMClient", RecordingClient)
    config = _config(checks=["access", "serving", "first_output", "generation", "correctness", "json"],
                     structured_json=True, samples=2, request_options={"temperature": .25},
                     test_options={"access": {"request_timeout_seconds": 2},
                                   "serving": {"max_output_tokens": 80, "request_timeout_seconds": 7},
                                   "generation": {"samples": 3}})
    preview = count_plan(config)
    report = run_virtual(monkeypatch, runner.run_suite(config))
    record_positions = {record.id: index for index, record in enumerate(report.requests)}
    assert [(row["id"], row["requests_per_target"]) for row in preview["rows"]] == [
        ("initial", 1), ("warm", 2), ("access", 0), ("serving", 0), ("first_output", 0),
        ("generation", 3), ("correctness", 3), ("json", 2),
    ]
    assert fixture_hash(_fixture_content(RecordingClient.calls)) == (
        "d0a6d136489209f5f87705faef379cbd8a0de3a67b28b6d345b3babdd8096cff"
    )
    records = [(record.fixture_id, record.scenario, record.check_ids, record.status, record.score)
               for record in report.requests]
    assert fixture_hash(records) == "39384d28754ff53f719de5b64b78eb042e2c0ec90f09ffa2c654bafceeb2381a"
    assert [
        (check.id, check.status, [reason.code for reason in check.reasons],
         [record_positions[evidence_id] for evidence_id in check.evidence_ids])
        for check in report.checks if check.id in config.checks
    ] == [
        ("access", "pass", [], list(range(11))),
        ("serving", "pass", [], list(range(11))),
        ("first_output", "pass", [], [1, 2, 3, 4, 5]),
        ("generation", "inconclusive", ["too_few_samples"], [3, 4, 5]),
        ("correctness", "fail", ["correctness_below_limit"], [6, 7, 8]),
        ("json", "pass", [], [9, 10]),
    ]
    assert report.manifest["fixture_pack"] == {
        "version": "0.3.0",
        "custom": None,
        "custom_sha256": None,
        "builtin_sha256": "82912230151f056cbbaa085d38dcbe7ce4a08eec3a21827adf0c616693495082",
        "workload_fixture_sha256": "2d50082e29c15a042c46906d824ece85213369e6846e7d2e9eb0e00db19452b1",
    }
    assert fixture_hash(fixture_keys(config)) == "af28bf1fb807261f4c087807bd6fb03dd3661bd7ef96b7fd6de64c96530ec335"
