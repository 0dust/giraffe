"""Starting GPU memory configuration is local to the selected serving target."""

import pytest
from pydantic import ValidationError

from giraffe.cli_parser import configuration, parser
from giraffe.dataset_import import try_example_config
from giraffe.invocation import cli_invocation
from giraffe.models import ConfigDraft, Target
from tests.test_judge_interfaces import judged_config


TARGET = {"name": "one", "url": "http://serve:8000/v1", "model": "test"}
GUARD = {"max_mib": 1024, "devices": ["0", "GPU-ABC-123"]}


def test_guard_is_absent_by_default():
    assert "starting_gpu_memory" not in Target(**TARGET).model_dump(mode="json")


@pytest.mark.parametrize("invalid", [
    {"max_mib": -1}, {"max_mib": True}, {"max_mib": "1024"}, {"max_mib": 0.5},
    {"devices": []}, {"devices": [""]}, {"devices": [0]}, {"devices": ["0", "0"]},
    {"devices": ["01"]}, {"devices": ["-1"]}, {"devices": ["GPU-"]}, {"devices": ["any"]},
])
def test_invalid_starting_memory_cannot_silently_disable_guard(invalid):
    with pytest.raises(ValidationError, match="starting_gpu_memory"):
        Target(**TARGET, starting_gpu_memory=GUARD | invalid)


def test_cli_preserves_zero_and_selectors():
    argv = ["run", "--url", TARGET["url"], "--model", TARGET["model"],
            "--max-starting-gpu-memory-mib=0", "--gpu-devices", "0, GPU-ABC-123"]
    config = configuration(parser().parse_args(argv))
    assert config.targets[0].starting_gpu_memory.model_dump() == GUARD | {"max_mib": 0}
    assert cli_invocation(argv)["argv"] == argv


@pytest.mark.parametrize("flags", [
    ["--max-starting-gpu-memory-mib", "0"], ["--gpu-devices", "0"],
    ["--max-starting-gpu-memory-mib", "1", "--gpu-devices", "0,,1"],
])
def test_cli_needs_both_settings_and_no_empty_selectors(flags):
    args = parser().parse_args(["run", "--url", TARGET["url"], "--model", TARGET["model"], *flags])
    with pytest.raises(ValidationError, match="starting_gpu_memory"):
        configuration(args)


@pytest.mark.parametrize("targets", [[], [None], [{"starting_gpu_memory": 42, **TARGET}]])
def test_incomplete_target_with_metrics_flags_is_a_configuration_error(targets):
    args = parser().parse_args(["run", "--from", "previous", "--metrics-url", "http://serve:9400/metrics",
                                "--max-starting-gpu-memory-mib", "1024", "--gpu-devices", "0"])
    with pytest.raises(ValueError, match="targets|starting_gpu_memory"):
        configuration(args, saved={"config_version": 2, "targets": targets})


def test_rerun_overrides_only_first_target_and_preserves_omitted_settings():
    target = TARGET | {"starting_gpu_memory": GUARD}
    saved = {"config_version": 2, "targets": [target, target | {"name": "two"}]}
    args = parser().parse_args(["run", "--from", "previous", "--max-starting-gpu-memory-mib", "0"])
    one, two = configuration(args, saved=saved).targets
    assert one.starting_gpu_memory.model_dump() == GUARD | {"max_mib": 0}
    assert two.starting_gpu_memory.model_dump() == GUARD
    assert saved["targets"][0]["starting_gpu_memory"]["max_mib"] == 1024


@pytest.mark.parametrize("guard", [None, GUARD])
def test_try_example_keeps_explicit_metrics_endpoint_only_when_needed(guard):
    values = judged_config()
    endpoint = "http://localhost:9400/metrics"
    values["targets"][0].update(metrics_url=endpoint, starting_gpu_memory=guard)
    draft = ConfigDraft.model_validate(values)
    selected = try_example_config(draft, "refund", "local").targets[0]
    assert selected.metrics_url == (endpoint if guard else None)
    assert selected.starting_gpu_memory == draft.targets[0].starting_gpu_memory


@pytest.mark.parametrize("checks,expected_age", [(["correctness", "gpu"], 5), (["correctness"], 30)])
def test_try_example_keeps_effective_guard_freshness(checks, expected_age):
    values = judged_config() | {"checks": checks, "metrics_max_age_seconds": 30,
                                "test_options": {"gpu": {"metrics_max_age_seconds": 5}}}
    values["targets"][0]["starting_gpu_memory"] = GUARD
    draft = ConfigDraft.model_validate(values)
    selected = try_example_config(draft, "refund", "local")
    assert selected.checks == ["correctness"] and selected.test_options == {}
    assert selected.metrics_max_age_seconds == draft.gpu_metrics_max_age_seconds() == expected_age
