"""Keep the documented A/B inputs matched and runnable through the CLI."""

import json
from pathlib import Path

from giraffe.cli import main


ROOT = Path(__file__).resolve().parents[1]
POINT_ID = "load_primary_combinations_short_short_constant_r2"


def test_speculation_examples_plan_same_scored_load_point(capsys):
    previews = {}
    for arm in ("off", "on"):
        args = [
            "--config", str(ROOT / "examples" / f"experiments-speculation-{arm}.yaml"),
            "--request-pack", str(ROOT / "docs" / "experiments" / "support-pack.json"),
        ]
        assert main(["validate", *args]) == 0
        capsys.readouterr()
        assert main(["preview", *args]) == 0
        previews[arm] = json.loads(capsys.readouterr().out)

    off, on = previews["off"], previews["on"]
    for preview in (off, on):
        config = preview["config"]
        assert config["checks"] == ["load"]
        assert [target["name"] for target in config["targets"]] == ["vllm"]
        load = preview["request_plan"]["load_test"]
        assert [point["id"] for point in load["points"]] == [POINT_ID]
        assert load["expected_scheduled_requests"] == 60
        pack = preview["request_pack_preview"]
        assert pack["consumers"] == ["load"]
        assert pack["scorer_counts"] == {"exact": 2, "json": 1}
        deployment = config["targets"][0]["deployment"]
        assert deployment["intended_change"] == "serving.launch_arguments.--speculative-config"

    off_launch = off["config"]["targets"][0]["deployment"].pop("launch_command")
    on_launch = on["config"]["targets"][0]["deployment"].pop("launch_command")
    assert on_launch[:-1] == off_launch
    flag, _, value = on_launch[-1].partition("=")
    assert flag == "--speculative-config"
    assert json.loads(value) == {"method": "ngram", "num_speculative_tokens": 3}
    assert off["config"] == on["config"]
    assert off["request_plan"] == on["request_plan"]
    assert off["request_pack_preview"] == on["request_pack_preview"]
