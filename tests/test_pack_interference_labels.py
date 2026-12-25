"""Request-pack labels describe the executed interference phase and request role."""

import json
from collections import Counter
from copy import deepcopy

import pytest

from giraffe import load_test
from giraffe.cli_parser import load_report
from giraffe.models import RunReport
from giraffe.pack_results import describe_pack_passes
from giraffe.runner import _Run
from tests.test_concurrent_load import Client
from tests.test_report_write_failures import tiny_report
from tests.test_short_during_long import saved_answer_config
from tests.virtual_clock import run_virtual


@pytest.mark.parametrize("mode", ["long_input_during_short", "short_during_long"])
@pytest.mark.parametrize("level", [2, 4])
def test_pack_labels_follow_executed_interference_phases(monkeypatch, mode, level):
    class ObservedClient(Client):
        def __init__(self):
            super().__init__()
            self.active, self.peaks = Counter(), Counter()

        async def execute(self, spec, **kwargs):
            phase, role = spec.load_point["phase"], spec.load_point["role"]
            self.active[phase] += 1
            self.active[phase, role] += 1
            for key in (phase, (phase, role)):
                self.peaks[key] = max(self.peaks[key], self.active[key])
            try:
                return await super().execute(spec, **kwargs)
            finally:
                self.active[phase] -= 1
                self.active[phase, role] -= 1

    async def scenario():
        config = saved_answer_config([("short", 16), ("long", 256)])
        config.load_test.workloads.interference.mode = mode
        config.load_test.patterns.concurrent.levels = [level]
        run, client = _Run(config, None, None), ObservedClient()
        await load_test.execute(run, config.targets[0], client)
        reverse = mode == "short_during_long"
        baseline = 1 if reverse else level - 1
        background, probe = ("long_stream", "short_stream") if reverse else ("short_stream", "probe")
        # Observe actual in-flight requests independently of the point's configured level.
        assert client.peaks["baseline"] == baseline
        assert client.peaks["probe"] == level
        assert client.peaks["probe", background] == level - 1
        assert client.peaks["probe", probe] == 1
        expected = {
            ("baseline", "short_stream"): f"{'Short requests' if reverse else 'Short answers'} alone · concurrency {baseline}",
            ("probe", "short_stream"): f"{'Short request during an active long answer' if reverse else 'Short answers with a long request'} · concurrency {level}",
            ("probe", background if reverse else probe): f"{'Long answer with short-request probes' if reverse else 'Long-input request alongside short answers'} · concurrency {level}",
        }
        actual_roles = {(r.load_point["phase"], r.load_point["role"]) for r in run.records}
        assert actual_roles == set(expected)
        pack = {"cases": [{"case_id": "short"}, {"case_id": "long"}]}
        describe_pack_passes(pack, run.records, use_load=True, concurrency=level)
        for case in pack["cases"]:
            labels = {expected[r.load_point["phase"], r.load_point["role"]]
                      for r in run.records if r.fixture_id == f"pack:{case['case_id']}"}
            assert set(case["load_traffic"]) == labels
        return run, pack

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize("mode,baseline", [("long_input_during_short", 3), ("short_during_long", 1)])
def test_aggregate_interference_labels_do_not_apply_probe_level_to_baseline(mode, baseline):
    point = {"pattern": "interference", "level": 4, "interference_mode": mode}
    assert load_test.point_traffic_label({**point, "phase": "baseline"}).endswith(f"concurrency {baseline}")
    assert load_test.point_traffic_label({**point, "phase": "probe"}).endswith("concurrency 4")
    assert load_test.point_traffic_label(point).endswith(f"baseline concurrency {baseline} · probe concurrency 4")


@pytest.mark.parametrize("has_labels", [False, True])
@pytest.mark.parametrize("mode,phase,role,old_text,new_text,concurrency", [
    (None, "baseline", "short_stream", "Short answers alone", "Short answers alone", 3),
    (None, "probe", "probe", "Short answers with a long request", "Long-input request alongside short answers", 4),
    ("short_during_long", "baseline", "short_stream", "Short requests alone", "Short requests alone", 1),
    ("short_during_long", "probe", "long_stream", "Short request during an active long answer", "Long answer with short-request probes", 4),
])
def test_reopened_pack_reports_refresh_interference_labels_without_changing_evidence(
    has_labels, mode, phase, role, old_text, new_text, concurrency,
):
    saved = tiny_report().model_dump(mode="json")
    old_label = f"{old_text} · concurrency 4"
    new_label = f"{new_text} · concurrency {concurrency}"
    old_traffic = f" Recorded Load test traffic: {old_label}."
    pack = {"cases": [{"case_id": "tiny", "loaded": {"attempted": 1}, "load_traffic": [old_label]}]}
    if has_labels:
        pack["repeat_label"] = "Load test traffic"
    summary = ("Every request-pack case passed both checks: one request at a time and load test traffic." + old_traffic
               if has_labels else "Every request-pack case passed quiet and loaded scoring.")
    saved["checks"][0].update(metrics={"request_pack": pack}, summary=summary,
                              finding_summary="Operator-provided summary." + old_traffic)
    point = {"pattern": "interference", "level": 4, "phase": phase, "role": role}
    if mode is not None:
        point["interference_mode"] = mode
    saved["requests"][0].update(fixture_id="pack:tiny", load_point=point)
    before = deepcopy(saved)
    report = RunReport.model_validate(saved)
    check = report.checks[0]
    assert check.metrics["request_pack"]["cases"][0]["load_traffic"] == [new_label]
    assert new_label in check.summary
    assert old_label not in check.summary
    assert check.finding_summary == before["checks"][0]["finding_summary"]
    assert report.requests[0].model_dump(mode="json") == before["requests"][0]
    assert saved == before
    assert RunReport.model_validate_json(report.model_dump_json()).model_dump() == report.model_dump()


def test_cached_export_from_before_interference_label_fix_is_regenerated(tmp_path, monkeypatch):
    from giraffe import report_export
    from giraffe.report_html import WRITTEN, is_current, write_report_html
    from tests.test_report_export import page_payload

    saved = tiny_report().model_dump(mode="json")
    saved["checks"][0]["metrics"] = {"request_pack": {"repeat_label": "Load test traffic",
        "cases": [{"case_id": "tiny", "loaded": {"attempted": 1},
                   "load_traffic": ["Short requests alone · concurrency 4"]}]}}
    saved["requests"][0].update(fixture_id="pack:tiny", load_point={"pattern": "interference",
        "level": 4, "phase": "baseline", "role": "short_stream", "interference_mode": "short_during_long"})
    path = tmp_path / "report.json"
    path.write_text(json.dumps(saved))
    original = path.read_bytes()
    with monkeypatch.context() as old:
        old.setattr(report_export, "EXPORT_FORMAT", "2")
        report_export._renderer_version.cache_clear()
        assert write_report_html(tmp_path).status == WRITTEN
        assert is_current(tmp_path)
    report_export._renderer_version.cache_clear()
    assert not is_current(tmp_path)
    assert write_report_html(tmp_path).status == WRITTEN
    assert is_current(tmp_path)
    exported = page_payload((tmp_path / "report.html").read_text())["detail"]["report"]
    assert exported["checks"][0]["metrics"]["request_pack"]["cases"][0]["load_traffic"] == [
        "Short requests alone · concurrency 1"]
    assert path.read_bytes() == original


@pytest.mark.parametrize("level", ["4", True, 1, 0, -1, 4.5, {}, [], None])
@pytest.mark.parametrize("mode", ["long_input_during_short", "short_during_long"])
def test_opaque_saved_interference_level_does_not_break_report_loading(level, mode):
    saved = tiny_report().model_dump(mode="json")
    saved["checks"][0]["metrics"] = {"request_pack": {"cases": [{"case_id": "tiny"}]}}
    point = {"pattern": "interference", "phase": "baseline", "level": level, "interference_mode": mode}
    saved["requests"][0].update(fixture_id="pack:tiny", load_point=point)
    report = RunReport.model_validate(saved)
    label, = report.checks[0].metrics["request_pack"]["cases"][0]["load_traffic"]
    assert label == ("Short requests alone" if mode == "short_during_long" else "Short answers alone")
    assert report.requests[0].load_point == point


@pytest.mark.parametrize("phase_fields", [{}, {"phase": "unknown"}, {"phase": ["baseline"]}, {"phase": {}}])
@pytest.mark.parametrize(("mode", "fallback"), [
    ("long_input_during_short", "Short answers alone, then with a long request · baseline concurrency 3"),
    ("short_during_long", "Short requests alone, then during long answers · baseline concurrency 1"),
])
def test_saved_interference_report_uses_fallback_when_phase_is_unrecognized(tmp_path, phase_fields, mode, fallback):
    saved = tiny_report().model_dump(mode="json")
    saved["checks"][0]["metrics"] = {"request_pack": {"cases": [{"case_id": "tiny"}]}}
    point = {"pattern": "interference", "level": 4, "interference_mode": mode, **phase_fields}
    saved["requests"][0].update(fixture_id="pack:tiny", load_point=point)
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(saved))

    report = load_report(report_file)

    assert report.checks[0].metrics["request_pack"]["cases"][0]["load_traffic"] == [
        fallback + " · probe concurrency 4",
    ]
    assert report.requests[0].load_point == point


@pytest.mark.parametrize("retained,attempted", [(0, 2), (1, 2), (1, None)])
def test_sparse_saved_reports_preserve_unreconstructable_case_traffic_and_summary(retained, attempted):
    saved = tiny_report().model_dump(mode="json")
    labels = ["Short answers alone · concurrency 4", "Short answers with a long request · concurrency 4"]
    cases = [{"case_id": "tiny", "load_traffic": labels},
             {"case_id": "other", "load_traffic": ["Constant · 40 requests/second"]}]
    if attempted is not None:
        cases[0]["loaded"] = {"attempted": attempted}
    summary = ("Every request-pack case passed both checks: one request at a time and load test traffic."
               + " Recorded Load test traffic: " + ", ".join(labels + cases[1]["load_traffic"]) + ".")
    saved["checks"][0].update(metrics={"request_pack": {"repeat_label": "Load test traffic", "cases": cases}},
                              summary=summary, finding_summary=summary)
    saved["requests"][0].update(fixture_id="pack:tiny", load_point={"pattern": "interference",
        "level": 4, "phase": "baseline", "role": "short_stream"})
    saved["requests"] = saved["requests"][:retained]
    report = RunReport.model_validate(saved)
    check = report.checks[0]
    assert check.metrics["request_pack"]["cases"] == cases
    assert check.summary == check.finding_summary == summary


@pytest.mark.parametrize("traffic", [None, 4, "opaque", {"custom": "metadata"}, [None], [{"custom": "metadata"}]])
def test_opaque_saved_traffic_metadata_bypasses_label_refresh(traffic):
    saved = tiny_report().model_dump(mode="json")
    pack = {"repeat_label": "Load test traffic", "cases": [
        {"case_id": "tiny", "load_traffic": traffic, "loaded": {"attempted": 1}}]}
    saved["checks"][0].update(metrics={"request_pack": pack}, summary="Original summary.")
    saved["requests"][0].update(fixture_id="pack:tiny", load_point={"pattern": "interference",
        "level": 4, "phase": "baseline", "role": "short_stream"})
    before = deepcopy(saved)
    report = RunReport.model_validate(saved)
    assert report.checks[0].metrics["request_pack"] == pack
    assert report.checks[0].summary == "Original summary."
    assert report.requests[0].model_dump(mode="json") == before["requests"][0]
    assert saved == before
