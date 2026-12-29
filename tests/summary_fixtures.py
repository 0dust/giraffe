"""Reports, streams and rendering helpers shared by the summary, CI and terminal tests."""
import io
from pathlib import Path

from giraffe import reason_codes as rc, states
from giraffe.models import CheckResult, RunReport
from giraffe.summary_model import build_run_summary
from giraffe.terminal_summary import Terminal, summary_lines


class Stream(io.StringIO):
    """A text stream that can pose as a terminal with a given encoding."""

    def __init__(self, tty=False, encoding="utf-8"):
        super().__init__()
        self.tty, self._encoding = tty, encoding

    def isatty(self):
        return self.tty

    @property
    def encoding(self):
        return self._encoding


def check(id, status, summary=None, **extra):
    return CheckResult(id=id, target="local", title=id.title(), status=status,
                       summary=summary or f"Recorded {status} reason.", **extra)


def not_selected(id, summary="Not selected.", **extra):
    return check(id, "skipped", summary, required=False, reasons=[rc.reason("not_selected")], **extra)


def report(checks, *, overall="pass", selected=None, targets=("local",), **extra):
    config = {"targets": [{"name": name, "model": "tiny", "url": f"http://{name}/v1"} for name in targets],
              "checks": selected if selected is not None else [c.id for c in checks if c.status != "skipped"]}
    if kind := states.STOP_REASON_KIND.get(extra.get("abort_reason")):
        cause = {"stop_cause": {"kind": kind, "text": extra["abort_reason"], "scope": None}}
        extra["observations"] = {**cause, **extra.get("observations", {})}
    return RunReport(run_id="run", started_at="2026-11-29T10:00:00+00:00", finished_at="2026-11-29T10:00:05.5+00:00",
                     overall=overall, manifest={"config": config}, checks=checks, **extra)


def with_unavailable_probe(value, reason="The stream did not provide token boundaries (logprobs.content)."):
    value.observations.setdefault("targets", {})["local"] = {"preparations": {states.SETUP_PROBE_PERFORMANCE_EVIDENCE: {
        "scenario": states.SETUP_PROBE_PERFORMANCE_EVIDENCE, "step": "Streamed token and usage support",
        "status": "unavailable", "reason": reason}}}
    return value


def baseline_regression_report(**fields):
    """Every check passes; only the baseline comparison regressed."""
    value = report([check("access", "pass"), check("serving", "pass")], overall="fail")
    value.checks.append(CheckResult(id="baseline", target="local", title="Baseline comparison", status="fail",
                                    summary="One material regression"))
    diff = {"fields": [{"field": "serving.launch_arguments", "change": "changed"}], "confounded": False,
            "intended_change": "serving.launch_arguments", **fields}
    value.baseline = {"run_id": "before", "name": "before", "status": "fail", "targets": [{
        "target": "local", "status": "fail", "configuration_diff": diff,
        "comparisons": [{"check": "access", "metric": "latency_ms", "scenario": "warm", "status": "fail",
                         "baseline": 100, "current": 200}]}]}
    return value


def full_report():
    """Checks, an unavailable optional measurement, performance, telemetry, a baseline and a stop reason."""
    from tests.test_check_intent_round2_core import record

    value = with_unavailable_probe(report(
        [check("access", "pass"), check("correctness", "fail"), not_selected("json")],
        overall="fail", selected=["access", "correctness"], requests=[record(target="local", scenario="initial")],
        abort_reason="maximum run duration reached"))
    value.observations["targets"]["local"]["serving_telemetry"] = {"snapshots": [{"status": "available"}]}
    value.baseline = baseline_regression_report().baseline
    return value


def render_summary(value, *, tty=False, verbose=False, monkeypatch=None, width=100, directory=Path("/runs/r"), html=None):
    """The terminal summary of ``value`` as one string, and the terminal that rendered it."""
    if monkeypatch:
        monkeypatch.setenv("COLUMNS", str(width))
    term = Terminal(Stream(tty), {"TERM": "xterm"})
    summary = build_run_summary(value, json_path=directory / "report.json", html_path=html, directory=directory)
    return term.render(summary_lines(summary, term, verbose=verbose)), term
