"""Dispatch counts never include local preparation failures (real HTTP client)."""
import asyncio
import json

import httpx
import pytest

from giraffe.arrival_history import _valid
from giraffe.client import LLMClient
from giraffe.request_outcome import dispatched_count
from tests.clock_helpers import seam_time
from tests.test_concurrent_load import configuration, perform, point
from tests.virtual_clock import run_virtual


pytestmark = pytest.mark.usefixtures("local_tokenizer")


def _faulty_client(monkeypatch, prepare_failures, reached):
    """Fail the first ``prepare_failures`` load requests before transport; refuse the rest at transport."""
    original, build = httpx.AsyncClient, httpx.AsyncClient.build_request
    calls = {"n": 0}

    def refuse(request):
        reached.append(request)
        raise httpx.ConnectError("refused")

    def build_request(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= prepare_failures:
            raise ValueError("request cannot be prepared")
        return build(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "build_request", build_request)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(refuse), **kw))


@pytest.mark.parametrize("pattern", ["concurrent", "constant"])
@pytest.mark.parametrize("prepare_failures,stop_after", [(3, 3), (3, 5)], ids=["all_unsent", "mixed"])
def test_load_group_dispatch_excludes_preparation_failures(monkeypatch, pattern, prepare_failures, stop_after):
    reached = []
    _faulty_client(monkeypatch, prepare_failures, reached)
    load = {"patterns": {"concurrent": {"enabled": pattern == "concurrent", "levels": [1]},
                         "constant": {"enabled": pattern == "constant"}, "rates": [20]}}
    c = configuration(max_requests=None, stop_after_errors=stop_after, load=load)

    async def scenario():
        monkeypatch.setattr("tests.test_concurrent_load.time", seam_time())
        async with LLMClient(c.targets[0], c) as client:
            return await asyncio.wait_for(perform(c, client), 5)

    run, check, _, _ = run_virtual(monkeypatch, scenario())
    group = point(check)["groups"][0]
    rows = [r for r in run.records if r.load_point.get("shape") == group["shape"]]
    prepared_failures = sum(r.not_dispatched for r in rows)
    assert prepared_failures == group["not_dispatched"] > 0
    # dispatched is what actually reached transport, never recorded attempts.
    assert group["dispatched"] == len(reached) == dispatched_count(rows)
    assert group["dispatched"] + group["not_dispatched"] == len(rows)
    assert group["scheduled"] == group["dispatched"] + group["not_sent"]
    assert group["not_sent"] == (group["local_drops"] + group["late_arrivals"] + group["not_offered"]
                                 + group["not_dispatched"])
    # Endpoint error rate counts only transport outcomes.
    assert group["error_denominator"] == group["dispatched"]
    if group["dispatched"]:
        assert group["error_percent"] == 100
    else:
        assert group["error_percent"] is None
    # Preparation failures are reported as such, not as incomplete arrival delivery.
    assert group["reason_code"] != "incomplete_delivery"
    if pattern == "constant":
        history = {**{k: group.get(k) for k in ("scheduled", "dispatched", "not_sent", "local_drops",
                      "late_arrivals", "not_offered", "not_dispatched", "completed", "scored", "correct")},
                   "shape": "s", "run_id": "r", "cohort": "c", "finished_at": "t", "rate": 20,
                   "completion_p95_ms": None}
        assert _valid(history)



GROUP = {"id": "p.short_short", "shape": "short_short", "requested": 5, "scheduled": 5, "dispatched": 2,
         "not_sent": 3, "local_drops": 0, "late_arrivals": 0, "not_offered": 0, "not_dispatched": 3,
         "completed": 0, "valid": 0, "failed": 2, "timed_out": 0, "cancelled": 0, "error_percent": 100,
         "error_denominator": 2, "status": "fail", "reason": "x"}


def test_html_report_load_group_not_sent_counts_agree():
    from giraffe.reporting import _load_test_html

    html = _load_test_html({"points": [{"id": "p", "type": "combinations", "pattern": "constant", "level": None,
                                        "rate": 20, "shape": "short_short", "workload": "short_short", "bursts": None, "status": "fail", "groups": [GROUP]}]})
    assert "dispatched: 2" in html
    assert "Not sent: 3 (local drops 0, late 0, not offered 0, local preparation failed 3)" in html


@pytest.mark.realtime(reason="Node VM UI harness subprocess")
def test_ui_load_group_not_sent_counts_agree():
    from tests.test_ux_catalogue import browser_logic

    browser_logic(r'''
const group=%s;
const html=renderLoadTestResults({points:[{id:'p',type:'combinations',pattern:'constant',rate:20,status:'fail',groups:[group]}]});
assert(html.includes('5 / 5 / 2'), html);
assert(html.includes('3 total not sent (3 local preparation failed); excluded from endpoint errors'), html);
''' % json.dumps(GROUP))
