"""Exercise compare-models from CLI parsing through alternating requests and final output."""

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest

import giraffe
from giraffe import cli, resources
from giraffe.cli import main
from tests.virtual_clock import run_virtual

LOAD_SECONDS = 5
QUESTIONS = Path(giraffe.__file__).parent / "data" / "questions"


class Server:
    """An OpenAI-compatible server that holds one model at a time and answers on the virtual clock."""

    def __init__(self, seconds, *, cases, reply=None):
        self.seconds, self.reply = seconds, reply or (lambda model, case, number: {})
        self.cases, self.loaded, self.loads = cases, None, 0
        self.sent, self.bodies, self.paths = [], [], set()

    async def __call__(self, request):
        self.paths.add(request.url.path)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f'DCGM_FI_DEV_FB_USED{{gpu="0"}} 512 {int(time.time() * 1000)}\n')
        body = json.loads(request.content)
        model, prompt = body["model"], body["messages"][-1]["content"]
        case = self.cases.get(prompt)
        number = sum(entry == (model, case) for entry in self.sent)
        self.sent.append((model, case))
        self.bodies.append(body)
        custom = self.reply(model, case, number)
        if "status" in custom:
            return httpx.Response(custom["status"], json={"error": {"message": "model not found"}})
        served = custom.get("served", model)
        if self.loaded != served:
            self.loaded, self.loads = served, self.loads + 1
            await asyncio.sleep(LOAD_SECONDS)
        await asyncio.sleep(custom.get("seconds", self.seconds[model]))
        # The event loop is busy while the reply arrives, so no timer can run before the reply is read.
        asyncio.get_running_loop().now += custom.get("busy", 0)
        reported = custom.get("model", served)
        finish = custom.get("finish", "stop")
        if body.get("stream"):
            delta = {"content": "yes", "reasoning_content": "Thinking."}
            event = {"model": reported, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            chunks = [event, *([{"model": custom.get("usage_model", reported), "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7}}]
                              if (body.get("stream_options") or {}).get("include_usage") else [])]
            text = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={
            "model": reported, "choices": [{"index": 0, "finish_reason": finish,
                                            "message": {"role": "assistant", "content": custom.get("text", "yes")}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": custom.get("tokens", 3)}})

    @property
    def measured(self):
        return [entry for entry in self.sent if entry[1] is not None]


@pytest.fixture
def compare(tmp_path, monkeypatch, capsys):
    """Run the command against a server; return its exit code, JSON result and the server."""
    def run(*arguments, seconds=None, reply=None, cases=("q1",), config=None):
        questions = {f"Question {name}": name for name in cases}
        server = Server(seconds or {"alpha": .2, "beta": .3}, cases=questions, reply=reply)
        pack = {"version": 1, "cases": [
            {"fixture_id": name, "messages": [{"role": "user", "content": prompt}], "scorer": "exact", "expected": "yes"}
            for prompt, name in questions.items()]}
        values = {"targets": [{"name": "first", "url": "http://localhost:9/v1", "model": "alpha"},
                              {"name": "second", "url": "http://localhost:9/v1", "model": "beta"}],
                  "stream": False, "request_source": "request_pack", "request_pack": pack} | (config or {})
        path = tmp_path / "compare.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        monkeypatch.setattr(asyncio, "run", lambda coro: run_virtual(monkeypatch, coro))
        client = httpx.AsyncClient
        with monkeypatch.context() as patch:
            patch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(server), **kw))
            code = main(["compare-models", "--config", str(path), *arguments])
        output = capsys.readouterr()
        server.stderr = output.err
        return code, json.loads(output.out) if "--json" in arguments else output.out, server
    return run


def test_models_alternate_and_pairs_give_the_median_ratio_and_wins(compare):
    # Beta takes 1.5x as long, except in its second and third measured answers to q1.
    slow = {1: .1, 2: .1}
    code, result, server = compare(
        "--rounds", "7", "--json", cases=("q1", "q2"), config={"targets": [
            {"name": name, "url": "http://localhost:9/v1", "model": model, "deployment": {"discovery": "ollama"}}
            for name, model in (("first", "alpha"), ("second", "beta"))]},
        reply=lambda model, case, number: {"seconds": slow[number]} if (model, case) == ("beta", "q1") and number in slow else {})

    assert code == 0 and result["kind"] == "compare-models" and result["outcome"] == "measured"
    # Each measured request follows a warm-up to the same model, and the first model alternates by round and case.
    a1, b1, a2, b2 = ("alpha", "q1"), ("beta", "q1"), ("alpha", "q2"), ("beta", "q2")
    assert server.measured == ([a1, b1, b2, a2, b1, a1, a2, b2] * 4)[:28]
    assert [entry for entry in server.sent[::2]] == [(model, None) for model, _ in server.measured]
    assert server.sent[1::2] == server.measured
    # Nothing else, such as a model placement read, runs beside a measured request.
    assert server.paths == {"/v1/chat/completions"}

    report = result["report"]
    assert report["requests"] == {"planned": 56, "sent": 56}
    q1, q2 = report["cases"]
    assert q1["case"] == "pack:q1" and q1["complete_pairs"] == 7
    assert q1["median_ratio"] == pytest.approx(1.5) and q1["wins"] == {"a": 5, "b": 2, "ties": 0}
    assert [pair["ratio"] for pair in q1["pairs"][:3]] == pytest.approx([1.5, .5, .5])
    assert [pair["first"] for pair in q1["pairs"][:3]] == ["a", "b", "a"]
    assert q2["wins"] == {"a": 7, "b": 0, "ties": 0}
    # The server reloaded a model for almost every pair, and no load reached a measured time.
    assert server.loads > 14
    assert q1["a"]["median_ms"] == pytest.approx(200) and q1["b"]["median_ms"] == pytest.approx(300)
    assert q1["a"]["median_completion_tokens"] == 3 and q1["a"]["correct"] == q1["a"]["scored"] == 7


@pytest.mark.parametrize("rounds, code, status", [(5, 2, "inconclusive"), (6, 0, "measured")])
def test_too_few_rounds_are_inconclusive(compare, rounds, code, status):
    exit_code, result, _ = compare("--rounds", str(rounds), "--json")
    report = result["report"]
    assert exit_code == code and result["outcome"] == report["status"] == report["cases"][0]["status"] == status
    assert report["cases"][0]["median_ratio"] == pytest.approx(1.5)
    assert report["reasons"] == ([] if code == 0 else ["1 of 1 cases have fewer than 6 complete pairs."])


@pytest.mark.parametrize("rounds, status", [(6, "inconclusive"), (7, "measured")])
@pytest.mark.parametrize("bad, field, outcome", [
    ({"status": 500}, "outcomes", "failed"), ({"finish": "length"}, "one_reply_cut", "ok")])
def test_a_failed_or_cut_reply_removes_only_its_pair(compare, rounds, status, bad, field, outcome):
    # A 1 second answer that is cut or failed must not reach the ratio or the medians.
    _, result, server = compare(
        "--rounds", str(rounds), "--json",
        reply=lambda model, case, number: {"seconds": 1, **bad} if (model, case, number) == ("beta", "q1", 2) else {})
    case = result["report"]["cases"][0]
    assert case["status"] == status and case["complete_pairs"] == rounds - 1
    assert case["pairs"][2]["left_out"] == ("one_reply_cut" if field == "one_reply_cut" else "incomplete")
    assert case["pairs"][0]["left_out"] is None and case["pairs"][2]["ratio"] is None and case["pairs"][2]["b"]["outcome"] == outcome
    assert case["pairs"][2]["a"]["outcome"] == "ok"
    assert case["wins"] == {"a": rounds - 1, "b": 0, "ties": 0} and case["median_ratio"] == pytest.approx(1.5)
    assert case["one_reply_cut"] == (field == "one_reply_cut")
    assert len(server.measured) == 2 * rounds


def test_medians_describe_only_the_counted_pairs(compare):
    # Most of beta's replies are slow and cut, so a median over every reply would be 1,000 ms.
    _, result, _ = compare("--rounds", "13", "--json", reply=lambda model, case, number: (
        {"seconds": 1, "finish": "length", "tokens": 99} if model == "beta" and case and number < 7 else {}))
    case = result["report"]["cases"][0]
    assert case["complete_pairs"] == 6 and case["one_reply_cut"] == 7
    assert case["b"]["median_ms"] == pytest.approx(300) and case["b"]["median_completion_tokens"] == 3
    assert case["b"]["scored"] == 13


def test_pairs_with_both_replies_cut_are_counted_and_labelled(compare):
    code, output, _ = compare("--rounds", "6", reply=lambda model, case, number: {"finish": "length"})
    assert code == 0 and "6 pairs had both replies cut" in output


def test_a_model_the_server_cannot_load_is_named_and_not_measured(compare):
    code, result, server = compare("--rounds", "6", "--json", reply=lambda model, case, number: (
        {"status": 404} if model == "beta" else {}))
    report = result["report"]
    assert code == 2 and report["status"] == "inconclusive"
    assert "second never answered a warm-up request for 'beta' (last: HTTP 404)" in report["reasons"][0]
    assert "leaves loading it to the server" in report["reasons"][0]
    assert ("beta", "q1") not in server.sent
    assert report["cases"][0]["b"]["outcomes"] == {"warmup_failed": 6}
    assert report["cases"][0]["a"]["outcomes"] == {"ok": 6}
    assert report["cases"][0]["median_ratio"] is None


@pytest.mark.parametrize("retention, shown", [("failures", True), ("none", False)])
def test_the_server_message_reaches_only_the_terminal(compare, retention, shown):
    _, result, server = compare("--rounds", "6", "--json", config={"retention": retention},
                                reply=lambda model, case, number: {"status": 404} if model == "beta" else {})
    assert "HTTP 404" in result["report"]["reasons"][0] and "model not found" not in json.dumps(result)
    assert ("second: Server said: model not found" in server.stderr) is shown
    assert "first: Server said" not in server.stderr


@pytest.mark.parametrize("url", ["http://localhost:9/v1", "http://localhost:9/v1/", "http://LOCALHOST:9",
                                 "http://localhost:9/v1/chat/completions"])
@pytest.mark.parametrize("warmups_differ", [False, True])
def test_a_server_that_ignores_the_model_name_is_inconclusive(compare, url, warmups_differ):
    code, result, _ = compare("--rounds", "6", "--json", config={"targets": [
        {"name": "first", "url": "http://localhost:9/v1", "model": "alpha"},
        {"name": "second", "url": url, "model": "beta"}]},
        reply=lambda model, case, number: {"model": model if warmups_differ and case is None else "only-one"})
    report = result["report"]
    assert code == 2 and "reported the same model for requests naming 'alpha' and 'beta'" in report["reasons"][0]
    assert "'only-one'" in report["warnings"][0]
    assert report["cases"][0]["status"] == "inconclusive" and report["cases"][0]["same_model_pairs"] == 6
    assert report["cases"][0]["median_ratio"] is None
    assert {pair["left_out"] for pair in report["cases"][0]["pairs"]} == {"same_model"}


def test_a_server_that_routes_by_question_is_inconclusive_for_every_question(compare):
    code, result, _ = compare("--rounds", "6", "--json", cases=("q1", "q2"),
                              reply=lambda model, case, number: {"model": f"expert-{case}"})
    assert code == 2 and [case["same_model_pairs"] for case in result["report"]["cases"]] == [6, 6]


@pytest.mark.parametrize("rounds, code", [(8, 2), (9, 0)])
def test_only_pairs_answered_by_one_model_are_left_out(compare, rounds, code):
    # A server that falls back to alpha for three of beta's requests still compares two models in the others.
    exit_code, output, _ = compare("--rounds", str(rounds), reply=lambda model, case, number: (
        {"model": "alpha"} if case and number < 3 else {}))
    assert exit_code == code
    assert "3 pairs left out: the server reported the same model for both requests." in output
    assert f"Median ratio 1.5 over {rounds - 3} complete pairs" in output


@pytest.mark.parametrize("rounds, code", [(8, 2), (9, 0)])
def test_pairs_whose_warmup_another_model_answered_are_left_out(compare, rounds, code):
    # Alpha answers three of beta's warm-ups, so beta loads inside the measured request that follows.
    exit_code, result, _ = compare("--rounds", str(rounds), "--json", reply=lambda model, case, number: (
        {"served": "alpha"} if model == "beta" and case is None and number < 3 else {}))
    case = result["report"]["cases"][0]
    assert exit_code == code and case["warmup_model_differs"] == 3
    assert [pair["left_out"] for pair in case["pairs"]] == ["warmup_model_differs"] * 3 + [None] * (rounds - 3)
    assert case["median_ratio"] == pytest.approx(1.5) and case["b"]["median_ms"] == pytest.approx(300)
    assert any("may include loading the model" in reason for reason in result["report"]["reasons"]) is bool(code)


@pytest.mark.parametrize("config, cap", [
    ({}, 128), ({"max_output_tokens": 4}, 4),
    ({"request_source": "builtin", "request_pack": None, "test_options": {"correctness": {"max_output_tokens": 4}}}, 4),
    ({"request_pack": {"version": 1, "cases": [{"fixture_id": "q1", "messages": [{"role": "user", "content": "Question q1"}],
                                                "scorer": "exact", "expected": "yes", "max_tokens": 4}]}}, 4),
])
def test_warmups_keep_the_output_limit_of_the_question(compare, config, cap):
    _, _, server = compare("--rounds", "6", "--json", config=config)
    assert {body["max_tokens"] for body in server.bodies[::2]} == {cap}


# A gateway names the served model in one stream event and the requested model in another, in either order.
@pytest.mark.parametrize("served_first", [True, False])
@pytest.mark.parametrize("served, left_out", [
    (lambda model, case: f"{model}-2026", None),
    (lambda model, case: "alpha" if case is None else model, "warmup_model_differs"),
    (lambda model, case: "only-one", "same_model"),
])
def test_every_model_name_in_a_stream_counts(compare, served, left_out, served_first):
    def reply(model, case, number):
        names = [served(model, case), model]
        return {"served": names[0]} | dict(zip(("model", "usage_model"), names if served_first else names[::-1], strict=True))
    code, result, _ = compare("--rounds", "6", "--json", config={"stream": True}, reply=reply)
    assert code == (2 if left_out else 0)
    assert [pair["left_out"] for pair in result["report"]["cases"][0]["pairs"]] == [left_out] * 6
    # Which event came last must not decide whether an unexpected model is reported.
    assert repr(served("beta", None)) in result["report"]["warnings"][-1]


def test_warmups_keep_the_options_of_the_question_except_its_answer_format(compare):
    tool = {"type": "function", "function": {"name": "find", "parameters": {"type": "object", "properties": {}}}}
    options = {"min_tokens": 0, "seed": 7, "tool_choice": "auto", "parallel_tool_calls": False,
               "response_format": {"type": "json_object"}}
    # The run's minimum exceeds the question's limit, so a server would reject a warm-up that kept it.
    code, _, server = compare("--rounds", "6", "--json", config={
        "request_options": {"min_tokens": 16, "top_k": 5}, "request_pack": {"version": 1, "cases": [{
            "fixture_id": "q1", "messages": [{"role": "user", "content": "Question q1"}], "scorer": "exact",
            "expected": "yes", "max_tokens": 4, "options": options, "tools": [tool]}]}})
    warmup, measured = server.bodies[:2]
    assert code == 0 and warmup["min_tokens"] == 0 and warmup["top_k"] == 5
    answer_format = {"tools", "tool_choice", "parallel_tool_calls", "response_format"}
    assert answer_format <= measured.keys()
    assert {**warmup, "messages": None} == {
        key: None if key == "messages" else value for key, value in measured.items() if key not in answer_format}


def test_warmups_never_send_a_measured_question(compare):
    # A server's prompt cache would otherwise hold the question before its first measured request.
    _, _, server = compare("--rounds", "6", "--json")
    default = server.bodies[0]["messages"][0]["content"]
    pack = json.loads((QUESTIONS / "short.json").read_text(encoding="utf-8"))
    pack["cases"].append({"fixture_id": "same", "messages": [{"role": "user", "content": default}], "scorer": "none"})
    code, _, server = compare("--rounds", "6", "--json", config={"request_pack": pack})
    measured = {case["messages"][0]["content"] for case in pack["cases"]}
    assert code == 0 and {body["messages"][0]["content"] for body in server.bodies[1::2]} == measured
    assert not measured & {body["messages"][0]["content"] for body in server.bodies[::2]}


def test_warmups_wait_as_long_as_the_question_they_precede(compare, tmp_path):
    # Loading takes 5 seconds, longer than the run's own timeout.
    builtin = {"request_source": "builtin", "request_pack": None, "request_timeout_seconds": 1}
    override = {"test_options": {"correctness": {"request_timeout_seconds": 10}}}
    code, result, _ = compare("--rounds", "6", "--json", config=builtin | override)
    assert code == 0 and [case["complete_pairs"] for case in result["report"]["cases"]] == [6, 6, 6]

    _, result, _ = compare("--rounds", "1", "--json", config=builtin | override, reply=lambda model, case, number: (
        {"seconds": 60} if model == "beta" else {}))
    assert "second never answered a warm-up request for 'beta' (last: timeout)" in result["report"]["reasons"][0]
    assert "raise test_options.correctness.request_timeout_seconds" in result["report"]["reasons"][0]

    path = tmp_path / "custom.json"
    path.write_text(json.dumps([{"fixture_id": "mine", "messages": [{"role": "user", "content": "Question q1"}],
                                 "scorer": "exact", "expected": "yes", "request_timeout_seconds": 10}]), encoding="utf-8")
    _, result, _ = compare("--rounds", "6", "--json", config=builtin | {
        "custom_fixtures": str(path), "stop_after_errors": 100})
    assert {case["case"]: case["complete_pairs"] for case in result["report"]["cases"]}["mine"] == 6


def test_an_invalid_target_url_is_a_usage_error(compare):
    code, result, server = compare("--json", config={"targets": [
        {"name": "first", "url": "http://localhost:9/v1", "model": "alpha"},
        {"name": "second", "url": "http://localhost:abc/v1", "model": "beta"}]})
    assert code == 4 and not server.sent
    assert result["errors"][0]["message"] == "Target second has an invalid url: Invalid port: 'abc'"


def test_a_drifting_server_favors_neither_model(compare):
    """Both models slow down by 10% per answer: alternating cancels it, running one after the other would not."""
    calls = iter(range(100))
    _, result, _ = compare("--rounds", "8", "--json", reply=lambda model, case, number: (
        {"seconds": .1 * 1.1 ** next(calls)} if case else {}))
    case = result["report"]["cases"][0]
    assert case["wins"] == {"a": 4, "b": 4, "ties": 0} and case["median_ratio"] == pytest.approx(1, abs=.01)


@pytest.mark.parametrize("config, reason", [
    ({"max_requests": 28}, "maximum request budget reached"),
    ({"max_requests": 30}, "before a request to second: it used its share of max_requests (15 of 30)."),
    ({"max_duration_seconds": 30}, "maximum run duration reached"),
    ({"stop_after_errors": 2}, "error threshold reached"),
])
def test_a_run_limit_ends_the_schedule_and_keeps_finished_pairs(compare, config, reason):
    fail = {"status": 500} if "stop_after_errors" in config else {}
    code, result, server = compare("--rounds", "50", "--json", config=config, reply=lambda model, case, number: (
        fail if model == "beta" and number > 6 else {}))
    report = result["report"]
    assert code == 2 and report["reasons"][0].startswith("Stopped in round ") and reason in report["reasons"][0]
    case = report["cases"][0]
    assert 0 < case["complete_pairs"] < 50 and len(server.sent) < 200
    assert case["a"]["outcomes"]["not_sent"] and case["median_ratio"] == pytest.approx(1.5)


@pytest.mark.parametrize("last_request, seconds", [("warm-up", 46.6), ("measured request", 46.9)])
def test_a_limit_that_interrupts_the_last_pair_is_inconclusive(compare, last_request, seconds):
    code, result, server = compare("--rounds", "7", "--json", config={"max_duration_seconds": seconds})
    report = result["report"]
    assert len(server.sent) == (27 if last_request == "warm-up" else 28)
    assert report["cases"][0]["complete_pairs"] == 6
    assert code == 2 and report["status"] == "inconclusive"
    assert report["reasons"] == ["Stopped in round 7 of 7, during a request to second: maximum run duration reached."]


def test_a_last_reply_that_finishes_past_the_time_limit_is_inconclusive(compare):
    code, result, server = compare("--rounds", "7", "--json", config={"max_duration_seconds": 47.01},
                                   reply=lambda model, case, number: (
                                       {"busy": .025} if (model, case, number) == ("beta", "q1", 6) else {}))
    report = result["report"]
    assert len(server.sent) == 28 and report["cases"][0]["b"]["outcomes"] == {"ok": 7}
    assert code == 2 and report["reasons"] == [
        "A limit was passed before the last reply finished: maximum run duration reached."]


@pytest.mark.parametrize("memory_mib, reasons", [(0, []), (20, [
    "A limit was passed before the last reply finished: memory limit reached: RAM grew by 20 MiB, over the 15 MiB limit."])])
def test_writing_progress_past_the_time_limit_does_not_change_the_result(compare, monkeypatch, memory_mib, reasons):
    # The last reply finishes at 47 seconds, and the terminal then takes 25 ms to accept the progress line.
    say, rss = cli._say, [0]
    monkeypatch.setattr(resources, "current_rss_bytes", lambda: rss[0])
    monkeypatch.setattr(resources.PhaseSampler, "_poll", lambda self: None)

    def slow(message):
        if message == "Round 7 of 7 finished.":
            asyncio.get_running_loop().now += .025
            rss[0] = memory_mib * 1024**2
        say(message)

    monkeypatch.setattr(cli, "_say", slow)
    code, result, server = compare("--rounds", "7", "--json", config={"max_duration_seconds": 47.01, "max_memory_mb": 15})
    assert "Round 7 of 7 finished." in server.stderr and len(server.sent) == 28
    assert result["report"]["reasons"] == reasons and code == (2 if reasons else 0)


@pytest.mark.parametrize("source", ["builtin", "request_pack"])
@pytest.mark.parametrize("field, value", [("concurrency", 2), ("samples", 3)])
def test_ignored_answer_correctness_settings_do_not_block_the_comparison(compare, source, field, value):
    config = {"concurrency": 1, "test_options": {"correctness": {field: value}}, "request_source": source}
    if source == "builtin":
        config["request_pack"] = None
    code, output, _ = compare("--preview", "--json", config=config)
    plain = compare("--preview", "--json", config={key: config[key] for key in config if key != "test_options"})[1]
    assert code == 0 and output["request_plan"] == plain["request_plan"]


@pytest.mark.parametrize("options, message", [
    ({"concurrency": 0}, "greater than or equal to 1"),
    # The comparison uses output limits, and a request pack would not apply this one.
    ({"max_output_tokens": 9}, "does not support request-setting overrides: test_options.correctness.max_output_tokens")])
def test_invalid_or_unsupported_answer_correctness_settings_are_still_rejected(compare, options, message):
    code, result, server = compare("--preview", "--json", config={"test_options": {"correctness": options}})
    assert code == 4 and message in json.dumps(result) and not server.sent


def test_an_error_limit_reached_by_the_last_reply_leaves_a_complete_schedule(compare):
    code, result, server = compare("--rounds", "7", "--json", config={"stop_after_errors": 1},
                                   reply=lambda model, case, number: (
                                       {"status": 500} if (model, case, number) == ("beta", "q1", 6) else {}))
    assert len(server.sent) == 28 and result["report"]["cases"][0]["complete_pairs"] == 6
    assert code == 0 and result["report"]["reasons"] == []


def test_the_starting_gpu_memory_limit_blocks_every_request(compare):
    guard = {"metrics_url": "http://localhost:9/metrics", "starting_gpu_memory": {"max_mib": 100, "devices": ["0"]}}
    code, result, server = compare("--rounds", "6", "--json", config={"targets": [
        {"name": "first", "url": "http://localhost:9/v1", "model": "alpha"},
        {"name": "second", "url": "http://localhost:9/v1", "model": "beta", **guard}]})
    assert code == 2 and not server.sent and result["report"]["requests"]["sent"] == 0
    assert result["report"]["reasons"][0] == (
        "Target second: GPU 0 used 512 MiB before the run, above the 100 MiB limit.")


@pytest.mark.parametrize("seconds, status, outcomes, pairs, reason", [
    (60, 200, {"ok": 6, "cancelled": 1}, 6, "Stopped in round 7 of 7, during a request to second"),
    # The reply arrives before the next memory sample.
    (.001, 200, {"ok": 7}, 7, "A limit was passed before the last reply finished"),
    # The same reply also reaches the error limit, which alone would leave a complete schedule.
    (.001, 500, {"ok": 6, "failed": 1}, 6, "A limit was passed before the last reply finished"),
])
def test_passing_the_memory_limit_during_the_last_request_is_inconclusive(
        compare, monkeypatch, seconds, status, outcomes, pairs, reason):
    rss, samplers = [0], []
    monkeypatch.setattr(resources, "current_rss_bytes", lambda: rss[0])
    monkeypatch.setattr(resources.PhaseSampler, "_poll", lambda self: samplers.append(self))

    def reply(model, case, number):
        if (model, case, number) != ("beta", "q1", 6):
            return {}
        rss[0] = 20 * 1024**2
        if seconds == 60:
            samplers[0].sample()
        return {"seconds": seconds} | ({"status": status} if status != 200 else {})

    code, result, server = compare("--rounds", "7", "--json", config={"max_memory_mb": 15, "stop_after_errors": 1},
                                   reply=reply)
    report = result["report"]
    assert len(server.sent) == 28 and report["cases"][0]["b"]["outcomes"] == outcomes
    assert code == 2 and not report["interrupted"] and report["cases"][0]["complete_pairs"] == pairs
    assert report["reasons"] == [f"{reason}: memory limit reached: RAM grew by 20 MiB, over the 15 MiB limit."]


def test_judge_scored_questions_need_no_judge_and_stay_unscored(compare):
    pack = {"version": 1, "cases": [{
        "fixture_id": "open", "messages": [{"role": "user", "content": "Question q1"}],
        "scorer": "judge", "expected": "A friendly greeting", "rubric": "Is it friendly?"}]}
    code, output, server = compare("--rounds", "6", config={"request_pack": pack})
    assert code == 0 and "A: 200 ms median, 3 output tokens, not scored" in output
    assert len(server.sent) == 24


def test_ctrl_c_reports_the_finished_pairs(compare):
    def reply(model, case, number):
        if case and number == 6 and model == "alpha":
            asyncio.get_running_loop().call_soon(main_task.cancel)
            return {"seconds": 60}
        return {}

    main_task = None

    def capture(model, case, number):
        nonlocal main_task
        main_task = main_task or next(task for task in asyncio.all_tasks() if task.get_coro().__name__ == "compare_models")
        return reply(model, case, number)

    code, result, _ = compare("--rounds", "9", "--json", reply=capture)
    report = result["report"]
    assert code == 130 and result["outcome"] == "interrupted" and report["interrupted"]
    assert report["status"] == "inconclusive" and report["cases"][0]["complete_pairs"] == 6
    assert report["cases"][0]["median_ratio"] == pytest.approx(1.5)


@pytest.mark.parametrize("options, sent, tokens", [
    ({}, {"include_usage": True}, 7),
    ({"stream_options": {"include_usage": False}}, {"include_usage": False}, None),
    ({"stream_options": None}, None, None),
])
def test_streamed_answers_request_a_token_count_unless_configured(compare, options, sent, tokens):
    _, result, server = compare("--rounds", "6", "--json", config={
        "stream": True, "request_options": options, "request_source": "builtin", "request_pack": None})
    measured = server.bodies[1::2]
    assert {json.dumps(body.get("stream_options")) for body in measured} == {json.dumps(sent)}
    assert result["report"]["cases"][0]["b"]["median_completion_tokens"] == tokens


def test_built_in_questions_are_the_ones_answer_correctness_sends(compare):
    _, output, server = compare("--preview", "--rounds", "3", config={
        "request_source": "builtin", "request_pack": None})
    assert not server.sent
    assert "36 requests: 3 cases x 3 rounds x 2 models" in output
    assert "correctness.arithmetic.v1" in output
    assert "3 rounds can't reach the 6 complete pairs" in output


def test_text_result_states_the_ratio_direction_and_counts(compare):
    code, output, _ = compare("--rounds", "6")
    assert code == 0
    for text in ("Model comparison: measured", "A: first (alpha)", "B: second (beta)", "Median ratio 1.5 over 6 complete pairs",
                 "Faster: A 6, B 0", "A: 200 ms median, 3 output tokens, 6 of 6 correct", "above 1, A was faster"):
        assert text in output


@pytest.mark.parametrize("arguments, config, message", [
    ([], {"targets": [{"name": "one", "url": "http://localhost:9/v1", "model": "alpha"}]}, "exactly two targets"),
    (["--rounds", "0"], None, "--rounds must be from 1 to 100"),
    (["--rounds", "101"], None, "--rounds must be from 1 to 100"),
])
def test_unusable_input_is_a_usage_error(compare, arguments, config, message):
    code, result, server = compare("--json", *arguments, config=config)
    assert code == 4 and message in result["errors"][0]["message"] and not server.sent
