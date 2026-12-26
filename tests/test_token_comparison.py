"""Exact token comparison between two runs at temperature 0."""

import json
from typing import get_args

import pytest

from giraffe.cli import main
from giraffe.models import AnswerTokens, RequestRecord
from giraffe.report_html import WRITTEN, write_report_html
from giraffe.reporting import _has_response, _retained, _without_response, compare_baseline, write_report
from giraffe.run_wire import api_report
from giraffe.runner import run_suite
from giraffe.token_comparison import REASONS, answer_tokens, compare_tokens, describe_token_comparison
from tests.fake_endpoint import _Scenario
from tests.sim_endpoint import SimEndpoint
from tests.test_report_export import page_payload
from tests.test_reporting import make_report
from tests.test_ux_results import run_render_checks
from tests.test_workloads import config
from tests.virtual_clock import run_virtual

PAYLOAD = {"model": "served", "messages": [{"role": "user", "content": "Tell a story"}],
           "temperature": 0, "max_tokens": 64, "stream": True, "logprobs": True, "top_logprobs": 0}


def entries(*pieces, ids=None):
    rows = [{"token": piece, "bytes": list(piece.encode()), "logprob": -.1} for piece in pieces]
    for row, token_id in zip(rows, ids or ()):
        row["id"] = token_id
    return rows


def reply(name, *pieces, reported=None, payload=PAYLOAD, text=None, workload=None, **changes):
    record = RequestRecord(**{
        "id": name, "target": "local", "fixture_id": "pack:story", "scenario": "pack_control",
        "check_ids": ["correctness"], "started_at": "now", "status": "completed", "valid": True, "sent": True,
        "finish_reason": "stop", "output": "".join(pieces) if text is None else text,
        "workload": {"case_id": "story", **(workload or {})}, **changes})
    record.answer_tokens = answer_tokens(record, payload, entries(*pieces) if reported is None else reported)
    return record


def compare(before, after):
    row, = compare_tokens(after, before)["rows"]
    return row


STORY = ("Once", " upon", " a", " time")


@pytest.mark.parametrize("after,status,position", [
    (STORY, "identical", None),
    (("Once", " upon", " the", " time"), "different", 3),
    (("Twice", " upon", " a", " time"), "different", 1),
    (STORY[:3], "different", 4),
    ((*STORY, "."), "different", 5),
    # The text is the same. The tokens are not.
    (("Once", " upon", " a t", "ime"), "different", 3),
])
def test_first_different_token(after, status, position):
    row = compare([reply("before", *STORY)], [reply("after", *after)])
    assert (row["status"], row["first_difference"], row["reason"]) == (status, position, None)
    assert (row["baseline"]["request_id"], row["current"]["request_id"]) == ("before", "after")
    assert row["current"]["length"] == len(after)


def broken(**changes):
    return {"reported": [], **changes}


@pytest.mark.parametrize("side", ["baseline", "current"])
@pytest.mark.parametrize("changes,reason", [
    (broken(), "logprobs_not_returned"),
    (broken(payload={**PAYLOAD, "logprobs": None}), "logprobs_not_requested"),
    (broken(status="failed", valid=False), "request_failed"),
    (broken(reported=[{"token": piece, "logprob": -.1} for piece in STORY]), "token_identity_missing"),
    (broken(reported=entries(*STORY[:2])), "token_data_incomplete"),
    (broken(reported=[None] * 4), "token_identity_missing"),
    (broken(reported=[{"bytes": [999]}] * 4), "token_identity_missing"),
    (broken(reported=entries("Once", " \ufffd", "\ufffd", "e"), completion_tokens=4), "token_identity_missing"),
    (broken(reported=entries(*STORY, ids=range(4))), "identity_differs"),
])
def test_missing_evidence_on_either_side_is_unknown(side, changes, reason):
    runs = {"baseline": [reply("before", *STORY)], "current": [reply("after", *STORY)]}
    runs[side] = [reply("broken", *STORY, **changes)]
    row = compare(runs["baseline"], runs["current"])
    assert (row["status"], row["reason"], row["first_difference"]) == ("unknown", reason, None)
    assert row["sides"] == ([] if reason == "identity_differs" else [side])


@pytest.mark.parametrize("changes,reason", [
    (broken(), "logprobs_not_returned"),
    (broken(reported=entries(*STORY[:2])), "token_data_incomplete"),
    (broken(payload={**PAYLOAD, "temperature": .7}, reported=entries(*STORY)), "temperature_not_zero"),
    (broken(payload={k: v for k, v in PAYLOAD.items() if k != "temperature"}, reported=entries(*STORY)),
     "temperature_not_zero"),
])
def test_equally_unusable_evidence_never_reads_as_identical(changes, reason):
    row = compare([reply("before", *STORY, **changes)], [reply("after", *STORY, **changes)])
    assert (row["status"], row["reason"], row["sides"]) == ("unknown", reason, ["baseline", "current"])


def test_matching_tokens_with_other_evidence_that_disagrees():
    before = reply("before", *STORY, completion_tokens=5)
    row = compare([before], [reply("after", *STORY, completion_tokens=7)])
    assert (row["status"], row["reason"]) == ("unknown", "token_counts_differ")
    row = compare([before], [reply("after", *STORY, completion_tokens=5, finish_reason="length")])
    assert (row["status"], row["reason"], row["first_difference"]) == ("different", "finish_reason_differs", None)
    # Counts prove these lists complete, but a server that strips spaces reports " 1" and "1" alike.
    row = compare([reply("before", "1", text=" 1", completion_tokens=1)], [reply("after", "1", completion_tokens=1)])
    assert (row["status"], row["reason"]) == ("unknown", "text_differs")


def test_ids_decide_over_equal_bytes_and_bytes_over_equal_ids():
    before = reply("before", *STORY, reported=entries(*STORY, ids=[1, 2, 3, 4]))
    row = compare([before], [reply("after", *STORY, reported=entries(*STORY, ids=[1, 2, 9, 4]))])
    assert (row["status"], row["first_difference"]) == ("different", 3)
    # llama.cpp reports only the last token's ID for a character made of several tokens.
    row = compare([reply("before", "a", "😀", reported=entries("a", "😀", ids=[1, 7]))],
                  [reply("after", "a", "🦀", reported=entries("a", "🦀", ids=[1, 7]))])
    assert (row["status"], row["first_difference"]) == ("different", 2)


@pytest.mark.parametrize("ending", ["", "<|im_end|>"])
def test_listing_the_stop_token_is_not_a_difference(ending):
    listed = reply("after", *STORY, reported=entries(*STORY, ending), completion_tokens=5)
    assert compare([reply("before", *STORY, completion_tokens=5)], [listed])["status"] == "identical"


def test_ids_without_text_need_a_matching_token_count():
    reported = [{"id": value, "logprob": -.1} for value in (5, 6, 7, 8, 2)]
    row = compare([reply("before", *STORY, reported=reported, completion_tokens=5)],
                  [reply("after", *STORY, reported=reported, completion_tokens=5)])
    assert row["status"] == "identical"
    assert reply("x", *STORY, reported=reported).answer_tokens.reason == "token_data_incomplete"
    assert reply("x", *STORY, reported=reported, completion_tokens=9).answer_tokens.reason == "token_data_incomplete"


@pytest.mark.parametrize("listed,counted", [
    (("Once", " a", " time"), 4), ((*STORY[:2], " time"), 4), (("Once", " a", " time", "<|im_end|>"), 4), (STORY[1:], 4),
])
def test_a_token_missing_from_the_list_is_unknown(listed, counted):
    whole, gap = (reply(name, *STORY, reported=entries(*pieces), completion_tokens=counted)
                  for name, pieces in (("whole", STORY), ("gap", listed)))
    for before, after, sides in ((whole, gap, ["current"]), (gap, whole, ["baseline"]), (gap, gap, ["baseline", "current"])):
        row = compare([before], [after])
        assert (row["status"], row["reason"], row["sides"]) == ("unknown", "token_data_incomplete", sides)


def test_reasoning_markers_do_not_make_the_list_incomplete():
    pieces = ("<think>", "two", "</think>", " 4", "<|im_end|>")
    record = reply("marked", reported=entries(*pieces), reasoning="two", text="4", completion_tokens=5)
    assert (record.answer_tokens.reason, record.answer_tokens.count) == (None, 5)


def test_token_id_field_decides_over_equal_bytes():
    def numbered(name, last):
        reported = [{**entry, "token_id": value} for entry, value in zip(entries(*STORY), (1, 2, 3, last))]
        return reply(name, *STORY, reported=reported)

    row = compare([numbered("before", 42)], [numbered("after", 84)])
    assert (row["status"], row["first_difference"]) == ("different", 4)
    assert compare([numbered("before", 42)], [numbered("after", 42)])["status"] == "identical"


def tool_reply(name, city, **changes):
    call = {"id": name, "type": "function", "function": {"name": "weather", "arguments": json.dumps({"city": city})}}
    return reply(name, "Checking", **{"finish_reason": "tool_calls", "tool_calls": [call], "completion_tokens": 9, **changes})


@pytest.mark.parametrize("finish", ["tool_calls", "stop", "length"])
def test_text_beside_a_tool_call_does_not_prove_the_call(finish):
    for city in ("Oslo", "Rome"):
        row = compare([tool_reply("before", "Rome", finish_reason=finish)], [tool_reply("after", city, finish_reason=finish)])
        assert (row["status"], row["reason"]) == ("unknown", "token_data_incomplete")


def test_tool_call_covered_by_the_token_list():
    covered = {"reported": entries("Checking", "<call>", "weather"), "completion_tokens": 3}
    before = tool_reply("before", "Rome", **covered)
    assert compare([before], [tool_reply("after", "Rome", **covered)])["status"] == "identical"
    row = compare([before], [tool_reply("after", "Oslo", **covered)])
    assert (row["status"], row["reason"]) == ("unknown", "text_differs")


@pytest.mark.parametrize("changes", [{"finish_reason": "function_call"}, {"refused": True}])
def test_text_beside_a_function_call_or_refusal_does_not_prove_the_reply(changes):
    record = reply("other", *STORY, completion_tokens=9, **changes)
    assert record.answer_tokens.reason == "token_data_incomplete"


@pytest.mark.parametrize("counts", [(4, 5), (5, 4), (None, 5, 4)])
def test_every_reply_count_is_checked(counts):
    varied = [reply(f"r{index}", *STORY, completion_tokens=count) for index, count in enumerate(counts)]
    steady = [reply("steady", *STORY, completion_tokens=4)]
    for before, after in ((steady, varied), (varied, steady)):
        row = compare(before, after)
        assert (row["status"], row["reason"]) == ("unknown", "token_counts_differ")


def test_reasoning_tokens_are_part_of_the_sequence():
    def reasoned(name, *thought):
        return reply(name, reported=entries(*thought, "4"), reasoning="".join(thought), text="4")

    row = compare([reasoned("before", "two", " plus")], [reasoned("after", "two", " and")])
    assert (row["status"], row["first_difference"]) == ("different", 2)


def test_variation_within_a_run_is_not_blamed_on_the_change():
    steady = [reply(f"s{index}", *STORY) for index in range(3)]
    varied = [reply("v0", *STORY), reply("v1", "Twice")]
    row = compare(steady, varied)
    assert (row["status"], row["reason"], row["sides"]) == ("unknown", "replies_vary", ["current"])
    assert (row["baseline"]["replies"], row["current"]["replies"]) == (3, 2)
    assert compare(steady, steady[:1])["status"] == "identical"
    assert compare(steady, [reply("a", *STORY), reply("b", *STORY, reported=[])])["reason"] == "logprobs_not_returned"


@pytest.mark.parametrize("changes", [
    {"payload": {**PAYLOAD, "messages": [{"role": "user", "content": "Tell a joke"}]}},
    {"payload": {**PAYLOAD, "max_tokens": 32}}, {"payload": {**PAYLOAD, "seed": 7}},
    {"payload": {**PAYLOAD, "stream": False}}, {"scenario": "pack_loaded"}, {"workload": {"concurrency": 4}},
])
def test_different_prompts_or_settings_are_not_compared(changes):
    compared = compare_tokens([reply("after", *STORY, **changes)], [reply("before", *STORY)])
    assert compared["rows"] == [] and compared["status"] == "unknown"
    assert compared["unmatched"] == {"baseline": 1, "current": 1}
    described = describe_token_comparison(compared)
    assert described["headline"] == "No prompts could be compared"
    assert "1 only in the baseline run, 1 only in the current run" in described["notes"][0]


def test_asking_for_different_evidence_still_matches_the_prompt():
    other = {key: value for key, value in PAYLOAD.items() if key != "logprobs"} | {
        "model": "renamed", "stream_options": {"include_usage": True}}
    row = compare([reply("before", *STORY)], [reply("after", *STORY, payload=other, reported=[])])
    assert (row["reason"], row["sides"]) == ("logprobs_not_requested", ["current"])


def test_older_report_says_which_run_to_repeat():
    before = reply("before", *STORY)
    before.answer_tokens = None
    described = describe_token_comparison(compare_tokens([reply("after", *STORY)], [before]))
    assert described["notes"] == ["Token data was not recorded in the baseline run. Rerun it with this Giraffe version."]


@pytest.mark.parametrize("change", [
    {"check_ids": ["load"]}, {"identity": "alice"}, {"scenario": "performance_evidence_probe"}])
def test_other_requests_are_ignored(change):
    record = reply("other", *STORY).model_copy(update=change)
    assert compare_tokens([record], [record]) is None


def token_report(name, *pieces, retention="all"):
    report = make_report(name, count=8)
    report.manifest["config"]["retention"] = retention
    for record in report.requests:
        record.sent, record.reasoning, record.output = True, "", "".join(pieces)
        record.answer_tokens = answer_tokens(record, PAYLOAD, entries(*pieces))
    return report


@pytest.mark.parametrize("retention", ["none", "failures"])
def test_retention_keeps_the_answer_but_not_the_position(retention):
    before, after = (_retained(token_report(name, *pieces, retention=retention)) for name, pieces in (
        ("before", STORY), ("after", (*STORY[:2], " the", " time"))))
    assert not any(_has_response(record) for record in before.requests)
    assert b" upon".hex() not in before.model_dump_json()
    comparison = compare_tokens(after.requests, before.requests)
    row, = comparison["rows"]
    assert (row["status"], row["reason"], row["sides"]) == ("different", "sequence_not_saved", ["baseline", "current"])
    assert "both runs did not keep every reply" in describe_token_comparison(comparison)["notes"][0]
    same = _retained(token_report("same", *STORY, retention=retention))
    assert compare(before.requests, same.requests)["status"] == "identical"
    # A live comparison still holds the current run's tokens, so only the baseline is missing.
    live = token_report("after", "Twice", retention=retention)
    assert compare(before.requests, live.requests)["sides"] == ["baseline"]


def test_storage_limit_can_evict_a_token_list():
    record = reply("one", *STORY, text="")
    record.answer_tokens = reply("two", *STORY).answer_tokens
    assert _has_response(record) and not _has_response(_without_response(record))


@pytest.mark.parametrize("after", [STORY, ("Twice",)], ids=["identical", "different"])
def test_tokens_never_change_the_verdict(after):
    before, current = token_report("before", *STORY), token_report("after", *after)
    measured = compare_baseline(current, before)
    assert measured.baseline["targets"][0].pop("token_comparison")["rows"]
    for record in (*before.requests, *current.requests):
        record.check_ids = ["serving"] if record.check_ids == ["load"] else record.check_ids
        record.answer_tokens = None
    control = compare_baseline(current, before)
    assert control.baseline["targets"][0].pop("token_comparison")["rows"] == []
    assert measured.baseline == control.baseline
    assert (measured.overall, measured.checks) == (control.overall, control.checks)


def measured_run(monkeypatch, answer, *, mode="logprob_healthy", retention="all", prompt="Tell a story", **options):
    """One saved question asked through the real client, stream parser and runner."""
    with monkeypatch.context() as patch, SimEndpoint(mode=mode, first_token_delay=.01) as endpoint:
        endpoint._answer = lambda question: answer if question == prompt else "ready"
        report = run_virtual(patch, run_suite(config(
            endpoint, checks=["correctness"], request_source="request_pack", retention=retention, max_memory_mb=0,
            request_options={"temperature": 0, **options}, request_pack={"version": 1, "cases": [{
                "fixture_id": "story", "messages": [{"role": "user", "content": prompt}],
                "scorer": "exact", "expected": answer}]})))
    return _retained(report)


def saved(report, folder):
    write_report(report, folder)
    return str(folder)


def compare_cli(capsys, before, after):
    """The exit code, text and JSON of ``giraffe compare``."""
    args = ["compare", after, "--baseline", before]
    capsys.readouterr()
    code = main(args)
    text = capsys.readouterr().out
    assert main([*args, "--output-format", "json"]) == code
    return code, text, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("after,status,position,line", [
    ("Once upon a time", "identical", None, "Identical · 4 tokens"),
    ("Once upon the time", "different", 3, "First difference at token 3 · 4 → 4 tokens"),
    ("Once upon a", "different", 3, "First difference at token 3 · 4 → 3 tokens"),
])
def test_two_measured_runs_agree_in_every_view(
        monkeypatch, tmp_path, capsys, local_tokenizer, after, status, position, line):
    before = measured_run(monkeypatch, "Once upon a time")
    current = measured_run(monkeypatch, after)
    record = next(record for record in current.requests if record.fixture_id == "pack:story")
    assert record.valid and record.output == after
    paths = saved(before, tmp_path / "before"), saved(current, tmp_path / "after")
    _, text, result = compare_cli(capsys, *paths)
    comparison = result["token_comparison"]["local"]
    assert comparison["rows"] and not any(comparison["unmatched"].values())
    for row in comparison["rows"]:
        assert (row["status"], row["first_difference"]) == (status, position)
    assert "Token comparison at temperature 0" in text and line in text

    write_report(compare_baseline(current, before), tmp_path / "compared")
    assert write_report_html(tmp_path / "compared").status == WRITTEN
    target, = page_payload((tmp_path / "compared" / "report.html").read_text())["detail"]["report"]["baseline"]["targets"]
    assert target["token_comparison"] == comparison


@pytest.mark.parametrize("changes,reason", [
    ({"mode": "logprob_missing", "logprobs": True, "top_logprobs": 0}, "logprobs_not_returned"),
    # The setup check found no token data, so later requests do not ask for it.
    ({"mode": "logprob_missing"}, "logprobs_not_requested"),
    ({"mode": "logprob_rejected"}, "logprobs_not_requested"),
    ({"logprobs": False}, "logprobs_not_requested"),
])
def test_server_without_token_data_is_unknown(monkeypatch, tmp_path, capsys, local_tokenizer, changes, reason):
    before = saved(measured_run(monkeypatch, "Once upon a time"), tmp_path / "before")
    after = saved(measured_run(monkeypatch, "Once upon a time", **changes), tmp_path / "after")
    _, text, result = compare_cli(capsys, before, after)
    rows = result["token_comparison"]["local"]["rows"]
    assert {(row["status"], row["reason"], *row["sides"]) for row in rows} == {("unknown", reason, "current")}
    assert "0 different" in text and "0 identical" in text


@pytest.mark.parametrize("damaged", [
    {"request_sha256": "x"}, {"request_sha256": "x", "reason": "unheard_of"},
    {"request_sha256": "x", "reason": "request_failed", "count": 3},
])
def test_damaged_token_evidence_is_a_clear_error(tmp_path, capsys, damaged):
    path = write_report(token_report("before", *STORY), tmp_path / "before")
    after = saved(token_report("after", *STORY), tmp_path / "after")
    raw = json.loads(path.read_text())
    raw["requests"][0]["answer_tokens"] = damaged
    path.write_text(json.dumps(raw))
    assert main(["compare", after, "--baseline", str(path)]) not in (0, 1, 2)
    assert "answer_tokens" in capsys.readouterr().err


def test_every_saved_reason_has_wording():
    saved_reasons = get_args(get_args(AnswerTokens.model_fields["reason"].annotation)[0])
    assert saved_reasons and set(saved_reasons) <= REASONS.keys()


def test_streamed_tool_calls_are_not_compared_by_their_text(monkeypatch, local_tokenizer):
    def run(city):
        def tool_call(self, payload, mode, output):
            def event(delta, tokens=None, finish=None):
                choice = {"index": 0, "delta": delta, "finish_reason": finish,
                          "logprobs": tokens and {"content": entries(*tokens)}}
                return "data", f"data: {json.dumps({'choices': [choice]})}\n\n".encode()

            yield "head", 200, [("Content-Type", "text/event-stream"), ("Connection", "close")]
            yield event({"content": "Checking"}, ["Checking"])
            if output == "Once upon a time":
                yield event({"tool_calls": [{"index": 0, "id": f"call-{city}", "type": "function", "function": {
                    "name": "weather", "arguments": json.dumps({"city": city})}}]})
            yield event({}, finish="tool_calls" if output == "Once upon a time" else "stop")
            yield "data", b"data: [DONE]\n\n"

        monkeypatch.setattr(_Scenario, "_logprobs", tool_call)
        return measured_run(monkeypatch, "Once upon a time")

    before, after = run("Rome"), run("Oslo")
    assert any(record.tool_calls for record in after.requests)
    rows = compare_tokens(after.requests, before.requests)["rows"]
    assert rows and {(row["status"], row["reason"]) for row in rows} == {("unknown", "token_data_incomplete")}


@pytest.mark.parametrize("changes", [{"prompt": "Tell a joke"}, {"seed": 7}, {"temperature": .5}])
def test_measured_runs_with_other_prompts_or_settings_do_not_match(
        monkeypatch, tmp_path, capsys, local_tokenizer, changes):
    before = saved(measured_run(monkeypatch, "Once upon a time"), tmp_path / "before")
    after = saved(measured_run(monkeypatch, "Once upon a time", **changes), tmp_path / "after")
    _, text, result = compare_cli(capsys, before, after)
    assert result["token_comparison"]["local"]["rows"] == []
    assert "No prompts could be compared" in text


def test_run_with_baseline_prints_the_comparison(monkeypatch, local_tokenizer):
    from giraffe.summary_text import token_comparison_lines

    before = measured_run(monkeypatch, "Once upon a time", retention="failures")
    current = measured_run(monkeypatch, "Once upon the time")
    target, = api_report(compare_baseline(current, before))["baseline"]["targets"]
    lines = token_comparison_lines(target["token_comparison"], "local")
    assert any("Different · position not saved · 4 → 4 tokens" in line for _, line in lines)
    assert any("the baseline run did not keep every reply" in line for _, line in lines)


@pytest.mark.realtime(reason="Runs the browser's result code in Node.")
def test_browser_shows_the_same_rows_without_a_verdict_colour():
    records = [reply("a", *STORY), reply("b", *STORY, payload={**PAYLOAD, "seed": 1}, workload={"case_id": "<b>odd</b>"}),
               reply("c", *STORY, payload={**PAYLOAD, "seed": 2}, reported=[])]
    after = [records[0], reply("b2", "Twice", payload={**PAYLOAD, "seed": 1}, workload={"case_id": "<b>odd</b>"}), records[2]]
    comparison = describe_token_comparison(compare_tokens(after, records))
    run_render_checks("const comparison=" + json.dumps(comparison) + r""";
const page=token_comparison=>detail(report([check('correctness','pass')],
  {baseline:{status:'inconclusive',summary:'',targets:[{target:'local',checks:[],token_comparison}]}}));
const html=page(comparison),section=html.slice(html.indexOf('token-comparison'));
assert(html.includes('Token comparison at temperature 0'));
assert(html.includes('1 different, 1 unknown, 1 identical'));
for(const row of comparison.rows)assert(section.includes(row.result));
assert(!html.includes('<b>odd</b>')&&html.includes('&lt;b&gt;odd&lt;/b&gt;'));
assert(!page(null).includes('Token comparison at temperature 0'));
assert(html.includes('No check-level measurements were compared.'));
assert(page({...comparison,rows:comparison.rows.filter(row=>row.status==='unknown')}).includes('No measurements were compared.'));
""")
