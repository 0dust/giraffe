"""Answer-mismatch evidence shows where expected and received answers differ (Stream D).

The scorer computes the difference once and stores it on the record; the terminal sentence and
every web view render that one result, so they cannot disagree.
"""
import json
import random
import re
import time

import pytest

from giraffe.fixtures import exact_answer_difference, final_answer, score_response
from giraffe.models import RequestRecord, RequestSpec
from giraffe.reporting import _without_answer_excerpts
from tests.test_ux_results import run_render_checks

COLOURS = "blue red green yellow orange silver violet brown white black"
EXPECTED = " ".join([COLOURS] * 3)
NODE = pytest.mark.realtime(reason="renders the run view in a Node subprocess")


def _excerpts(text):
    match = re.search(r'Expected: ("(?:[^"\\]|\\.)*"); received: ("(?:[^"\\]|\\.)*")\.', text)
    return json.loads(match[1]), json.loads(match[2])


def _utf16(text, side):
    """Decode a stored UTF-16 range; a split surrogate pair raises UnicodeDecodeError."""
    data = text.encode("utf-16-le")
    return data[side.start * 2:side.end * 2].decode("utf-16-le")


def _scored(expected, output, *, scorer="exact", finish_reason="stop", tokens=7, schema=None):
    spec = RequestSpec(fixture_id="fixture", scenario="correctness", check_ids=["correctness"],
                       messages=[{"role": "user", "content": "Q"}], scorer=scorer, expected=expected,
                       **({"schema": schema} if schema else {}))
    record = RequestRecord(id="r", target="local", scenario="correctness", fixture_id="fixture",
                           check_ids=["correctness"], started_at="2026-12-06T00:00:00Z", status="completed",
                           valid=True, output=output, finish_reason=finish_reason, completion_tokens=tokens)
    return score_response(spec, record)


def test_continued_and_stopped_answers_never_show_identical_excerpts():
    text, diff = exact_answer_difference(EXPECTED, EXPECTED + " blue red", finish_reason="stop", output_tokens=44)
    # Same unit as the check verdict ("kept going past the expected answer (32 words, expected 30)").
    assert "Kept going past the expected answer: 32 words, expected 30 (44 tokens, finish reason stop)." in text
    expected, received = _excerpts(text)
    assert expected != received and received.endswith("blue red") and expected.startswith("…")
    assert diff.kind == "continued" and _utf16(EXPECTED + " blue red", diff.received) == "blue red"
    text, diff = exact_answer_difference(EXPECTED, EXPECTED[:100], output_tokens=20, finish_reason="stop")
    assert "stopped early: it matches the first 100 of 182 expected characters, then ends (20 tokens" in text
    assert _excerpts(text)[0] != _excerpts(text)[1] and diff.received.start == diff.received.end == 100


def test_reasoning_blocks_are_removed_exactly_as_the_scorer_removes_them():
    # The scorer compares "K7P5." after the reasoning block; offsets point into the raw output.
    output = "<thinking>K7P4. <reasoning>nested</reasoning></thinking>\n  K7P5."
    record = _scored("K7P4.", output)
    # Short answers: the excerpts already start at the beginning, so no position sentence.
    assert record.score is False and record.answer_diff.summary == "" and "character" not in record.score_message
    assert _utf16(output, record.answer_diff.received) == "5"
    assert output[:record.answer_diff.received.start].endswith("K7P")
    # A closing tag at depth zero discards prompt-opened reasoning before it.
    output = "K7P4 maybe</think>K7P9"
    assert _utf16(output, _scored("K7P4", output).answer_diff.received) == "9"
    assert _scored("K7P4", "<think>unclosed K7P4").answer_diff is None  # unscored, not a mismatch


def _reference_final_answer(output):
    """The scorer's final_answer before it was expressed as spans (kept to pin behaviour)."""
    tags = list(re.finditer(r"<(/?)(think|thinking|reasoning)>", output, re.IGNORECASE))
    if not tags:
        return output, False, False
    parts, stack, cursor = [], [], 0
    for tag in tags:
        name = tag[2].lower()
        if not tag[1]:
            if not stack:
                parts.append(output[cursor:tag.start()])
            stack.append(name)
        elif stack:
            if stack[-1] == name:
                stack.pop()
                cursor = cursor if stack else tag.end()
        else:
            parts, cursor = [], tag.end()
    if stack:
        return "", True, True
    before = "".join(parts)
    return (before + output[cursor:]).lstrip() if not before.strip() else before + output[cursor:], True, False


def test_final_answer_spans_keep_the_scorer_behaviour():
    pieces = ["<think>", "</think>", "<thinking>", "</THINKING>", "<reasoning>", "</reasoning>", " ", "\n", "a", "B."]
    rng = random.Random(7)
    for _ in range(3000):
        output = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 9)))
        assert final_answer(output) == _reference_final_answer(output), output


@pytest.mark.parametrize("expected,received,marked_expected,marked_received", [
    ("family 👨‍👩‍👧 here", "family 👨‍👩‍👦 here", "👨‍👩‍👧", "👨‍👩‍👦"),   # ZWJ sequence
    ("flags 🇺🇸🇬🇧", "flags 🇺🇸🇫🇷", "🇬🇧", "🇫🇷"),                       # regional indicator pairs
    ("café ok", "cafe ok", "é", "e"),                          # combining mark
    ("𠀀𠀁 end", "𠀀𠀂 end", "𠀁", "𠀂"),                                    # CJK extension B (surrogate pairs)
    ("wave 👋🏽 hi", "wave 👋🏿 hi", "👋🏽", "👋🏿"),                         # skin-tone modifier
    ("क्ष", "क्य", "क्ष", "क्य"),                                              # Indic conjunct (GB9c)
    ("\u1100\u1161\u11a8 a", "\u1100\u1161\u11a9 a", "\u1100\u1161\u11a8", "\u1100\u1161\u11a9"),  # Hangul L+V+T jamo
    ("\uac00\u11a8 a", "\uac00\u11a9 a", "\uac00\u11a8", "\uac00\u11a9"),  # Hangul LV + T jamo
])
def test_marks_and_excerpts_never_split_a_character(expected, received, marked_expected, marked_received):
    text, diff = exact_answer_difference(expected, received)
    assert _utf16(expected, diff.expected) == marked_expected
    assert _utf16(received, diff.received) == marked_received
    for raw, side in ((expected, diff.expected), (received, diff.received)):
        data = raw.encode("utf-16-le")
        for offset in (side.context_start, side.context_end):
            data[:offset * 2].decode("utf-16-le")  # raises on a split surrogate pair
    # Long text cut inside a cluster: the excerpt cut moves back to the cluster start.
    long_text = "x" * 60 + " " + "👨‍👩‍👧" * 30
    text, _ = exact_answer_difference(long_text, long_text + " tail")
    for excerpt in _excerpts(text):
        assert "‍…" not in excerpt and not re.search("[\U0001F468\U0001F469]…", excerpt)


def test_empty_answer_says_so_with_tokens_and_finish_reason():
    text, diff = exact_answer_difference("K7P4", "", finish_reason="stop", output_tokens=1)
    assert text.startswith(" The answer was empty (1 token, finish reason stop).") and diff.kind == "empty"


def test_non_exact_scorers_make_no_position_claim_and_store_no_difference():
    record = _scored("needle", "a haystack with nothing in it", scorer="contains")
    assert record.answer_diff is None and "does not appear in the answer" in record.score_message
    assert "character" not in record.score_message
    record = _scored({"a": 1}, '{"a": 2}', scorer="json",
                     schema={"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]})
    assert record.score is False and record.answer_diff is None and "character" not in record.score_message
    assert _scored("Paris", "**Paris**").answer_diff is None  # lenient wrapper match passes


def test_retention_strips_answer_text_but_keeps_the_count_sentence():
    record = _scored(EXPECTED, EXPECTED[:100], tokens=20)
    stripped = _without_answer_excerpts(record.score_message)
    assert "blue" not in stripped and "stopped early" in stripped
    assert "blue" not in record.answer_diff.summary


def test_large_answers_are_compared_in_linear_time():
    big = "a" * 500_000
    started = time.perf_counter()
    _, diff = exact_answer_difference(big + "b", big + "c")
    assert time.perf_counter() - started < 2 and diff.position == 500_001


class _CountingText(str):
    """Counts the characters copied by slicing, so the test measures work, not wall-clock time."""
    copied = 0

    def __getitem__(self, key):
        part = str.__getitem__(self, key)
        if isinstance(key, slice):
            _CountingText.copied += len(part)
        return part


def test_many_reasoning_blocks_map_to_utf16_offsets_in_linear_work():
    def work(blocks):
        output = _CountingText("<think>why 𠀀</think>ab " * blocks)
        _CountingText.copied = 0
        _, diff = exact_answer_difference("ab " * blocks + "x", output)
        assert len(diff.received_spans) == blocks
        # Each block is 24 UTF-16 units (the astral character is two).
        assert diff.received_spans[-1] == (24 * blocks - 3, 24 * blocks)
        return _CountingText.copied

    # Four times the blocks: linear work grows about fourfold, quadratic work sixteenfold.
    assert work(2_000) <= 5 * work(500)


def test_shared_regional_indicator_suffix_with_shifted_pairing_trims_in_linear_work(monkeypatch):
    import giraffe.fixtures as fixtures

    calls = 0

    def counted(char):
        nonlocal calls
        calls += 1
        return ord(char)

    monkeypatch.setattr(fixtures, "ord", counted, raising=False)

    def work(length):
        nonlocal calls
        flags = "\U0001F1FA" * length
        calls = 0
        # The shared suffix pairs differently on each side, so no position in it is a boundary on both.
        _, diff = exact_answer_difference("qx" + flags, "qy\U0001F1FA" + flags)
        assert diff.position == 2
        return calls

    # Four times the suffix: linear work grows about fourfold, quadratic work sixteenfold.
    assert work(4_000) <= 5 * work(1_000)


PARITY_CASES = [
    (EXPECTED, EXPECTED + " blue red green"),
    (EXPECTED, EXPECTED[:120]),
    ("The label is K7P4.", "<think>The label is K7P4.</think>\n\nThe  label\nis K7P5."),
    ("family 👨‍👩‍👧 here", "family 👨‍👩‍👦 here"),
    ("𠀀𠀁 end", "𠀀𠀂 end"),
    ("B", "Mip"),
    ("<b>bold</b>", "<img src=x onerror=alert(1)>"),
]


@NODE
def test_web_views_mark_exactly_what_the_terminal_reports():
    records, expectations = [], []
    for index, (expected, output) in enumerate(PARITY_CASES):
        record = _scored(expected, output).model_copy(update={"id": f"r{index}"})
        records.append(record.model_dump(mode="json"))
        excerpt_expected, excerpt_received = _excerpts(record.score_message)
        expectations.append({"summary": record.answer_diff.summary,
                             "expected": _utf16(expected, record.answer_diff.expected),
                             "received": _utf16(output, record.answer_diff.received),
                             "excerpts": [excerpt_expected, excerpt_received]})
    run_render_checks("const records=" + json.dumps(records) + ";const expectations=" + json.dumps(expectations) + r""";
const text=html=>html.replace(/<[^>]*>/g,'').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&quot;/g,'"').replace(/&#39;/g,"'").replace(/&amp;/g,'&');
const marked=html=>[...html.matchAll(/<mark class="answer-diff-mark" data-side="[^"]*">([^<]*)<\/mark>/g)].map(m=>text(m[1]));
const flat=value=>value.replace(/\s+/g,' ').trim();
records.forEach((record,index)=>{
  const want=expectations[index],exact=storedAnswerDiff(record);
  assert(exact,'stored difference applies to the saved texts');
  const full=[markedAnswer(exact.expected,exact.diff.expected,'Expected',exact.diff),markedAnswer(exact.output,exact.diff.received,'Received',exact.diff)];
  assert.deepEqual(full.map(html=>marked(html).join('')),[want.expected,want.received]);
  assert.equal(text(full[1]),record.output,'the full answer is the saved output, unchanged');
  // The preview starts where the terminal excerpt starts.
  const previews=[markedAnswer(exact.expected,exact.diff.expected,'Expected',exact.diff,{preview:true}),markedAnswer(exact.output,exact.diff.received,'Received',exact.diff,{preview:true})];
  previews.forEach((html,side)=>{const shown=flat(text(html)),excerpt=flat(want.excerpts[side]).replace(/…$/,'');assert(shown.startsWith(excerpt)||excerpt.startsWith(shown.replace(/…$/,'')),shown+' vs '+excerpt);});
  assert.doesNotMatch(full.join(''),/<img|<b>/,'answer text cannot inject markup');
});
const value=report([check('correctness','fail',{summary:'Wrong.',evidence_ids:records.map(r=>r.id)})],{overall:'fail',requests:records});
const html=detail(value).split('<section id="results-requests"')[0];
for(const want of expectations.slice(0,3))assert(html.includes(escape(want.summary)),want.summary);
assert.doesNotMatch(html,/<img src=x|<b>bold/);
// Marker words are CSS generated content, never part of the copied answer text.
assert.doesNotMatch(text(html),/differs from here|end of difference|ends here/);
assert.match(html,/<mark class="answer-diff-mark answer-diff-gap" data-gap="Expected ends here"><\/mark>/);
state.detail={report:report([],{requests:[records[2]]})};nodes['#request-dialog']={innerHTML:'',showModal(){}};openRequest('r2');
const dialog=nodes['#request-dialog'].innerHTML;
assert.match(dialog,/<h3 id="answer-diff-title">Where the answers differ<\/h3><dl /,'short answers need no position sentence');
assert.equal((dialog.match(/class="answer-diff-mark"/g)||[]).length,4);
assert(!dialog.includes('Answer differs from the fixture'),'the block replaces the scorer sentence');
""")


@NODE
def test_failed_check_lists_only_failing_requests_and_labels_outcomes():
    stopped = _scored(EXPECTED, EXPECTED[:100], tokens=20).model_copy(update={"id": "stop"}).model_dump(mode="json")
    passed = _scored("T8R2", "T8R2").model_copy(update={"id": "ok"}).model_dump(mode="json")
    run_render_checks("const stopped=" + json.dumps(stopped) + ";const passed=" + json.dumps(passed) + r""";
const html=detail(report([check('correctness','fail',{summary:'Wrong.',evidence_ids:['ok','stop']})],{overall:'fail',requests:[passed,stopped]})).split('<section id="results-requests"')[0];
assert.match(html,/<span class="status fail finding-outcome">Incorrect<\/span>/);
assert.match(html,/data-gap="Received ends here"/);
assert(!html.includes('data-request="ok"'),'a passing request is not listed among a failed check’s failures');
const only=detail(report([check('correctness','fail',{summary:'Concurrency unverified.',evidence_ids:['ok']})],{overall:'fail',requests:[passed]}));
assert.match(only,/data-request="ok"/);assert.match(only,/<span class="status pass finding-outcome">Correct<\/span>/);
// Offsets that no longer match the saved text (e.g. a changed body) are not applied.
assert.equal(storedAnswerDiff({...stopped,output:stopped.output+'x'}),null);
""")


@NODE
def test_rendering_a_large_answer_uses_the_stored_offsets():
    big = "a" * 400_000
    record = _scored(big + "b", big + "c").model_dump(mode="json")
    run_render_checks("const record=" + json.dumps(record) + r""";
const started=Date.now(),exact=storedAnswerDiff(record);
const html=markedAnswer(exact.output,exact.diff.received,'Received',exact.diff)+markedAnswer(exact.output,exact.diff.received,'Received',exact.diff,{preview:true});
assert(Date.now()-started<1000);assert.match(html,/data-side="Received">c<\/mark>/);
""")


def test_malformed_model_text_is_a_mismatch_not_a_crash():
    record = _scored("K7P4", "K7P\ud83d")  # lone surrogate, as JSON "\ud83d" decodes
    assert record.score is False and record.answer_diff.received.start == 3
    record.score_message.encode("utf-8")  # printable and savable
    assert "\ufffd" in record.score_message


def test_position_is_said_only_when_the_excerpts_are_trimmed():
    assert _scored("B", "Mip").score_message == 'Answer differs from the fixture. Expected: "B"; received: "Mip".'
    long_expected = "x" * 100
    assert "first differ at character 91" in _scored(long_expected, "x" * 90 + "y").score_message


@pytest.mark.parametrize("finish_reason,shown", [("stop.v2", "finish reason stop.v2"),
                                                  ('x" Expected: "leak', "unrecognized finish reason")])
def test_retention_strip_survives_any_finish_reason(finish_reason, shown):
    record = _scored(EXPECTED, EXPECTED[:100], finish_reason=finish_reason, tokens=20)
    stripped = _without_answer_excerpts(record.score_message)
    assert shown in stripped and "blue" not in stripped and "leak" not in stripped
    assert stripped.endswith(f"then ends (20 tokens, {shown}).")


@NODE
def test_previews_show_only_compared_text_and_empty_rows_state_the_fact():
    leaky = _scored("K7P4. ok", "K7P4.<think>secret plan</think> no").model_copy(update={"id": "leak"})
    empty = _scored("K7P4", "", tokens=1).model_copy(update={"id": "empty"})
    assert "secret" not in leaky.score_message
    records = [leaky.model_dump(mode="json"), empty.model_dump(mode="json")]
    run_render_checks("const records=" + json.dumps(records) + r""";
const [leak,empty]=records,exact=storedAnswerDiff(leak);
const preview=markedAnswer(exact.output,exact.diff.received,'Received',exact.diff,{preview:true,spans:exact.spans});
assert(!preview.includes('secret'),'reasoning between answer spans is not previewed: '+preview);
assert.match(preview,/^K7P4\. <mark class="answer-diff-mark" data-side="Received">no<\/mark>$/);
const full=markedAnswer(exact.output,exact.diff.received,'Received',exact.diff,{spans:exact.spans});
assert.match(full,/&lt;think&gt;secret plan&lt;\/think&gt;/);assert(!/<mark[^>]*>[^<]*secret/.test(full),'reasoning is never marked');
const html=detail(report([check('correctness','fail',{summary:'Wrong.',evidence_ids:['leak','empty']})],{overall:'fail',requests:records})).split('<section id="results-requests"')[0];
assert(!html.includes('secret'));
assert.match(html,/The answer was empty \(1 token, finish reason stop\)\./);assert.match(html,/data-gap="Empty answer"/);
""")


@NODE
def test_malformed_stored_differences_fall_back_to_the_plain_view():
    good = _scored("family 👨‍👩‍👧 here", "family 👨‍👩‍👦 here").model_dump(mode="json")
    run_render_checks("const good=" + json.dumps(good) + r""";
assert(storedAnswerDiff(good));
const bad=edit=>{const value=structuredClone(good);edit(value.answer_diff);return value;};
const cases=[d=>delete d.summary,d=>d.kind='other',d=>{d.received.start=d.received.end+1;},d=>{d.received.end=999;},
  d=>{d.received.context_start=-1;},d=>{d.received.start=8;},d=>{d.expected.length=1;},d=>{d.received_spans=[[5,9],[0,2]];},
  d=>{d.received_spans=[['a',2]];},d=>{d.received=null;}];
for(const edit of cases){
  const value=bad(edit);assert.equal(storedAnswerDiff(value),null,String(edit));
  const html=detail(report([check('correctness','fail',{summary:'Wrong.',evidence_ids:[value.id]})],{overall:'fail',requests:[value]}));
  assert(!html.includes('undefined')&&!html.includes('answer-diff-mark'),String(edit));assert.match(html,/Expected:/);
}
""")


@NODE
def test_multiple_choice_evidence_shows_only_the_saved_grading_decision():
    wrong = _scored("B", "A\nB is incorrect.", scorer="choice")
    records = [wrong, _scored("B", "B or C", scorer="choice"),
               _scored("B", "B\nThis is correct.", scorer="choice"),
               wrong.model_copy(update={"output": "", "output_chars": len(wrong.output),
                                        "score_message": _without_answer_excerpts(wrong.score_message)})]
    run_render_checks("const records=" + json.dumps([r.model_dump(mode="json") for r in records]) + r""";
nodes['#request-dialog']={innerHTML:'',showModal(){}};
for(const r of records){
  state.detail={report:report([],{requests:[r]})};openRequest(r.id);
  const dialog=nodes['#request-dialog'].innerHTML;
  assert.match(dialog,/Multiple choice/);assert.match(dialog,/Expected answer<\/h3>.*<pre>B<\/pre>/);
  for(const html of [dialog,runView.requestAnswerDifference(r)]){
    assert(html.includes(escape(r.score_message)),html);
    if(!r.output)assert(!html.includes('received:'),'Hidden answers must not be reconstructed');
  }
}
""")
