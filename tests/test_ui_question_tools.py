"""Saved questions with tool messages: editor, stack details, question list and results."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from giraffe.models import RunConfig
from tests.test_ui_question_navigation import navigation_browser
from tests.test_ux_catalogue import browser_logic
from tests.test_ux_results import run_render_checks

pytestmark = pytest.mark.realtime(reason="runs the UI harness in a Node subprocess")
STATIC = Path(__file__).parents[1] / "src/giraffe/static"
ARGUMENTS = '{"order_id": "A1",  "note": "café 📦"}'
TOOL_QUESTION = {
    "fixture_id": "refund",
    "messages": [
        {"role": "system", "content": "You are a support agent for 🛍️ Shop. Réponds brièvement."},
        {"role": "user", "content": "Where is my refund for order A1? 👩‍👩‍👧"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_order", "arguments": ARGUMENTS}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"order_id":"A1","status":"refunded"}'},
        {"role": "user", "content": "Summarise it for me."},
    ],
    "tools": [{"type": "function", "function": {
        "name": "get_order", "description": "Look up an order",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                        "access_token": {"type": "string"}}},
    }}],
    "scorer": "contains", "expected": "refunded", "weight": 1,
}
PLAIN_QUESTION = {"fixture_id": "plain", "messages": [{"role": "user", "content": "Capital of France?"}],
                  "scorer": "exact", "expected": "Paris", "weight": 1}


def tool_editor(body, config):
    """Run `body` in the question editor harness, with helpers to read which call a result answers."""
    return navigation_browser(r"""
const editor=()=>document.querySelector('#dataset-example-form');
const answers=(form,index)=>{const select=form.elements[`message_${index}_tool_call_id`];return select.querySelectorAll('option').find(option=>option.getAttribute('value')===select.value)?.textContent;};
const openQuestion=async id=>{renderNew();await click('manage-questions');
 await listeners.click({target:document.querySelectorAll('[data-action="edit-example"]').find(node=>datasetCases()[Number(node.dataset.caseIndex)].fixture_id===id),preventDefault(){}});return editor();};
const press=(action,index)=>listeners.click({target:document.querySelectorAll(`[data-action="${action}"]`).find(node=>node.dataset.messageIndex===String(index)),preventDefault(){}});
const save=async()=>{await submit(editor());await until(()=>state.setupWorkspace?.view==='questions');};
const pick=(index,label)=>{const select=editor().elements[`message_${index}_tool_call_id`];change(select,select.querySelectorAll('option').find(option=>option.textContent===label).getAttribute('value'));};
""" + body, config)


def compact_len(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def tool_config():
    return RunConfig(
        targets=[{"name": "local", "url": "http://localhost/v1", "model": "test"}],
        checks=["correctness"], request_source="request_pack",
        request_pack={"version": 1, "cases": [json.loads(json.dumps(TOOL_QUESTION)), PLAIN_QUESTION]},
    )


def stack_from_js(case):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to compute stack details")
    script = ("const m=await import(" + json.dumps((STATIC / "form-config.mjs").as_uri()) + ");"
              "console.log(JSON.stringify(m.stackDetails(" + json.dumps(case) + ")));")
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_stack_rows_match_the_cli_word_for_word():
    from tests.test_question_tools import STACK_ROWS, STACK_ROWS_QUESTION

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to compute stack rows")
    script = ("const m=await import(" + json.dumps((STATIC / "form-config.mjs").as_uri()) + ");"
              "const item=" + json.dumps(STACK_ROWS_QUESTION) + ";const d=m.stackDetails(item);"
              "console.log(JSON.stringify(d.messages.map((row,i)=>m.stackRowText(row,item.messages[i]))));")
    result = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == STACK_ROWS


def test_stack_details_match_the_cli_formula_and_python_helper():
    js = stack_from_js(TOOL_QUESTION)
    expected = [len(message.get("content") or "") + (compact_len(message["tool_calls"]) if message.get("tool_calls") else 0)
                for message in TOOL_QUESTION["messages"]]
    assert [row["chars"] for row in js["messages"]] == expected
    # Code points, not UTF-16 units or bytes: the family emoji is 5 code points.
    assert js["messages"][1]["chars"] == len("Where is my refund for order A1? 👩‍👩‍👧") == 38
    assert js["tools"] == {"count": 1, "chars": compact_len(TOOL_QUESTION["tools"]), "names": ["get_order"]}
    assert [row["label"] for row in js["messages"]] == ["System", "User", "Assistant tool call", "Tool result", "User"]
    assert js["messages"][2]["tool_names"] == ["get_order"]
    assert (js["messages"][3]["answers_call"], js["messages"][3]["answers_tool"]) == ("call_1", "get_order")
    assert js["uses_tools"] is True and js["fixture_id"] == "refund"
    assert stack_from_js(PLAIN_QUESTION)["uses_tools"] is False

    question_stack = pytest.importorskip("giraffe.question_stack")
    from giraffe.models import RequestPackCase
    python = question_stack.stack_details(RequestPackCase.model_validate(TOOL_QUESTION))
    assert js == json.loads(json.dumps(python))
    assert question_stack.message_chars(TOOL_QUESTION["messages"][2]) == js["messages"][2]["chars"]
    assert question_stack.tools_chars(TOOL_QUESTION["tools"]) == js["tools"]["chars"]


def test_editor_shows_stack_rows_and_saves_a_tool_question_unchanged():
    result = tool_editor(r"""
renderNew();await click('manage-questions');
const row=document.querySelector('.question-table tbody tr');
assert.match(row.textContent,/5 messages · uses tools/);
assert.doesNotMatch(row.textContent,/null|undefined/);
await click('edit-example');
const form=document.querySelector('#dataset-example-form');
const rows=form.querySelectorAll('.stack-row').map(node=>node.textContent);
const tools=form.querySelector('[data-stack-tools]').textContent;
const closed=form.querySelectorAll('.stack-message').every(node=>!node.open);
assert.equal(form.elements.message_2_call_0_arguments.value,ARGS);
assert.equal(answers(form,3),'call_1 · get_order');
const before=JSON.stringify(state.config.request_pack.cases[0]);
await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
const sent=requests.at(-1).body.request_pack.cases[0];
console.log(JSON.stringify({rows,tools,closed,before,after:JSON.stringify(state.config.request_pack.cases[0]),sent}));
""".replace("ARGS", json.dumps(ARGUMENTS)), tool_config())
    messages = TOOL_QUESTION["messages"]
    quoted = lambda text: f'"{text[:60]}{"…" if len(text) > 60 else ""}"'  # noqa: E731
    assert result["rows"] == [
        f'[0] System · {len(messages[0]["content"])} chars · {quoted(messages[0]["content"])}',
        '[1] User · 38 chars · "Where is my refund for order A1? 👩‍👩‍👧"',
        f'[2] Assistant tool call · {compact_len(messages[2]["tool_calls"])} chars · get_order (call_1)',
        '[3] Tool result · 37 chars · answers call_1 (get_order) · "{"order_id":"A1","status":"refunded"}"',
        '[4] User · 20 chars · "Summarise it for me."',
    ]
    assert result["tools"] == f"Tools · 1 tool · {compact_len(TOOL_QUESTION['tools'])} chars · get_order"
    assert result["closed"], "Tool stacks open as a compact list; clicking a row shows the full message"
    before, after, sent = (json.loads(result[key]) if isinstance(result[key], str) else result[key]
                           for key in ("before", "after", "sent"))
    for saved in (after, sent):
        assert json.dumps(saved["messages"]) == json.dumps(before["messages"])
        assert json.dumps(saved["tools"]) == json.dumps(before["tools"])
    assert sent["messages"][2]["content"] is None
    assert sent["messages"][2]["tool_calls"][0]["function"]["arguments"] == ARGUMENTS


def test_editor_builds_tool_call_result_and_tools_and_sizes_follow_typing():
    result = tool_editor(r"""
renderNew();await click('manage-questions');
const edit=document.querySelectorAll('[data-action="edit-example"]').find(node=>datasetCases()[Number(node.dataset.caseIndex)].fixture_id==='plain');
await listeners.click({target:edit,preventDefault(){}});
let form=document.querySelector('#dataset-example-form');
assert(form.querySelector('.stack-message').open,'Questions without tools keep their fields open');
assert.equal(form.querySelector('.stack-row').textContent,'[0] User · 18 chars · "Capital of France?"');
type(form.elements.message_0_content,'Où est 📦?');
assert.equal(form.querySelector('.stack-row').textContent,'[0] User · 9 chars · "Où est 📦?"');
await click('add-message');form=document.querySelector('#dataset-example-form');
change(form.elements.message_1_role,'assistant_tool_call');form=document.querySelector('#dataset-example-form');
assert.equal(form.elements.message_1_call_0_id.value,'call_1');
type(form.elements.message_1_call_0_name,'track');type(form.elements.message_1_call_0_arguments,'{"id": 7}');
await click('add-message');form=document.querySelector('#dataset-example-form');
change(form.elements.message_2_role,'tool');form=document.querySelector('#dataset-example-form');
assert.equal(answers(form,2),'call_1 · track');
type(form.elements.message_2_content,'shipped');
type(form.elements.message_1_call_0_id,'call_x');
assert.equal(answers(form,2),'call_x · track','Renaming a call keeps its result linked');
await click('add-message');form=document.querySelector('#dataset-example-form');type(form.elements.message_3_content,'Thanks');
await click('add-offered-tool');form=document.querySelector('#dataset-example-form');
type(form.elements.offered_tool_0_name,'track');type(form.elements.offered_tool_0_parameters,'{"type":"object"}');
const rows=form.querySelectorAll('.stack-row').map(node=>node.textContent),tools=form.querySelector('[data-stack-tools]').textContent;
type(form.elements.message_1_call_0_arguments,'{not json');
await submit(form);
const error=document.querySelector('#dataset-error').textContent,sentBefore=requests.length;
type(form.elements.message_1_call_0_arguments,'{"id": 7}');
await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
const saved=state.config.request_pack.cases.find(item=>item.fixture_id==='plain');
console.log(JSON.stringify({rows,tools,error,sentBefore,saved}));
""", tool_config())
    call = [{"id": "call_x", "type": "function", "function": {"name": "track", "arguments": '{"id": 7}'}}]
    assert result["rows"][1] == f'[1] Assistant tool call · {compact_len(call)} chars · track (call_x)'
    assert result["rows"][2] == '[2] Tool result · 7 chars · answers call_x (track) · "shipped"'
    tools = [{"type": "function", "function": {"name": "track", "parameters": {"type": "object"}}}]
    assert result["tools"] == f"Tools · 1 tool · {compact_len(tools)} chars · track"
    assert result["error"] == "Message [1]: inputs for tool call call_x must be valid JSON. Use {} for no inputs."
    saved = result["saved"]
    assert saved["messages"] == [
        {"role": "user", "content": "Où est 📦?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_x", "type": "function", "function": {"name": "track", "arguments": '{"id": 7}'}}]},
        {"role": "tool", "content": "shipped", "tool_call_id": "call_x"},
        {"role": "user", "content": "Thanks"},
    ]
    assert saved["tools"] == [{"type": "function", "function": {"name": "track", "parameters": {"type": "object"}}}]


def test_plain_question_save_keeps_its_exact_shape_without_tools_key():
    browser_logic(r"""
const previous={fixture_id:'plain',messages:[{role:'user',content:'Hi'}],scorer:'exact',expected:'Hello',weight:1,options:{},max_tokens:null};
const values=new FormData();
for(const [key,value] of Object.entries({example_id:'plain',message_count:'1',message_0_origin:'0',message_0_role:'user',message_0_content:'Hi',offered_tool_count:'0',example_scorer:'exact',example_expected:'Hello',example_weight:'1',example_max_tokens:'',example_options:'{}'}))values.set(key,value);
const item=datasetCaseFromValues(previous,values);
assert.deepEqual(item.messages,[{role:'user',content:'Hi'}]);assert(!Object.hasOwn(item,'tools'));
const withTools={...previous,tools:[{type:'function',function:{name:'a'}}]};
assert(!Object.hasOwn(datasetCaseFromValues(withTools,values),'tools'),'Removing every tool drops the tools list');
assert.equal(questionChars({messages:[{role:'assistant',content:null,tool_calls:[{id:'c',type:'function',function:{name:'n',arguments:'{}'}}]}]}),
  Array.from(JSON.stringify([{id:'c',type:'function',function:{name:'n',arguments:'{}'}}])).length);
assert.equal(questionChars({messages:[{role:'user',content:'👩‍👩‍👧'}]}),5);
""")


def test_tool_call_reply_rejection_and_pack_errors_render_in_results():
    run_render_checks(r"""
const call={id:'call_9',type:'function',function:{name:'get_order',arguments:'{"order_id":"A1"}'}};
const scored={id:'scored',target:'local',check_ids:['correctness'],status:'completed',valid:true,score:false,score_message:'Answered with a tool call',tool_call_reply:true,elapsed_ms:30,output:'<think>Look it up.</think>\n',tool_calls:[call],evaluation:{scorer:'contains',expected:'refunded',expected_provided:true}};
const unscored={...scored,id:'unscored',score:null,score_message:'No semantic scorer.',output:'  ',evaluation:{scorer:'none'}};
// The backend's decision, not the answer text, marks a tool-call reply.
assert(!toolCallReply({...scored,tool_call_reply:undefined}),'The label text alone is not the decision');
assert(toolCallReply({...unscored,output:undefined}));
const rejected={id:'rejected',target:'local',check_ids:['correctness'],status:'failed',valid:false,score:null,elapsed_ms:4,output_chars:0,error:'Server rejected the request: HTTP 500',error_code:'server_rejected',server_message:'tools param requires --jinja flag'};
const value=report([check('correctness','fail',{evidence_ids:['scored','unscored','rejected'],metrics:{correct:0,scored:1,request_pack:{cases:[{case_id:'refund',quiet:{status:'fail',correct:0,scored:1,valid:1,errors:2},loaded:{status:'fail',attempted:3,completed:1,correct:0,scored:1,errors:1}},{case_id:'plain',quiet:{status:'pass',correct:1,scored:1,valid:1,errors:0}}]}}})],{overall:'fail',requests:[scored,unscored,rejected]});
detail(value);
const difference=requestAnswerDifference(scored);
assert.match(difference,/Answered with a tool call/);assert.match(difference,/get_order\(\{&quot;order_id&quot;:&quot;A1&quot;\}\)/);
assert.equal(responseSavingNote(rejected,value),'Server rejected the request: HTTP 500 · Server message: tools param requires --jinja flag');
assert.doesNotMatch(responseSavingNote(rejected,value),/No response received/);
const html=renderCheck(value.checks[0],value);
assert.match(html,/<small>Server rejected the request: HTTP 500 · Server message: tools param requires --jinja flag<\/small>/);
assert.match(html,/Unscored<\/span><small>Answered with a tool call<\/small>/);
assert.doesNotMatch(html,/tools caused|because of tools/i);
const pack=renderPackResults(value.checks[0].metrics.request_pack);
assert.match(pack,/0 \/ 1 scored · 2 errors · 1 valid/);assert.match(pack,/0 \/ 1 scored · 1 error · 1 valid/);
assert.match(pack,/1 \/ 1 scored · 1 valid/);
const evidence=renderEvaluationEvidence({evaluation:{scorer:'contains',expected:'x',expected_provided:true,messages:[{role:'user',content:'Hi'},{role:'assistant',content:null,tool_calls:[call]},{role:'tool',tool_call_id:'call_9',content:'done'}]}},value);
// The editor's message-type names; the call ID stays verbatim in <code>, outside the capitalized heading style.
assert.match(evidence,/<h4 class="input-message">User<\/h4><div class="body-output"><pre>Hi<\/pre><\/div>/);
assert.match(evidence,/<h4 class="input-message">Assistant tool call<\/h4><div class="body-output"><pre>get_order/);
assert.match(evidence,/<h4 class="input-message">Tool result · answers <code>call_9<\/code><\/h4><div class="body-output"><pre>done<\/pre>/);
assert.match(renderEvaluationEvidence({evaluation:{scorer:'contains',expected:'x',expected_provided:true,messages:[{role:'tool',tool_call_id:'Call_AbC-1',content:'ok'}]}},value),/<code>Call_AbC-1<\/code>/);
assert.doesNotMatch(evidence,/null/);
""")


def test_tool_call_reply_label_survives_retention_and_keeps_text_beside_calls():
    run_render_checks(r"""
const call={id:'call_9',type:'function',function:{name:'get_order',arguments:'{}'}};
// Default retention dropped the calls of an unscored reply; the backend marker stays.
const stripped={id:'stripped',target:'local',check_ids:['correctness'],status:'completed',valid:true,score:null,score_message:'No semantic scorer.',tool_call_reply:true,elapsed_ms:30,output:'',output_chars:0,tool_calls:[],evaluation:{scorer:'none'}};
const texted={...stripped,id:'texted',score:false,score_message:'Answered with a tool call',output:'Let me look that up.',output_chars:20,tool_calls:[call],evaluation:{scorer:'contains',expected:'refunded',expected_provided:true}};
assert(toolCallReply(stripped));
const value=report([check('correctness','fail',{evidence_ids:['stripped','texted'],metrics:{correct:0,scored:1}})],{overall:'fail',requests:[stripped,texted]});
detail(value);
const html=renderCheck(value.checks[0],value);
assert.match(html,/Unscored<\/span><small>Answered with a tool call<\/small>/);
const missing=requestAnswerDifference(stripped);
assert.match(missing,/Answered with a tool call<small class="tool-call-reply">Response not saved \(retention: failures\)<\/small>/);
assert.doesNotMatch(missing,/Empty response|No response recorded/);
const both=requestAnswerDifference(texted);
assert.match(both,/Answered with a tool call<small class="tool-call-reply">get_order\(\{\}\)<\/small><small>Let me look that up.<\/small>/);
// The scorer's reason follows a choice or recall answer, but does not repeat the tool-call label.
const reason=/<small class="answer-diff-summary">/,choice={...texted,evaluation:{scorer:'choice',expected:'B',expected_provided:true}};
assert.doesNotMatch(requestAnswerDifference(choice),reason);
const plain={...choice,tool_call_reply:undefined,tool_calls:[],score_message:'No single choice found'};
assert.match(requestAnswerDifference(plain),/<small class="answer-diff-summary">No single choice found<\/small>/);
assert.doesNotMatch(requestAnswerDifference({...plain,evaluation:texted.evaluation}),reason);
assert.match(requestAnswerDifference({...plain,evaluation:texted.evaluation,recall_diagnostic:{code:'extra_text'}}),reason);
""")
    browser_logic(r"""
nodes['#request-dialog']={showModal(){this.shown=true;}};
const call={id:'call_9',type:'function',function:{name:'get_order',arguments:'{}'}};
const record={id:'request-one',target:'local',fixture_id:'refund',scenario:'pack_control',check_ids:['correctness'],status:'completed',valid:true,score:null,score_message:'No semantic scorer.',tool_call_reply:true,elapsed_ms:30,output:'',output_chars:0,tool_calls:[],evaluation:{scorer:'none'}};
state.detail={report:{manifest:{config:{retention:'failures'}},requests:[record]}};
openRequest('request-one');
let markup=nodes['#request-dialog'].innerHTML;
assert.match(markup,/<strong>Answered with a tool call<\/strong><\/p><p class="body-not-retained">Tool calls not retained \(retention: failures\)\.<\/p>/);
assert.doesNotMatch(markup,/No answer text was recorded/);
Object.assign(record,{tool_calls:[call],output:'Let me look that up.',output_chars:20});openRequest('request-one');
markup=nodes['#request-dialog'].innerHTML;
assert.match(markup,/<strong>Answered with a tool call<\/strong><\/p><pre>get_order\(\{\}\)<\/pre><pre>Let me look that up.<\/pre>/);
""")


def test_input_message_labels_match_the_editor_and_keep_call_ids_uncapitalized():
    run_view, form_config = ((STATIC / name).read_text() for name in ("run-view.mjs", "form-config.mjs"))
    labels = run_view.split("export const INPUT_MESSAGE_LABELS=", 1)[1].split(";", 1)[0]
    editor = form_config.split("export const MESSAGE_TYPE_LABELS = ", 1)[1].split(";", 1)[0]
    assert labels == editor.replace(" ", "").replace("Assistanttoolcall", "Assistant tool call").replace(
        "Toolresult", "Tool result")
    assert ".request-comparison h4.input-message { text-transform: none; }" in (STATIC / "styles.css").read_text()


def test_correctness_card_shows_error_count_on_its_visible_reason_line():
    from giraffe.pack_results import pack_verdict_text

    pack = {"repeat_label": "Concurrent requests", "errors": 3, "cases": []}
    summary = pack_verdict_text(pack, "control_fail")
    run_render_checks(f"const summary={json.dumps(summary)};" + r"""
const html=detail(report([check('correctness','fail',{summary})],{overall:'fail'}));
assert(html.includes('<p class="finding-check-reason">One request at a time: request-pack answers failed. 3 errors, not counted as wrong answers.</p>'),'error count on the visible card line');
assert(html.includes('<details><summary>Details</summary><p>See concurrent requests for the second pass.</p></details>'));
""")


def test_captured_shapes_read_the_same_in_the_editor_and_the_cli():
    from giraffe.models import RequestPackCase
    from giraffe.question_stack import stack_text
    from tests.test_question_tools import CAPTURED, case

    cases = [RequestPackCase.model_validate(case(captured, fixture_id=f"shape-{index}"))
             for index, (captured, _) in enumerate(CAPTURED.values())]
    expected = [stack_text(item).splitlines()[1:-1] for item in cases]
    assert any("Developer · " in line for lines in expected for line in lines)
    items = [item.model_dump(mode="json", by_alias=True) for item in cases]
    browser_logic("const items=" + json.dumps(items) + ",expected=" + json.dumps(expected) + ";" + r"""
items.forEach((item,index)=>{
  const rows=stackDetails(item).messages.map((row,at)=>stackRowText(row,item.messages[at]));
  assert.deepEqual(rows,expected[index]);
});
""")


def test_editor_keeps_empty_tool_call_inputs_and_developer_messages():
    browser_logic(r"""
const calls=[{id:'c',type:'function',function:{name:'n',arguments:''}}];
const previous={fixture_id:'a',scorer:'none',messages:[{role:'developer',content:'Be brief.'},{role:'assistant',content:null,tool_calls:calls},{role:'tool',content:'r',tool_call_id:'c'}]};
const values=new Map(Object.entries({message_count:'3',message_0_origin:'0',message_0_role:'developer',message_0_content:'Be brief.',
  message_1_origin:'1',message_1_role:'assistant_tool_call',message_1_content:'',message_1_call_count:'1',message_1_call_0_origin:'0',
  message_1_call_0_id:'c',message_1_call_0_name:'n',message_1_call_0_arguments:'',
  message_2_origin:'2',message_2_role:'tool',message_2_content:'r',message_2_tool_call_id:'id:c'}));
assert.deepEqual(messagesFromValues(previous,values),previous.messages);
assert.equal(MESSAGE_TYPE_LABELS.developer,'Developer');
values.set('message_1_call_0_arguments',' ');
assert.throws(()=>messagesFromValues(previous,values),/must be valid JSON/);
""")


def tool_call(call_id, name, arguments="{}"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def call_message(*calls, **fields):
    return {"role": "assistant", **fields, "tool_calls": list(calls)}


def tool_result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def question(fixture_id, messages, **fields):
    return {"fixture_id": fixture_id, "messages": messages, "scorer": "none", **fields}


def questions_config(*cases):
    return RunConfig(targets=[{"name": "local", "url": "http://localhost/v1", "model": "test"}],
                     checks=["correctness"], request_source="request_pack",
                     request_pack={"version": 1, "cases": list(cases)},
                     judging={"judges": [{"name": "judge", "url": "http://localhost/v1", "model": "judge"}]})


USER = {"role": "user", "content": "Go"}
UNUSUAL = question(
    "unusual",
    [
        {"role": "system", "content": "\nRules:\r\n- be brief\r\n", "name": "policy"},
        {"role": "developer", "content": "\n\ntwo leading newlines"},
        {"role": "user", "content": "\r\nWhere is A1?\rNow", "name": "ada"},
        call_message(tool_call(" call 1 ", " spaced name ", '\n{\r\n  "a": 1.0,  "b": "é📦"}'), tool_call("call_2", "empty", ""),
                     content="\nLooking.\r\n", name="agent"),
        {**tool_result(" call 1 ", "\nleading\r\ncrlf"), "name": "get_order"},
        tool_result("call_2", ""),
        call_message(tool_call("call_2", "again")),
        tool_result("call_2", "\n"),
        call_message(tool_call("call_2", "blank"), content=""),
        tool_result("call_2", "r"),
        {"role": "assistant", "content": "\r\nDone.\r\n", "name": "agent"},
        {"role": "user", "content": " Thanks "},
    ],
    tools=[{"type": "function", "function": {
        "name": "get_order", "strict": True, "description": "\nLook up an order.\r\n\r\nArgs:\n  a: the id",
        "parameters": {"type": "object", "properties": {"q": {"type": "string", "description": "one\r\ntwo"}}}}},
        {"type": "function", "function": {"name": "blank", "description": ""}},
        {"type": "function", "function": {"name": "bare", "strict": False}}],
    scorer="judge", expected="\nyes\r\nor no", rubric=" be\r\nfair ", must_not_contain=[" PWNED "], options={"temperature": 0},
)


@pytest.mark.parametrize("case", [UNUSUAL, question("null expected", [USER], expected=None),
                                  question(" spaced id ", [USER], scorer="json", schema={"type": "object"}, expected={"a": "\r\n"})],
                         ids=["unusual text", "null expected", "json"])
def test_opening_and_saving_a_question_changes_nothing(case):
    from giraffe.models import RequestPackCase

    config = questions_config(case)
    before = config.model_dump(mode="json")["request_pack"]["cases"][0]
    saved = tool_editor("""
const id=datasetCases()[0].fixture_id;await openQuestion(id);await save();
console.log(JSON.stringify(state.config.request_pack.cases[0]));
""", config)
    assert saved["messages"] == before["messages"] and saved.get("tools") == before.get("tools")
    assert RequestPackCase.model_validate(saved).model_dump(mode="json") == before


@pytest.mark.parametrize("field, value, path", [
    ("message_0_content", "New rules", ("messages", 0, "content")),
    ("message_4_content", "new result", ("messages", 4, "content")),
    ("message_3_call_0_name", "renamed", ("messages", 3, "tool_calls", 0, "function", "name")),
    ("message_3_call_0_arguments", '{"a":\n2}', ("messages", 3, "tool_calls", 0, "function", "arguments")),
    ("offered_tool_0_description", "First\nsecond", ("tools", 0, "function", "description")),
    ("offered_tool_0_name", "get_orders", ("tools", 0, "function", "name")),
])
def test_editing_one_field_changes_only_that_field(field, value, path):
    config = questions_config(UNUSUAL)
    expected = config.model_dump(mode="json")["request_pack"]["cases"][0]
    # A structural edit redraws the form; unedited text must survive that too.
    saved = tool_editor(f"const name={json.dumps(field)},value={json.dumps(value)};" + """
await openQuestion('unusual');type(editor().elements[name],value);
await click('add-message');await press('remove-message',12);await save();
console.log(JSON.stringify(state.config.request_pack.cases[0]));
""", config)
    owner = expected
    for key in path[:-1]:
        owner = owner[key]
    owner[path[-1]] = value
    assert (saved["messages"], saved["tools"]) == (expected["messages"], expected["tools"])


def test_deleting_a_leading_line_break_is_an_edit_and_a_type_change_drops_hidden_fields():
    saved = tool_editor("""
const form=await openQuestion('unusual');
assert.equal(form.elements.message_1_content.value,'\\n\\ntwo leading newlines');
type(form.elements.message_1_content,'\\ntwo leading newlines');
type(form.elements.message_4_content,'leading\\ncrlf');
change(form.elements.message_2_role,'system');await save();
console.log(JSON.stringify(state.config.request_pack.cases[0].messages));
""", questions_config(UNUSUAL))
    assert saved[1] == {"role": "developer", "content": "\ntwo leading newlines"}
    assert saved[2] == {"role": "system", "content": "\r\nWhere is A1?\rNow"}
    assert (saved[0]["name"], saved[4]["name"], saved[4]["content"]) == ("policy", "get_order", "leading\ncrlf")


TWO_CALLS = question("two", [USER, call_message(tool_call("call_1", "first"), tool_call("call_2", "second"), content=None),
                             tool_result("call_1", "r1"), tool_result("call_2", "r2"), USER])
REUSED = question("reused", [USER, call_message(tool_call("call_0", "first")), tool_result("call_0", "r1"),
                             call_message(tool_call("call_0", "second")), tool_result("call_0", "r2"), USER])


def test_renaming_a_call_through_another_calls_id_moves_only_its_own_result():
    saved = tool_editor("""
const form=await openQuestion('two'),id=form.elements.message_1_call_0_id;
type(id,'call_2');
assert.deepEqual([answers(form,2),answers(form,3)],['call_2 · first','call_2 · second'],'Both calls share an ID for a moment');
type(id,'call_');type(id,'');type(id,'call_12');
assert.deepEqual([answers(form,2),answers(form,3)],['call_12 · first','call_2 · second']);
await save();console.log(JSON.stringify(state.config.request_pack.cases[0].messages));
""", questions_config(TWO_CALLS))
    assert [call["id"] for call in saved[1]["tool_calls"]] == ["call_12", "call_2"]
    assert [saved[2]["tool_call_id"], saved[3]["tool_call_id"]] == ["call_12", "call_2"]


@pytest.mark.parametrize("renamed, expected", [(1, ["x", "call_0"]), (3, ["call_0", "x"])])
def test_ids_reused_across_turns_link_by_position(renamed, expected):
    saved = tool_editor(f"const renamed={renamed};" + """
const form=await openQuestion('reused');
assert.deepEqual([answers(form,2),answers(form,4)],['call_0 · first','call_0 · second']);
type(form.elements['message_'+renamed+'_call_0_id'],'x');
await save();console.log(JSON.stringify(state.config.request_pack.cases[0].messages));
""", questions_config(REUSED))
    assert [saved[2]["tool_call_id"], saved[4]["tool_call_id"]] == expected


def test_links_survive_structural_edits_made_while_ids_collide():
    saved = tool_editor("""
await openQuestion('two');
const links=(...at)=>at.map(index=>answers(editor(),index));
type(editor().elements.message_1_call_0_id,'call_2');
await click('add-message');
assert.deepEqual(links(2,3),['call_2 · first','call_2 · second'],'add message');
type(editor().elements.message_5_content,'More');
change(editor().elements.message_5_role,'developer');
assert.deepEqual(links(2,3),['call_2 · first','call_2 · second'],'type change');
await press('remove-message',0);
assert.deepEqual(links(1,2),['call_2 · first','call_2 · second'],'remove message');
await press('add-tool-call',0);
type(editor().elements.message_0_call_2_name,'third');
type(editor().elements.message_0_call_0_id,'a');type(editor().elements.message_0_call_1_id,'b');
assert.deepEqual(links(1,2),['a · first','b · second'],'further renames');
await listeners.click({target:document.querySelector('[data-action="remove-tool-call"][data-call-index="2"]'),preventDefault(){}});
await save();console.log(JSON.stringify(state.config.request_pack.cases[0].messages));
""", questions_config(TWO_CALLS))
    assert [call["id"] for call in saved[0]["tool_calls"]] == ["a", "b"]
    assert [saved[1]["tool_call_id"], saved[2]["tool_call_id"]] == ["a", "b"]


@pytest.mark.parametrize("remove", ["remove-tool-call", "remove-message", "change-type"])
def test_removing_a_linked_call_clears_the_link_and_keeps_the_id_text(remove):
    result = tool_editor(f"const remove={json.dumps(remove)};" + """
await openQuestion('two');
type(editor().elements.message_1_call_0_id,'gone');
if(remove==='change-type'){change(editor().elements.message_1_role,'assistant');type(editor().elements.message_1_content,'Text');}
else if(remove==='remove-tool-call')await press(remove,1);
else await press(remove,1);
const at=remove==='remove-message'?1:2;
assert.equal(answers(editor(),at),'gone · no earlier call has this ID');
if(remove==='remove-tool-call'){
 assert.equal(answers(editor(),3),'call_2 · second');
 type(editor().elements.message_1_call_0_id,'gone');
 assert.equal(answers(editor(),2),'gone · not linked to a call','Typing an ID never links a result');
 type(editor().elements.message_1_call_0_id,'other');
 assert.equal(answers(editor(),2),'gone · no earlier call has this ID');
 pick(2,'other · second');type(editor().elements.message_1_call_0_id,'last');
 assert.equal(answers(editor(),2),'last · second','A choice links the result');
}
await submit(editor());console.log(JSON.stringify(requests.at(-1).body.request_pack.cases[0].messages));
""", questions_config(TWO_CALLS))
    ids = [message["tool_call_id"] for message in result if message["role"] == "tool"]
    assert ids == {"remove-tool-call": ["last", "last"]}.get(remove, ["gone", "call_2"])


def test_a_new_result_links_to_the_first_unanswered_call_when_ids_repeat():
    saved = tool_editor("""
await openQuestion('reused');
change(editor().elements.message_4_role,'user');change(editor().elements.message_4_role,'tool');
assert.equal(answers(editor(),4),'call_0 · second');
type(editor().elements.message_3_call_0_id,'z');await save();
console.log(JSON.stringify(state.config.request_pack.cases[0].messages));
""", questions_config(REUSED))
    assert [saved[2]["tool_call_id"], saved[4]["tool_call_id"]] == ["call_0", "z"]


def test_changing_the_message_type_keeps_focus_and_message_options_open():
    tool_editor("""
const form=await openQuestion('plain'),options=form.querySelector('.message-options');
assert(!options.open);options.open=true;
for(const type of ['assistant_tool_call','system','user']){
 const select=editor().elements.message_0_role;select.focus({preventScroll:true});change(select,type);
 assert.notEqual(editor().elements.message_0_role,select,'The form was redrawn');
 assert.equal(document.activeElement,editor().elements.message_0_role);
 assert(document.activeElement.closest('.message-options').open);assert(document.activeElement.closest('.stack-message').open);
}
""", tool_config())


def test_call_id_help_states_the_rule_that_saving_applies():
    tool_editor("""
const form=await openQuestion('refund');
assert.match(form.outerHTML,/Each call ID must be unique within one assistant message\\./);
assert.doesNotMatch(form.outerHTML,/unique within the question/);
assert.equal(form.elements.offered_tool_0_description.tagName,'TEXTAREA');
""", tool_config())


@pytest.mark.parametrize("structural_edit", ["add", "remove"])
def test_an_unfinished_tool_schema_survives_adding_or_removing_a_tool(structural_edit):
    edit = ("await click('add-offered-tool');type(editor().elements.offered_tool_3_name,'fourth');" if structural_edit == "add" else
            "await listeners.click({target:document.querySelectorAll('[data-action=\"remove-offered-tool\"]')[1],preventDefault(){}});")
    saved = tool_editor("""
const form=await openQuestion('unusual'),unfinished='{"type":"object", "properties":';
type(form.elements.offered_tool_0_parameters,unfinished);
""" + edit + """
assert.equal(editor().elements.offered_tool_0_parameters.value,unfinished,'The typed text is redrawn as it was');
await submit(editor());
assert.equal(state.setupWorkspace?.view,'question-editor','Unfinished JSON is not saved');
assert.match(document.querySelector('#dataset-error').textContent,/Tool get_order: inputs must be a JSON schema object/);
type(editor().elements.offered_tool_0_parameters,unfinished+' {}}');await save();
console.log(JSON.stringify(state.config.request_pack.cases[0].tools));
""", questions_config(UNUSUAL))
    assert saved[0]["function"]["parameters"] == {"type": "object", "properties": {}}
    assert [tool["function"]["name"] for tool in saved] == (
        ["get_order", "blank", "bare", "fourth"] if structural_edit == "add" else ["get_order", "bare"])


def test_a_schema_number_the_browser_would_change_is_refused():
    run_render_checks(r"""
const tools=raw=>toolsFromValues({},new Map(Object.entries({offered_tool_count:'1',offered_tool_0_name:'find',offered_tool_0_parameters:raw})));
for(const number of ['1234567890123456789','9223372036854775808','-9007199254740993','9223372036854775807','1e999'])
 assert.throws(()=>tools(`{"enum":["a \\" 1",${number}]}`),error=>error.message.startsWith(`Tool find: the browser cannot store ${number} exactly.`));
// Exact numbers, and digits inside text or names, are kept.
const kept={type:'object','1234567890123456789':{enum:[9007199254740991,-9007199254740991,0.1,1e20,1e21,'1234567890123456789','\\" 12345678901234567890']}};
assert.deepEqual(tools(JSON.stringify(kept,null,2))[0].function.parameters,kept);
""")
