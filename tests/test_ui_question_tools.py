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
    result = navigation_browser(r"""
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
assert.equal(form.elements.message_3_tool_call_id.value,'call_1');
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
    result = navigation_browser(r"""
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
const picker=form.elements.message_2_tool_call_id;
assert.equal(picker.value,'call_1');assert.match(picker.textContent,/call_1 · track/);
type(form.elements.message_2_content,'shipped');
type(form.elements.message_1_call_0_id,'call_x');
assert.equal(form.elements.message_2_tool_call_id.value,'call_x','Renaming a call keeps its result linked');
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
  message_2_origin:'2',message_2_role:'tool',message_2_content:'r',message_2_tool_call_id:'c'}));
assert.deepEqual(messagesFromValues(previous,values),previous.messages);
assert.equal(MESSAGE_TYPE_LABELS.developer,'Developer');
values.set('message_1_call_0_arguments',' ');
assert.throws(()=>messagesFromValues(previous,values),/must be valid JSON/);
""")
