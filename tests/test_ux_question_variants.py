"""My questions shows variant families and the editor makes, explains and saves variants."""

import json

import pytest

from tests.test_ui_question_navigation import navigation_browser


pytestmark = pytest.mark.realtime(reason="runs the question manager in a Node subprocess")

PACK = {"version": 1, "cases": [
    {"fixture_id": "refund.v2", "parent": "refund", "note": "Shorter wording", "include_in_runs": True,
     "messages": [{"role": "user", "content": "Refund rules?"}], "scorer": "exact", "expected": "30 days"},
    {"fixture_id": "refund", "messages": [{"role": "user", "content": "What is the refund policy?"}],
     "scorer": "exact", "expected": "30 days"},
    {"fixture_id": "other", "messages": [{"role": "user", "content": "Other question"}],
     "scorer": "judge", "expected": "Other"},
    {"fixture_id": "refund.v3", "parent": "refund.v2",
     "messages": [{"role": "user", "content": "Refund rules, briefly?"}], "scorer": "exact", "expected": "30 days"},
    {"fixture_id": "refund.v4", "parent": "refund",
     "messages": [{"role": "user", "content": "Refund window?"}], "scorer": "contains", "expected": "30"},
]}

SETUP = r"""
const PACK=""" + json.dumps(PACK) + r""";
state.config.request_source='request_pack';state.config.request_pack=structuredClone(PACK);
const responses={};
const same=(actual,expected)=>assert.equal(JSON.stringify(actual),JSON.stringify(expected));
api=async(path,options={})=>{
 const body=options.body?JSON.parse(options.body):null;requests.push({path,body});
 if(path==='/api/config/draft')return {config:body};
 if(responses[path])return responses[path](body);
 throw Error('Unexpected request: '+path);
};
const names=()=>document.querySelectorAll('#question-manager-list tbody tr').map(row=>row.querySelector('strong').textContent);
const row=id=>document.querySelectorAll('#question-manager-list tbody tr').find(row=>row.querySelector('strong').textContent===id);
const button=(action,id)=>document.querySelector('[data-action="'+action+'"][data-case-index="'+datasetCases().findIndex(item=>item.fixture_id===id)+'"]');
async function press(target){assert(target,'Missing button');return listeners.click({target,preventDefault(){}});}
renderNew();await click('manage-questions');
"""


def run(body):
    return navigation_browser(SETUP + body)


def test_rows_follow_family_order_with_indent_label_and_include_state():
    run(r"""
same(names(),['refund','refund.v2','refund.v3','refund.v4','other']);
assert.equal(row('refund').getAttribute('class'),null);
assert.equal(row('refund.v2').getAttribute('class'),'question-variant');
assert.equal(row('refund.v2').getAttribute('style'),'--variant-depth:1');
assert.equal(row('refund.v3').getAttribute('style'),'--variant-depth:2');
assert.equal(row('refund.v2').querySelector('.variant-label').textContent,'variant of refund');
assert.equal(row('refund.v3').querySelector('.variant-label').textContent,'variant of refund.v2');
assert.equal(row('refund.v2').querySelector('.variant-include').textContent,'Include in runs: on');
assert.equal(row('refund.v4').querySelector('.variant-include').textContent,'Include in runs: off');
assert.equal(row('refund').querySelector('.variant-label'),null);
for(const id of names())same(row(id).querySelectorAll('.dataset-row-actions button').map(b=>b.textContent),['Try one','Make variant','Edit','Remove']);
same(row('refund').querySelectorAll('.dataset-row-actions button').map(b=>b.dataset.action),['try-example','make-variant','edit-example','remove-example']);
assert.equal(document.querySelector('.dataset-count').textContent,'5 of 5 questions');
type(document.querySelector('[name="question_search"]'),'briefly');
same(names(),['refund.v3']);assert.equal(row('refund.v3').getAttribute('style'),'--variant-depth:2');
type(document.querySelector('[name="question_search"]'),'');
await press(button('try-example','refund.v2'));
assert.equal(state.datasetTry.fixture_id,'refund.v2');
""")


def test_family_collapses_and_stays_collapsed_across_rerender():
    run(r"""
const toggle=()=>row('refund').querySelector('[data-action="toggle-family"]');
assert.equal(toggle().textContent,'Hide 3 variants');assert.equal(toggle().getAttribute('aria-expanded'),'true');
assert.equal(row('refund.v2').querySelector('[data-action="toggle-family"]').textContent,'Hide 1 variant');
assert.equal(row('refund.v4').querySelector('[data-action="toggle-family"]'),null);
assert.equal(row('other').querySelector('[data-action="toggle-family"]'),null);
await press(toggle());
same(names(),['refund','other']);
assert.equal(toggle().textContent,'Show 3 variants');assert.equal(toggle().getAttribute('aria-expanded'),'false');
assert.equal(document.activeElement,toggle());
updateQuestionManagerList();openQuestionManager();
same(names(),['refund','other']);
await press(toggle());same(names(),['refund','refund.v2','refund.v3','refund.v4','other']);
await press(row('refund.v2').querySelector('[data-action="toggle-family"]'));
same(names(),['refund','refund.v2','refund.v4','other']);
""")


def test_make_variant_opens_editor_with_summary_markers_and_saves():
    run(r"""
let changesCalls=0;
responses['/api/questions/make-variant']=body=>({item:{...structuredClone(body.request_pack.cases[1]),fixture_id:'refund.v5',parent:'refund',
 messages:[{role:'user',content:'What is the refund policy?'},{role:'user',content:'Answer briefly.'}]}});
responses['/api/questions/changes']=()=>{changesCalls++;return {identical:false,summary:['message [0] edited','message added at [1]'],messages:['edited','added'],removed:[]};};
await press(button('make-variant','refund'));
const request=requests.find(r=>r.path==='/api/questions/make-variant');
assert.equal(request.body.fixture_id,'refund');same(request.body.request_pack,PACK);
assert.equal(state.setupWorkspace.view,'question-editor');
assert.equal(document.querySelector('#setup-workspace-title').textContent,'Make variant');
assert.equal(document.querySelector('.variant-of').textContent,'Variant of refund');
const note=document.querySelector('[name="example_note"]');
assert.equal(note.getAttribute('maxlength'),'200');assert(note.closest('.form-field').textContent.includes('What changed'));
const toggle=document.querySelector('[name="example_include_in_runs"]');
assert.equal(toggle.type,'checkbox');assert.equal(toggle.getAttribute('role'),'switch');assert.equal(toggle.checked,false);
const field=toggle.closest('.form-field');assert(field.textContent.includes('Include in runs'));
const help=field.querySelector('.field-help').textContent;
assert(help.includes('Answer correctness')&&help.includes('Load test')&&help.includes('Try one always works'));
await until(()=>document.querySelectorAll('#variant-changes li').length===2,'Change summary missing');
const status=document.querySelector('#variant-changes');assert.equal(status.getAttribute('role'),'status');
same(status.querySelectorAll('li').map(li=>li.textContent),['message [0] edited','message added at [1]']);
const changesRequest=requests.find(r=>r.path==='/api/questions/changes');
assert.equal(changesRequest.body.parent.fixture_id,'refund');assert.equal(changesRequest.body.variant.messages.length,2);
const rows=document.querySelectorAll('#example-messages .example-message');
assert(rows[0].classList.contains('message-changed'));assert(rows[1].classList.contains('message-changed'));
assert.equal(rows[0].querySelector('.message-change-marker').textContent,'Edited');
assert.equal(rows[1].querySelector('.message-change-marker').textContent,'Added');
// Typing refreshes after the debounce; a failed refresh keeps the previous summary.
const before=changesCalls;type(document.querySelector('[name="message_0_content"]'),'Refund policy?');
assert.equal(changesCalls,before);
responses['/api/questions/changes']=()=>{changesCalls++;throw Error('offline');};
while(timers.length)timers.shift()();await until(()=>changesCalls>before);
assert.equal(document.querySelectorAll('#variant-changes li').length,2);
assert.equal(document.querySelectorAll('#example-messages .message-change-marker').length,2);
type(note,'  Ask for brevity  ');toggle.checked=true;
// Saving cannot skip the change check: while it fails, the save is refused with a clear message.
const drafts=requests.filter(r=>r.path==='/api/config/draft').length;
await submit(document.querySelector('#dataset-example-form'));
const error=document.querySelector('#dataset-error');await until(()=>!error.hidden);
assert.equal(error.textContent,'Could not check changes from refund. Try saving again.');
assert.equal(requests.filter(r=>r.path==='/api/config/draft').length,drafts);assert.equal(state.setupWorkspace.view,'question-editor');
responses['/api/questions/changes']=()=>({identical:false,summary:['message [0] edited'],messages:['edited','added'],removed:[]});
await submit(document.querySelector('#dataset-example-form'));
await until(()=>state.setupWorkspace.view==='questions');
const saved=requests.filter(r=>r.path==='/api/config/draft').at(-1).body.request_pack.cases;
assert.equal(saved.length,6);
const variant=saved.at(-1);
assert.equal(variant.fixture_id,'refund.v5');assert.equal(variant.parent,'refund');
assert.equal(variant.note,'Ask for brevity');assert.equal(variant.include_in_runs,true);
assert.equal(state.setupWorkspace.view,'questions');
same(names(),['refund','refund.v2','refund.v3','refund.v4','refund.v5','other']);
""")


def test_stale_change_summary_responses_are_ignored():
    run(r"""
const pending=[];
responses['/api/questions/changes']=()=>new Promise(resolve=>pending.push(resolve));
await press(button('edit-example','refund.v4'));
assert.equal(document.querySelector('#setup-workspace-title').textContent,'Edit question');
assert.equal(document.querySelector('.variant-of').textContent,'Variant of refund');
await until(()=>pending.length===1);
const editor=state.datasetEditor;refreshVariantChanges(editor);await until(()=>pending.length===2);
pending[1]({identical:true,summary:[],messages:['same'],removed:[]});
await until(()=>document.querySelectorAll('#variant-changes li').length===1);
pending[0]({identical:false,summary:['message [0] edited'],messages:['edited'],removed:[]});
for(let i=0;i<20;i++)await Promise.resolve();
same(document.querySelectorAll('#variant-changes li').map(li=>li.textContent),['No changes from refund']);
assert.equal(document.querySelectorAll('.message-change-marker').length,0);
""")


def test_capacity_refusal_is_shown_in_the_question_list():
    run(r"""
responses['/api/questions/make-variant']=()=>{throw Error('Cannot make variant: Saved questions would use 1,050,213 of 1,048,576 allowed bytes.');};
await press(button('make-variant','other'));
const error=document.querySelector('#question-manager-error');
assert.equal(error.hidden,false);
assert.equal(error.textContent,'Cannot make variant: Saved questions would use 1,050,213 of 1,048,576 allowed bytes.');
assert.equal(state.setupWorkspace.view,'questions');assert.equal(state.datasetEditor,null);
""")


def test_editing_a_variant_saves_fields_and_rename_relinks_children():
    run(r"""
responses['/api/questions/changes']=()=>({identical:false,summary:['message [0] edited'],messages:['edited'],removed:[]});
await press(button('edit-example','refund.v2'));
assert.equal(document.querySelector('#setup-workspace-title').textContent,'Edit question');
assert.equal(document.querySelector('[name="example_note"]').value,'Shorter wording');
const toggle=document.querySelector('[name="example_include_in_runs"]');assert.equal(toggle.checked,true);
type(document.querySelector('[name="example_id"]'),'refund-short');
type(document.querySelector('[name="example_note"]'),'   ');toggle.checked=false;
await submit(document.querySelector('#dataset-example-form'));
await until(()=>state.setupWorkspace.view==='questions');
const cases=requests.filter(r=>r.path==='/api/config/draft').at(-1).body.request_pack.cases;
const byId=Object.fromEntries(cases.map(item=>[item.fixture_id,item]));
assert.equal(cases[0].fixture_id,'refund-short');assert.equal(byId['refund-short'].parent,'refund');
assert(!Object.hasOwn(byId['refund-short'],'note'));assert(!Object.hasOwn(byId['refund-short'],'include_in_runs'));
assert.equal(byId['refund.v3'].parent,'refund-short');assert.equal(byId['refund.v4'].parent,'refund');
assert(!Object.hasOwn(byId.refund,'parent'));
""")


def test_server_refusal_of_unchanged_variant_shows_in_editor():
    run(r"""
responses['/api/questions/changes']=()=>({identical:true,summary:[],messages:['same'],removed:[]});
await press(button('edit-example','refund.v4'));
api=async(path)=>{requests.push({path});if(path==='/api/config/draft')throw Error('No changes from refund');return {identical:true,summary:[],messages:['same'],removed:[]};};
await submit(document.querySelector('#dataset-example-form'));
const error=document.querySelector('#dataset-error');await until(()=>!error.hidden);
const shown=document.querySelector('#dataset-error');
assert.equal(shown,error);assert.equal(error.textContent,'No changes from refund');
assert.equal(state.setupWorkspace.view,'question-editor');
""")


TOOL_CASE = {"fixture_id": "order", "scorer": "none", "tools": [{"type": "function", "function": {
    "name": "lookup_order", "parameters": {"type": "object", "properties": {}}}}], "messages": [
    {"role": "user", "content": "Where is my refund?"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "lookup_order", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "{\"status\": \"refunded\"}"},
    {"role": "user", "content": "When will it arrive?"}]}


def test_make_variant_of_a_tool_question_marks_tool_rows_and_numbers_rows_from_zero():
    run(r"""
const TOOL_CASE=""" + json.dumps(TOOL_CASE) + r""";
state.config.request_pack.cases.push(structuredClone(TOOL_CASE));renderQuestionManager();
responses['/api/questions/make-variant']=body=>({item:{...structuredClone(body.request_pack.cases.at(-1)),fixture_id:'order.v2',parent:'order'}});
responses['/api/questions/changes']=()=>({identical:false,summary:['tool result [2] edited','message added at [4]','tools changed'],
 messages:['same','same','edited','same','added'],removed:[]});
await press(button('make-variant','order'));
await until(()=>document.querySelectorAll('#variant-changes li').length===3,'Change summary missing');
const changesRequest=requests.find(r=>r.path==='/api/questions/changes');
same(changesRequest.body.variant.tools,TOOL_CASE.tools);
same(changesRequest.body.variant.messages.map(m=>m.role),['user','assistant','tool','user']);
same(changesRequest.body.variant.messages[1].tool_calls.map(c=>c.id),['call_1']);
assert.equal(changesRequest.body.variant.messages[2].tool_call_id,'call_1');
// Editor rows are numbered from 0, like stack rows and change summaries.
const stackRows=document.querySelectorAll('#example-messages .stack-row').map(row=>row.textContent);
same(stackRows.map(text=>text.split(' ')[0]),['[0]','[1]','[2]','[3]']);
assert(stackRows[1].startsWith('[1] Assistant tool call'));assert(stackRows[2].startsWith('[2] Tool result'));
let rows=document.querySelectorAll('#example-messages .example-message');
assert(rows[0].textContent.includes('Message [0]'));assert(rows[3].textContent.includes('Message [3]'));
assert(!document.querySelector('#example-messages').textContent.includes('Message 1'));
// Markers follow the server's per-message statuses, tool rows included; a later added row is marked too.
await press(document.querySelector('[data-action="add-message"]'));
rows=document.querySelectorAll('#example-messages .example-message');assert.equal(rows.length,5);
assert(rows[4].textContent.includes('Message [4]'));
same(rows.map(row=>row.querySelector('.message-change-marker')?.textContent ?? null),[null,null,'Edited',null,'Added']);
assert(rows[2].classList.contains('message-changed'));assert(!rows[1].classList.contains('message-changed'));
""")


def test_unchanged_variant_is_refused_with_exact_text_before_saving():
    run(r"""
// The edit makes refund.v4 match refund: identical to its parent, but changed from its saved content.
responses['/api/questions/changes']=body=>({identical:body.parent.fixture_id==='refund',summary:[],messages:['same'],removed:[]});
await press(button('edit-example','refund.v4'));
type(document.querySelector('[name="message_0_content"]'),'What is the refund policy?');
let applied=0;const realApply=applyDataset;applyDataset=async(...args)=>{applied++;return realApply(...args);};
const before=requests.length;
await submit(document.querySelector('#dataset-example-form'));
const error=document.querySelector('#dataset-error');await until(()=>!error.hidden);
assert.equal(error.textContent,'No changes from refund');
const sent=requests.slice(before);
assert(sent.some(r=>r.path==='/api/questions/changes'&&r.body.parent.fixture_id==='refund'&&r.body.variant.fixture_id==='refund.v4'));
assert(!sent.some(r=>r.path==='/api/config/draft'));assert.equal(applied,0);
assert.equal(state.setupWorkspace.view,'question-editor');
assert.equal(document.querySelector('#dataset-example-form button[type="submit"]').disabled,false);
""")


def test_note_and_include_in_runs_save_on_a_variant_that_matches_its_parent():
    run(r"""
// Like the CLI's note and include-in-runs: only an edit of the request content is refused as "No changes".
responses['/api/questions/changes']=body=>({identical:true,summary:[],messages:['same'],removed:[]});
await press(button('edit-example','refund.v4'));
type(document.querySelector('[name="example_note"]'),'Same as refund now');
document.querySelector('[name="example_include_in_runs"]').checked=true;
const before=requests.length;
await submit(document.querySelector('#dataset-example-form'));
await until(()=>state.setupWorkspace.view==='questions');
const checks=requests.slice(before).filter(r=>r.path==='/api/questions/changes');
same(checks.map(r=>r.body.parent.fixture_id),['refund','refund.v4']);
const saved=requests.filter(r=>r.path==='/api/config/draft').at(-1).body.request_pack.cases.find(item=>item.fixture_id==='refund.v4');
assert.equal(saved.note,'Same as refund now');assert.equal(saved.include_in_runs,true);
""")


def test_saving_under_a_used_name_shows_the_cli_message():
    run(r"""
responses['/api/questions/changes']=()=>({identical:false,summary:['message [0] edited'],messages:['edited'],removed:[]});
await press(button('edit-example','refund.v4'));
type(document.querySelector('[name="example_id"]'),'refund.v2');
await submit(document.querySelector('#dataset-example-form'));
const error=document.querySelector('#dataset-error');await until(()=>!error.hidden);
assert.equal(error.textContent,"A question named 'refund.v2' already exists");
assert(!requests.some(r=>r.path==='/api/config/draft'));assert.equal(state.setupWorkspace.view,'question-editor');
""")


def test_remove_uses_the_server_relink_rules():
    run(r"""
const relinked={version:1,cases:PACK.cases.filter(item=>item.fixture_id!=='refund').map(item=>{
 const copy=structuredClone(item);if(copy.parent==='refund'){delete copy.parent;delete copy.note;delete copy.include_in_runs;}return copy;})};
responses['/api/questions/remove']=()=>({request_pack:relinked});
await press(button('remove-example','refund'));
const request=requests.find(r=>r.path==='/api/questions/remove');
same(request.body,{request_pack:PACK,fixture_ids:['refund']});
await until(()=>state.config.request_pack.cases.length===4);
same(names(),['refund.v2','refund.v3','other','refund.v4']);
assert.equal(row('refund.v4').querySelector('.variant-label'),null);
assert.equal(row('refund.v3').querySelector('.variant-label').textContent,'variant of refund.v2');
responses['/api/questions/remove']=()=>({request_pack:null});
await press(button('remove-example','other'));
await until(()=>state.config.request_pack===null);
""")


def test_setup_summary_reports_variants_left_out_of_runs():
    run(r"""
state.config.checks=['correctness'];
const summary=()=>renderQuestionSetupSummary(state.config);
const card=()=>effectiveCheckSummary(state.bootstrap.checks.find(check=>check.id==='correctness'),state.config);
assert(summary().includes('<dd>5 saved questions<div class="hint variants-left-out">2 question variants are left out of runs <button type="button" class="field-info" id="field-variants_left_out-info"'));
assert(summary().includes('Turn it on in the question editor'));
assert(card().includes('5 saved questions · 2 question variants are left out of runs'));
state.config.request_pack.cases.find(item=>item.fixture_id==='refund.v4').include_in_runs=true;
assert(summary().includes('1 question variant is left out of runs'));
for(const item of state.config.request_pack.cases)if(item.parent)item.include_in_runs=true;
assert(summary().includes('<dd>5 saved questions</dd>'));
assert(!summary().includes('left out'));assert(!card().includes('left out'));
state.config.request_source='builtin';state.config.request_pack.cases[3].include_in_runs=false;
assert(!summary().includes('left out'));
""")


def test_search_shows_matching_variants_inside_collapsed_families():
    run(r"""
await press(row('refund').querySelector('[data-action="toggle-family"]'));
same(names(),['refund','other']);
type(document.querySelector('[name="question_search"]'),'briefly');
same(names(),['refund.v3']);
type(document.querySelector('[name="question_search"]'),'');
same(names(),['refund','other']);
""")


def test_evaluator_gating_ignores_variants_left_out_of_runs():
    run(r"""
state.config.checks=['correctness'];state.config.judging={...state.config.judging,judges:[]};
const judged=state.config.request_pack.cases.find(item=>item.fixture_id==='other');judged.scorer='exact';
const v4=state.config.request_pack.cases.find(item=>item.fixture_id==='refund.v4');v4.scorer='judge';
assert.equal(inRuns(v4),false);assert.equal(inRuns(judged),true);
assert.equal(inRuns(state.config.request_pack.cases.find(item=>item.fixture_id==='refund.v2')),true);
same(evaluatorReadiness(state.config),{needed:false,ready:false,label:'Not needed'});
assert.equal(renderJudging(state.config),'');
v4.include_in_runs=true;
assert.equal(evaluatorReadiness(state.config).needed,true);
assert.notEqual(renderJudging(state.config),'');
""")


def test_import_shows_missing_parent_warning_from_first_validation():
    # The returned configuration no longer names the missing parent, so later plans cannot repeat the warning.
    run(r"""
const detached="Question 'a.v2': parent 'gone' not found; imported as an ordinary question.";
const imported=structuredClone(state.config);imported.request_pack.cases[0].parent='gone';
api=async(path,options={})=>{const body=JSON.parse(options.body);
 if(path!=='/api/config/draft')throw Error('Unexpected request: '+path);
 return {config:{...body,request_pack:{...body.request_pack,cases:body.request_pack.cases.map(item=>item.parent==='gone'?{...item,parent:null}:item)}},
         request_plan:{warnings:[detached]}};};
await applyConfig(JSON.stringify(imported),{importing:true});
const plan={warnings:[],known_per_target:1,count_kind:'exact',planned_per_target:1};
const shown=()=>{state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,config:state.config,plan};
 renderRequestPlan(state.config);return $('#request-plan').innerHTML;};
assert(shown().includes('parent &#39;gone&#39; not found')||shown().includes("parent 'gone' not found"),shown());
configChanged();
assert(!shown().includes('not found'));
""")


def test_import_preview_lists_warnings_above_the_import_button():
    run(r"""
await click('import-pack');
const detached="Question 'refund.v2': parent 'refund' not found; imported as an ordinary question.";
const echo="Case 'refund': expected text appears verbatim in its messages; an echo would pass.";
const pack={version:1,cases:PACK.cases.slice(0,2).map(item=>({...item,parent:null}))};
api=async()=>({columns:[],preview_rows:pack.cases,request_pack:pack,errors:[],warnings:[detached,echo],needs_mapping:false});
await importRequestPack({name:'questions.json',size:100,text:async()=>JSON.stringify(pack)});
const notice=document.querySelector('#dataset-import-form .notice.warning');
assert(notice,'Import warnings are not shown');
same(notice.querySelectorAll('li').map(item=>item.textContent),[detached,echo]);
assert.equal(document.querySelector('#dataset-import-form .pack-summary').textContent,'2 questions ready to import.');
const html=document.querySelector('#dataset-import-form').innerHTML;
assert(html.indexOf('notice warning')<html.indexOf('type="submit"'));
""")


def test_family_toggle_is_hidden_while_search_shows_variants():
    run(r"""
const toggle=()=>row('refund')?.querySelector('[data-action="toggle-family"]');
await press(toggle());assert.equal(toggle().textContent,'Show 3 variants');
type(document.querySelector('[name="question_search"]'),'refund');
same(names(),['refund','refund.v2','refund.v3','refund.v4']);
assert.equal(document.querySelectorAll('#question-manager-list [data-action="toggle-family"]').length,0);
type(document.querySelector('[name="question_search"]'),'');
same(names(),['refund','other']);assert.equal(toggle().textContent,'Show 3 variants');
""")


def test_size_limit_refusal_reads_without_the_field_prefix():
    run(r"""
responses['/api/questions/changes']=()=>({identical:false,summary:[],messages:[],removed:[]});
await press(button('edit-example','refund.v4'));
const limit='Saved questions would use 1,200,374 of 1,048,576 allowed bytes.';
const original=api;api=async(path,options)=>{
 if(path==='/api/config/draft'){const error=Error('request_pack: '+limit);error.status=422;throw error;}
 return original(path,options);};
await submit(document.querySelector('#dataset-example-form'));
const error=document.querySelector('#dataset-error');await until(()=>!error.hidden);
assert.equal(error.textContent,limit);
assert.equal(state.setupWorkspace.view,'question-editor');
""")
