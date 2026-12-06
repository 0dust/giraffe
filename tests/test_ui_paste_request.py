"""Paste request in the web UI: Add question menu, preview lists, all-or-nothing save, token-limit names."""

import json

import pytest

from giraffe.models import RunConfig
from tests.test_ui_question_navigation import navigation_browser

pytestmark = pytest.mark.realtime(reason="runs the UI harness in a Node subprocess")

ARGUMENTS = '{"order_id": "A1"}'
PASTED_CASE = {
    "fixture_id": "request-1",
    "messages": [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": "Where is my refund for order A1?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_order", "arguments": ARGUMENTS}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"refunded"}'},
    ],
    "tools": [{"type": "function", "function": {"name": "get_order", "parameters": {"type": "object"}}}],
    "scorer": "none", "weight": 1, "options": {"temperature": 0}, "max_tokens": None, "max_completion_tokens": 512,
}
WARNING = 'Pasted model "gpt-4o" differs from target "local" model "test".'


def request(name="request-1", line=None, case=PASTED_CASE, rejected=()):
    case = {**case, "fixture_id": name}
    return {
        "line": line, "name": name,
        "kept": [{"field": "messages", "detail": "4 messages"}, {"field": "max_completion_tokens", "detail": "512"}],
        "ignored": [{"field": "model", "reason": "The target's model is used."}, {"field": "stream", "reason": "Set by the run."}],
        "added": [{"field": "stream_options.include_usage", "value": True, "reason": "Usage reporting for streaming."}],
        "rejected": list(rejected),
        "warnings": [WARNING],
        "match": None if rejected else {"clean": True, "text": "Matches the pasted request", "differences": []},
        "stack": None, "case": None if rejected else case,
    }


def response(*requests, errors=()):
    can_save = not errors and not any(item["rejected"] for item in requests)
    return {"requests": list(requests), "errors": list(errors), "can_save": can_save,
            "cases": [item["case"] for item in requests] if can_save else None}


HARNESS = r"""
const responses=RESPONSES,base=api;let previews=0;
api=async(path,options={})=>{
 if(path==='/api/questions/paste/preview'){const body=JSON.parse(options.body);requests.push({path,body});return structuredClone(responses[Math.min(previews++,responses.length-1)]);}
 return base(path,options);
};
const view=()=>document.querySelector('#paste-request-form');
function visibleText(node){if(node.nodeType===3)return node.nodeValue;if(node.matches('.field-help,.field-info'))return '';return node.childNodes.map(visibleText).join('');}
const listItems=form=>form.querySelectorAll('.paste-list').map(section=>[section.querySelector('h4').textContent,section.querySelectorAll('li').map(li=>visibleText(li)),section.querySelector(':scope > p.hint')?.textContent??null]);
const listHelp=form=>form.querySelectorAll('.paste-list li').filter(li=>li.querySelector('.field-info')).map(li=>[li.querySelector('.field-info').getAttribute('aria-label'),li.querySelector('.field-help p').textContent]);
const saveButton=()=>view().querySelector('.dialog-footer button[type="submit"]');
async function openPaste(text){
 renderNew();await click('manage-questions');await click('paste-request');
 assert.equal(state.setupWorkspace.view,'question-paste');
 assert.equal(document.querySelector('#setup-workspace-title').textContent,'Paste request');
 type(view().elements.paste_text,text);await click('preview-paste-request');await until(()=>!state.questionPaste.loading);
}
"""


def paste_browser(body, responses, config=None):
    return navigation_browser(HARNESS.replace("RESPONSES", json.dumps(responses)) + body, config)


def test_add_question_menu_offers_write_and_paste():
    result = navigation_browser(r"""
renderNew();await click('manage-questions');
const toggle=document.querySelector('#add-question-button'),menu=document.querySelector('#add-question-options');
assert.equal(toggle.getAttribute('popovertarget'),'add-question-options');
assert.equal(toggle.getAttribute('aria-haspopup'),'true');assert.equal(toggle.getAttribute('aria-expanded'),'false');
assert.equal(menu.getAttribute('popover'),'auto');
const items=menu.querySelectorAll('button').map(button=>[button.textContent,button.getAttribute('data-action')]);
assert(visible('[data-action="import-pack"]'));assert(visible('[data-action="sample-dataset"]'));
await click('add-example');
console.log(JSON.stringify({items,view:state.setupWorkspace.view,title:document.querySelector('#setup-workspace-title').textContent}));
""")
    assert result["items"] == [["Write question", "add-example"], ["Paste request", "paste-request"]]
    assert result["view"] == "question-editor"
    assert result["title"] == "Add question"


def test_preview_shows_lists_stack_match_and_saves_one_question():
    result = paste_browser(r"""
await openPaste('{"model":"gpt-4o","messages":[]}');
const form=view(),sent=requests.find(item=>item.path==='/api/questions/paste/preview').body;
assert.equal(sent.text,'{"model":"gpt-4o","messages":[]}');assert.deepEqual(sent.names,[]);
assert.equal(sent.config.request_pack.cases.length,2);assert.equal(sent.config.targets[0].name,'local');
const lists=listItems(form),help=listHelp(form);
const out={lists,help,rows:form.querySelectorAll('.stack-row').map(node=>node.textContent),tools:form.querySelector('[data-stack-tools]').textContent,
 match:form.querySelector('[data-paste-match]').textContent,warning:form.querySelector('.notice.warning').textContent,
 check:form.querySelector('.paste-answer-check').textContent,name:form.elements.paste_name_0.value,line:form.querySelector('.paste-request h3'),
 save:saveButton().textContent,disabled:saveButton().disabled};
await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
out.ids=datasetCases().map(item=>item.fixture_id);out.saved=datasetCases().at(-1);out.messages=messages;
console.log(JSON.stringify(out));
""", [response(request())])
    assert result["lists"] == [
        ["Kept", ["messages · 4 messages", "max_completion_tokens · 512"], None],
        ["Ignored", ["model", "stream"], None],
        ["Added by run settings", ["stream_options.include_usage"], None],
        ["Rejected", [], "None"],
    ]
    assert result["help"] == [
        ["About model", "The target's model is used."],
        ["About stream", "Set by the run."],
        ["About stream_options.include_usage", "Value: true. Usage reporting for streaming."],
    ]
    assert result["rows"][0] == '[0] System · 24 chars · "You are a support agent."'
    assert result["rows"][2].startswith("[2] Assistant tool call · ") and result["rows"][2].endswith("get_order (call_1)")
    assert result["rows"][3].startswith("[3] Tool result · 21 chars · answers call_1 (get_order)")
    assert result["tools"].startswith("Tools · 1 tool · ")
    assert result["match"] == "Matches the pasted request"
    assert result["warning"] == WARNING
    assert result["check"].startswith("Answer check: No answer check")
    assert result["name"] == "request-1" and result["line"] is None
    assert (result["save"], result["disabled"]) == ("Save question", False)
    assert result["ids"] == ["alpha", "beta", "request-1"]
    assert result["saved"]["max_completion_tokens"] == 512 and result["saved"]["scorer"] == "none"
    assert result["messages"] == ["Question saved."]


def test_jsonl_saves_all_requests_after_existing_ones():
    result = paste_browser(r"""
await openPaste('{"messages":[]}\n{"messages":[]}');
const form=view(),lines=form.querySelectorAll('.paste-request h3').map(node=>node.textContent),save=saveButton().textContent;
await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
console.log(JSON.stringify({lines,save,ids:datasetCases().map(item=>item.fixture_id),messages}));
""", [response(request("request-1", 1), request("request-2", 2))])
    assert result["lines"] == ["Line 1", "Line 2"]
    assert result["save"] == "Save 2 questions"
    assert result["ids"] == ["alpha", "beta", "request-1", "request-2"]
    assert result["messages"] == ["2 questions saved."]


@pytest.mark.parametrize("kind", ["rejected", "errors"])
def test_save_is_disabled_while_anything_is_rejected_or_errors(kind):
    rejected = [{"field": "messages[1].content", "reason": "Images cannot be sent exactly."}]
    preview = (response(request("request-1", 1), request("request-2", 2, rejected=rejected)) if kind == "rejected"
               else response(request(), errors=['Name "alpha" is already used by a saved question.']))
    result = paste_browser(r"""
await openPaste('{"messages":[]}');
const form=view(),before=JSON.stringify(state.config.request_pack),drafts=requests.filter(item=>item.path==='/api/config/draft').length;
const out={disabled:saveButton().disabled,save:saveButton().textContent,
 rejected:listItems(form).filter(([title])=>title==='Rejected').map(([,items])=>items),
 match:form.querySelectorAll('[data-paste-match]').map(node=>[visibleText(node),node.querySelector('.field-info')?.getAttribute('aria-label')??null,node.querySelector('.field-help p')?.textContent??null]),
 errors:form.querySelector('.notice.error')?.textContent??null};
await submit(form);await Promise.resolve();
out.unchanged=JSON.stringify(state.config.request_pack)===before&&requests.filter(item=>item.path==='/api/config/draft').length===drafts;
out.view=state.setupWorkspace.view;
console.log(JSON.stringify(out));
""", [preview])
    assert result["disabled"] is True
    assert result["unchanged"] is True and result["view"] == "question-paste"
    if kind == "rejected":
        assert result["save"] == "Save 2 questions"
        assert result["rejected"] == [[], ["messages[1].content · Images cannot be sent exactly."]]
        assert result["match"] == [
            ["Matches the pasted request", None, None],
            ["Match check not run", "About Match check", "Fix the Rejected fields first."],
        ]
    else:
        assert result["errors"] == 'Name "alpha" is already used by a saved question.'


NAME_STATE = r"""
const nameState=index=>{const form=view(),input=form.elements[`paste_name_${index}`],error=form.querySelector(`#field-paste_name_${index}-error`);
 return [error.hidden?null:error.textContent,input.getAttribute('aria-invalid'),input.getAttribute('placeholder')];};
const topErrors=()=>view().querySelector('.notice.error')?.textContent??null;
"""


def test_renaming_keeps_the_preview_and_saves_the_new_name():
    result = paste_browser(NAME_STATE + r"""
await openPaste('{"messages":[]}');
type(view().elements.paste_name_0,'refund');
const out={disabled:saveButton().disabled,stale:view().textContent.includes('Changed since the preview'),field:nameState(0)};
await submit(view());await until(()=>state.setupWorkspace?.view==='questions');
out.previews=requests.filter(item=>item.path==='/api/questions/paste/preview').length;out.ids=datasetCases().map(item=>item.fixture_id);
console.log(JSON.stringify(out));
""", [response(request())])
    assert result == {"disabled": False, "stale": False, "field": [None, None, "refund"], "previews": 1,
                      "ids": ["alpha", "beta", "refund"]}


def _real_preview(names):
    from giraffe.paste_request import preview_paste

    config = RunConfig(
        targets=[{"name": "local", "url": "http://localhost/v1", "model": "test"}], checks=["correctness"],
        request_source="request_pack", request_pack={"version": 1, "cases": [
            {"fixture_id": item, "messages": [{"role": "user", "content": "Hi"}], "scorer": "none"}
            for item in ("alpha", "beta")]},
    )
    return preview_paste(config, '{"messages":[{"role":"user","content":"Hi"}]}\n' * len(names), names)


def test_name_clash_shows_under_its_field_and_blocks_save_only_while_it_exists():
    clash, twice = _real_preview(["alpha", "x"]), _real_preview(["dup", "dup"])
    assert not clash["can_save"] and clash["requests"][0]["name_error"] in clash["errors"]
    result = paste_browser(NAME_STATE + r"""
await openPaste('{"messages":[]}');
const out={server:[nameState(0),nameState(1),topErrors(),saveButton().disabled]};
type(view().elements.paste_name_0,'beta');out.saved=[nameState(0),saveButton().disabled];
type(view().elements.paste_name_0,'x');out.lines=[nameState(0),nameState(1),topErrors(),saveButton().disabled];
type(view().elements.paste_name_0,'');out.empty=[nameState(0),nameState(1),topErrors(),saveButton().disabled];
await submit(view());await until(()=>state.setupWorkspace?.view==='questions');
out.ids=datasetCases().map(item=>item.fixture_id);out.previews=requests.filter(item=>item.path==='/api/questions/paste/preview').length;
console.log(JSON.stringify(out));
""", [clash])
    used = 'Name "{}" is already used by a saved question.'
    # The UI checks renames locally with the CLI's exact wording.
    assert result["server"] == [[clash["requests"][0]["name_error"], "true", "alpha"], [None, None, "x"], None, True]
    assert result["saved"] == [[used.format("beta"), "true", "beta"], True]
    assert result["lines"] == [[twice["requests"][0]["name_error"].replace("dup", "x"), "true", "x"],
                               [twice["requests"][1]["name_error"].replace("dup", "x"), "true", "x"], None, True]
    assert result["empty"] == [[None, None, "request-1"], [None, None, "x"], None, False]
    assert result["ids"] == ["alpha", "beta", "request-1", "x"] and result["previews"] == 1


def test_stale_preview_response_is_ignored_after_text_changes():
    result = paste_browser(r"""
renderNew();await click('manage-questions');await click('paste-request');
type(view().elements.paste_text,'{"messages":[]}');
const pending=click('preview-paste-request');
type(view().elements.paste_text,'{"messages":[1]}');
await pending;
console.log(JSON.stringify({preview:state.questionPaste.preview,disabled:saveButton().disabled,loading:state.questionPaste.loading}));
""", [response(request())])
    assert result == {"preview": None, "disabled": True, "loading": False}


def test_editor_keeps_the_token_limit_under_its_own_name():
    config = RunConfig(
        targets=[{"name": "local", "url": "http://localhost/v1", "model": "test"}],
        checks=["correctness"], request_source="request_pack",
        request_pack={"version": 1, "cases": [
            {"fixture_id": "pasted", "messages": [{"role": "user", "content": "Hi"}], "scorer": "none",
             "max_completion_tokens": 512},
            {"fixture_id": "plain", "messages": [{"role": "user", "content": "Hi"}], "scorer": "none", "max_tokens": 64},
        ]},
    )
    result = navigation_browser(r"""
renderNew();await click('manage-questions');
const edit=async(index,value)=>{
 const target=document.querySelectorAll('[data-action="edit-example"]')[index];await listeners.click({target,preventDefault(){}});
 const form=document.querySelector('#dataset-example-form'),shown=form.elements.example_max_tokens.value;
 type(form.elements.example_max_tokens,value);await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
 return shown;
};
const shown=[await edit(0,'256'),await edit(1,'32')];
const cases=datasetCases().map(item=>({max_tokens:item.max_tokens??null,max_completion_tokens:item.max_completion_tokens??null}));
await click('add-example');const form=document.querySelector('#dataset-example-form');
type(form.elements.message_0_content,'New');form.elements.example_scorer.value='none';change(form.elements.example_scorer);
type(form.elements.example_max_tokens,'99');await submit(form);await until(()=>datasetCases().length===3);
const added=datasetCases().at(-1);
console.log(JSON.stringify({shown,cases,added:{max_tokens:added.max_tokens??null,max_completion_tokens:added.max_completion_tokens??null}}));
""", config)
    assert result["shown"] == ["512", "64"]
    assert result["cases"] == [{"max_tokens": None, "max_completion_tokens": 256}, {"max_tokens": 32, "max_completion_tokens": None}]
    assert result["added"] == {"max_tokens": 99, "max_completion_tokens": None}


def test_ui_saves_the_same_values_as_the_cli(tmp_path, capsys):
    from giraffe.cli import main
    from giraffe.models import ConfigDraft
    from giraffe.paste_request import preview_paste

    pasted = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "temperature": 1.0, "top_p": 0.5})
    target = {"name": "local", "url": "http://localhost/v1", "model": "test"}
    preview = preview_paste(ConfigDraft.model_validate({"targets": [target], "checks": ["correctness"]}), pasted)
    request_file, configuration = tmp_path / "request.json", tmp_path / "giraffe.json"
    request_file.write_text(pasted)
    configuration.write_text(json.dumps({"targets": [target], "checks": ["correctness"]}))
    assert main(["questions", "paste", "--config", str(configuration), "--file", str(request_file), "--save"]) == 0
    capsys.readouterr()
    cli_case = json.loads(configuration.read_text())["request_pack"]["cases"][0]
    result = paste_browser(r"""
await openPaste('{}');await submit(view());await until(()=>state.setupWorkspace?.view==='questions');
console.log(JSON.stringify({saved:JSON.stringify(datasetCases().at(-1))}));
""", [preview])
    # The browser re-serialises with JSON.stringify; both saves must give the same JSON numbers (1, not 1.0).
    assert json.dumps(json.loads(result["saved"]), sort_keys=True) == json.dumps(cli_case, sort_keys=True)
