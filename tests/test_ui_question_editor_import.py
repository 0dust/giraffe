"""Question editing and imports explain their contracts without changing them."""

import json
from pathlib import Path

import pytest

from giraffe.dataset_import import preview_dataset
from giraffe.models import MAX_REQUEST_PACK_BYTES
from tests.test_web import browser
from tests.test_ui_question_navigation import navigation_browser
from tests.test_run_limits_phase6_ui import Markup
from tests.test_ux_catalogue import browser_logic


def test_question_editor_keeps_names_and_conversation_controls_in_their_places():
    result = browser_logic(r'''
config.request_source='request_pack';
config.request_pack={version:1,cases:[{fixture_id:'kept-name',messages:[{role:'user',content:'<question>'}],scorer:'json',expected:null,schema:{type:'null'},weight:2},{fixture_id:'example-1',messages:[{role:'user',content:'existing'}],scorer:'exact',expected:'answer',weight:1}]};
const before=JSON.stringify(config);
datasetEditingAllowed=()=>{};captureFormDraft=()=>{};syncExampleScorer=()=>{};
let markup='';openSetupWorkspace=view=>{state.setupWorkspace={view};};renderSetupWorkspace=(title,body)=>{markup=body;};focusSetupWorkspace=()=>{};
nodes['#dataset-example-form']={elements:{message_0_content:{focus(){}}}};
openExampleEditor(0);const saved={markup,item:state.datasetEditor.item};
openExampleEditor();
assert.equal(state.datasetEditor.item.fixture_id,'example-2');
assert.equal(JSON.stringify(config),before);
console.log(JSON.stringify({saved,added:markup}));
''')
    tree = Markup(result['saved']['markup'])
    for name, label in (
        ('example_id', 'Test name'),
        ('example_weight', 'Relative frequency in Load test'),
    ):
        control, = tree.named(name)
        assert any('example-advanced' in node.get('class', '').split()
                   for node in control['parents'])
        assert label in result['saved']['markup']
    assert result['saved']['item']['fixture_id'] == 'kept-name'
    assert result['saved']['item']['expected'] is None
    assert result['saved']['item']['schema'] == {'type': 'null'}
    assert '&lt;question&gt;' in result['saved']['markup']
    assert '<question>' not in result['saved']['markup']
    assert 'name="example_id" type="text" value="example-2"' in result['added']
    assert result['added'].count('These messages form one saved conversation.') == 1
    assert 'Add message to this conversation' in result['added']
    assert 'Message type' in result['added']
    for role in ('System', 'User', 'Assistant', 'Assistant tool call', 'Tool result'):
        assert f'>{role}</option>' in result['added']
    assert 'A weight of 2 selects this question about twice as often as weight 1' in result['added']
    assert 'standalone Answer correctness' in result['added']
    assert 'Maximum generated tokens for this question. Leave blank to inherit the effective output limit.' in result['added']
    assert 'The suite value is a default, not a ceiling.' not in result['added']
    scorer, = Markup(result['added']).named('example_scorer')
    assert scorer['aria-describedby'] == 'field-example_scorer-hint'


def test_selected_answer_check_hint_changes_without_losing_json_null_or_text():
    browser_logic(r'''
const expected={value:'"Paris"'},selector={value:'json'},hint={textContent:''};
nodes['#dataset-example-form']={elements:{example_scorer:selector,example_expected:expected}};
for(const id of ['example-expected-label','example-rubric-label','example-schema-label','example-expected-hint','dataset-error'])nodes['#'+id]={hidden:false,textContent:''};
nodes['#field-example_scorer-hint']=hint;
state.datasetEditor={expectedFormat:'json',scorer:'json'};
selector.value='exact';syncExampleScorer();
assert.equal(expected.value,'Paris');
assert.equal(hint.textContent,'Exact match: Capitalization and punctuation must match. Extra whitespace is ignored.');
assert.equal(nodes['#example-expected-hint'].textContent,'');
selector.value='judge';syncExampleScorer();
assert.match(hint.textContent,/Configure an evaluator model and endpoint/);
assert(!nodes['#example-rubric-label'].hidden);
selector.value='contains';syncExampleScorer();
assert.match(hint.textContent,/word or numeric boundaries/);
assert.doesNotMatch(hint.textContent,/AI evaluator|Exact match/);
selector.value='none';syncExampleScorer();
assert.match(hint.textContent,/unscored.*inconclusive/);
assert(nodes['#example-expected-label'].hidden);
selector.value='json';syncExampleScorer();assert.equal(expected.value,'"Paris"');
assert.match(nodes['#example-expected-hint'].textContent,/Use null for a null answer/);
expected.value='null';selector.value='exact';syncExampleScorer();
assert.equal(selector.value,'json');assert.equal(expected.value,'null');
assert.match(hint.textContent,/JSON check:/);
assert.match(nodes['#dataset-error'].textContent,/JSON string reference/);
''')


def test_import_area_only_shows_downloadable_valid_samples():
    result = browser_logic(r'''
const before=JSON.stringify(config);
const markup=renderDatasetImportHelp(config),csv=datasetImportSample('csv'),json=datasetImportSample('json');
assert.equal(JSON.stringify(config),before);assert.equal(datasetImportSample('unknown'),null);
console.log(JSON.stringify({markup,csv,json}));
''')
    markup = result['markup']
    for text in ('One question and expected answer per row.', 'Limit: 1 MiB / 1,000 questions.',
                 'View format example', 'Advanced JSON format'):
        assert text not in markup
    for label in ('Download sample CSV', 'Download sample JSON'):
        assert label in markup
    for format in ('csv', 'json'):
        parsed = preview_dataset(result[format]['text'], format,
                                 input_field='question', expected_field='answer', scorer='exact')
        assert not parsed['errors']
        cases = parsed['request_pack']['cases']
        assert [case['messages'][0]['content'] for case in cases] == [
            'What is 2 + 2? Reply with only the number.',
            'What is the capital of France? Reply with only the city name.',
        ]
        assert [case['expected'] for case in cases] == ['4', 'Paris']


def test_sample_downloads_use_only_fixed_content_and_release_the_object_url():
    browser_logic(r'''
const before=JSON.stringify(config),downloads=[],released=[];
Blob=class {constructor(parts,options){this.parts=parts;this.type=options.type;}};
globalThis.URL={createObjectURL:blob=>{downloads.push({blob});return 'blob:sample';},revokeObjectURL:url=>released.push(url)};
document.createElement=tag=>{assert.equal(tag,'a');return {click(){Object.assign(downloads.at(-1),{name:this.download,url:this.href});}};};setTimeout=fn=>fn();
downloadDatasetSample('csv');downloadDatasetSample('json');downloadDatasetSample('unknown');
assert.equal(downloads.length,2);assert.equal(released.length,2);
assert.equal(downloads[0].name,'giraffe-sample-questions.csv');assert.equal(downloads[0].blob.type,'text/csv');
assert.equal(downloads[1].name,'giraffe-sample-questions.json');assert.equal(downloads[1].blob.type,'application/json');
assert.equal(downloads[0].blob.parts[0],datasetImportSample('csv').text);
assert.equal(downloads[1].blob.parts[0],datasetImportSample('json').text);
assert.equal(JSON.stringify(config),before);
''')


def test_import_replacement_count_preserves_mapping_errors_preview_and_disabled_state():
    result = browser_logic(r'''
const cases=Array.from({length:20},(_,i)=>({fixture_id:'example-'+i,messages:[{role:'user',content:'<question>'}],scorer:'exact',expected:'<answer>'}));
const preview={columns:['question','answer'],preview_rows:[{question:'<question>',answer:'<answer>'}],request_pack:{version:1,cases},errors:[{row:2,field:'answer',message:'<invalid>'}]};
state.datasetImport={name:'<questions>.csv',preview,mapping:{input_field:'question',expected_field:'answer',scorer:'exact'},mappingDirty:false,loading:false};
state.setupWorkspace={view:'question-import'};let markup;renderSetupWorkspace=(title,body)=>{markup=body;};renderDatasetImport();const ready=markup;
state.datasetImport.mappingDirty=true;renderDatasetImport();const changed=markup;
state.datasetImport.mappingDirty=false;state.datasetImport.loading=true;renderDatasetImport();
const loading=markup;state.datasetImport.mapping.scorer='judge';renderDatasetImport();
console.log(JSON.stringify({ready,changed,loading,judge:markup}));
''')
    assert 'Replace current questions with these 20 questions' in result['ready']
    assert 'Row 2' in result['ready'] and '&lt;invalid&gt;' in result['ready']
    assert '&lt;question&gt;' in result['ready'] and '<question>' not in result['ready']
    assert 'Question column' in result['ready'] and 'Expected answer column' in result['ready']
    assert 'dataset-import-preview' in result['ready']
    assert '<td>Exact match</td>' in result['ready']
    assert '<td>Exact match</td>' not in result['changed']
    exact_hint, = [node for node in Markup(result['ready']).nodes
                   if node.get('id') == 'field-import_scorer-hint']
    judge_hint, = [node for node in Markup(result['judge']).nodes
                   if node.get('id') == 'field-import_scorer-hint']
    assert exact_hint['text'].startswith('Exact match:')
    assert 'Configure an evaluator model and endpoint' in judge_hint['text']
    for state in ('changed', 'loading'):
        assert '<button type="submit" class="button primary" disabled>' in result[state]


@pytest.mark.realtime(reason='Measures the rendered question import footer in Chromium')
@pytest.mark.parametrize('width', [375, 1440])
def test_question_import_footer_buttons_fit_the_viewport(width):
    playwright = pytest.importorskip('playwright.sync_api', reason='Browser layout checks require Playwright and Chromium')
    mapping = {'input_field': 'question', 'expected_field': 'answer', 'scorer': 'choice'}
    preview = preview_dataset('question,answer\nPick A or B,b', 'csv', **mapping)
    markup = browser_logic('const [mapping,preview]=' + json.dumps([mapping, preview]) + r''';
state.setupWorkspace={view:'question-import'};
state.datasetImport={name:'questions.csv',preview,mapping,mappingDirty:false,loading:false};
renderSetupWorkspace=(title,body)=>console.log(JSON.stringify(body));
renderDatasetImport();
''')
    styles = (Path(__file__).parents[1] / 'src/giraffe/static/styles.css').read_text()
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={'width': width, 'height': 900}, offline=True)
            page.set_content('<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">'
                             f'<style>{styles}</style><main><section class="setup-workspace">{markup}</section></main>')
            footer = page.locator('#dataset-import-form .dialog-footer')
            assert footer.get_by_role('button', name='Cancel').is_visible()
            assert footer.get_by_role('button', name='Replace current questions with this question').is_enabled()
            button_bounds = footer.get_by_role('button').evaluate_all('''buttons => buttons.map(button => {
                const {left,right}=button.getBoundingClientRect();
                return [left,right];
            })''')
            assert all(0 <= left < right <= width for left, right in button_bounds), button_bounds
        finally:
            browser.close()


async def test_near_limit_import_and_edits_keep_model_bounds_and_json_null(tmp_path, monkeypatch):
    monkeypatch.setattr('giraffe.client.LLMClient.__aenter__',
                        lambda *args: pytest.fail('Question editing must not send model requests'))
    pack = {'version': 1, 'cases': [{'fixture_id': 'large', 'messages': [
        {'role': 'user', 'content': 'x'}], 'scorer': 'exact', 'expected': 'a'}]}
    overhead = len(json.dumps(pack, separators=(',', ':')).encode()) - 1
    pack['cases'][0]['messages'][0]['content'] = 'x' * (MAX_REQUEST_PACK_BYTES - overhead - 40)
    raw = json.dumps(pack, separators=(',', ':'))
    preview = preview_dataset(raw, 'json')
    assert preview['request_pack'] and not preview['errors']
    assert len(raw.encode()) < MAX_REQUEST_PACK_BYTES
    assert len(json.dumps(preview['request_pack'], separators=(',', ':')).encode()) > MAX_REQUEST_PACK_BYTES

    result = browser_logic('const normalized=' + json.dumps(preview['request_pack']) + r'''
config.max_requests=-17;config.targets[0].url='unfinished endpoint';
const before=JSON.stringify(config);
configChanged=()=>{state.configRevision++;};refreshQuestionSetupSummary=()=>{};
openQuestionManager=()=>{state.datasetImport=null;};
state.datasetImport={preview:{request_pack:normalized},revision:state.configRevision,route:state.routeVersion,loading:false,mappingDirty:false};
api=()=>assert.fail('Applying the validated preview must not count its inflated JSON as a new raw import');
await useImportedDataset({preventDefault(){}});
assert.equal(config.request_pack.cases[0].messages[0].content.length,normalized.cases[0].messages[0].content.length);
assert.equal(config.max_requests,-17);assert.equal(config.targets[0].url,'unfinished endpoint');
let candidate;
api=async(path,options)=>{assert.equal(path,'/api/config/draft');candidate=JSON.parse(options.body);return {config:candidate};};
assert(await applyDataset(normalized));
assert.equal(config.max_requests,-17);assert.equal(config.targets[0].url,'unfinished endpoint');
assert.equal(candidate.config_version,2);assert.equal(candidate.targets.length,1);assert.equal(candidate.targets[0].url,'http://localhost/v1');
assert.deepEqual(candidate.checks,[]);assert.equal(candidate.request_source,'request_pack');
assert(!Object.hasOwn(candidate,'max_requests'),'Unrelated invalid run settings must not enter question validation');
console.log(JSON.stringify(candidate));
''')
    async with browser(tmp_path) as client:
        accepted = await client.post('/api/config/draft', json=result)
        assert accepted.status_code == 200
        assert accepted.json()['config']['request_pack']['cases'][0]['expected'] == 'a'
        oversized = json.loads(json.dumps(result))
        oversized['request_pack']['cases'][0]['messages'][0]['content'] = 'x' * MAX_REQUEST_PACK_BYTES
        rejected = await client.post('/api/config/draft', json=oversized)
        assert rejected.status_code == 422
        assert '1 MiB' in rejected.text
        null_pack = {'version': 1, 'cases': [
            {'fixture_id': 'null', 'messages': [{'role': 'user', 'content': 'Null?'}],
             'scorer': 'json', 'schema': {'type': 'null'}, 'expected': None},
            {'fixture_id': 'schema-only', 'messages': [{'role': 'user', 'content': 'Null?'}],
             'scorer': 'json', 'schema': {'type': 'null'}},
        ]}
        accepted_null = await client.post('/api/config/draft', json={**result, 'request_pack': null_pack})
        assert accepted_null.status_code == 200
        null_case, schema_only = accepted_null.json()['config']['request_pack']['cases']
        assert null_case['expected'] is None and 'expected' not in schema_only



def test_return_to_questions_restores_the_surviving_action_by_question_identity():
    navigation_browser(r"""
renderNew();await click('manage-questions');
type(visible('[name="question_search"]'),'alpha');
change(visible('[name="question_scorer_filter"]'),'exact');
const selected=visible('[data-dataset-select="alpha"]');selected.checked=true;change(selected);
window.scrollY=503.5;visible('[data-action="edit-example"]').focus({preventScroll:true});
await click('edit-example');
let editor=document.querySelector('#dataset-example-form');type(editor.elements.example_expected,'Updated alpha');
await submit(editor);await until(()=>state.setupWorkspace?.view==='questions');
const assertReturn=(action,fixtureId=null)=>{
 const target=document.activeElement;assert.equal(target.dataset.action,action);
 if(fixtureId)assert.equal(datasetCases()[Number(target.dataset.caseIndex)].fixture_id,fixtureId);
 assert.equal(window.scrollY,503.5);
 assert.equal(visible('[name="question_search"]').value,'alpha');
 assert.equal(visible('[name="question_scorer_filter"]').value,'exact');
 assert.deepEqual(state.datasetSelection,['alpha']);
};
assertReturn('edit-example','alpha');
await click('edit-example');state.config.request_pack.cases.reverse();
await click('cancel-question-edit');assertReturn('edit-example','alpha');
assert.equal(document.activeElement.dataset.caseIndex,'1','The stable question can move to a different index');
await click('import-pack');await click('cancel-question-import');assertReturn('import-pack');
await click('edit-example');editor=document.querySelector('#dataset-example-form');
change(editor.elements.example_scorer,'judge');await submit(editor);await until(()=>state.setupWorkspace?.view==='questions');
assert.equal(document.activeElement.name,'question_search','A filtered-out action falls back to Search questions');
assert.equal(window.scrollY,503.5);
""")



def test_builtin_examples_are_read_only_and_saved_questions_survive_source_switches():
    navigation_browser(r"""
state.config.request_source='builtin';renderNew();
const saved=JSON.stringify(state.config.request_pack),form=document.querySelector('#new-run-form');
assert(visible('[data-action="view-builtin-examples"]'));
assert.equal(visible('[data-action="manage-questions"]'),undefined);
await click('view-builtin-examples');
assert.equal(state.setupWorkspace.view,'builtin-examples');
const workspace=document.querySelector('#setup-workspace'),examples=document.querySelector('#builtin-examples-view');
assert(examples);assert(examples.querySelector('.builtin-example').open);
assert.equal(examples.querySelectorAll('ol > li').length,bootstrap.builtin_questions.length);
for(const example of bootstrap.builtin_questions){assert(examples.textContent.includes(example.question));assert(examples.textContent.includes(String(example.expected)));}
for(const action of ['add-example','edit-example','remove-example','import-pack','sample-dataset','apply-answer-check','configure-evaluator'])assert.equal(workspace.querySelector('[data-action="'+action+'"]'),null,action);
assert.equal(workspace.querySelector('input,select,textarea,form'),null);
assert.equal(document.querySelector('#question-manager'),null);
assert.equal(state.config.request_source,'builtin');assert.equal(JSON.stringify(state.config.request_pack),saved);
await click('setup-workspace-back');assert.equal(document.activeElement.dataset.action,'view-builtin-examples');
openQuestionManager();assert.equal(state.setupWorkspace.view,'builtin-examples','A stale Manage action cannot expose editing for the built-in source');
await click('setup-workspace-back');
function selectSource(source){for(const input of form.querySelectorAll('[name="request_source"]'))input.checked=input.value===source;change(form.querySelector('[name="request_source"][value="'+source+'"]'));}
selectSource('request_pack');
assert(visible('[data-action="manage-questions"]'));assert.equal(visible('[data-action="view-builtin-examples"]'),undefined);
await click('manage-questions');assert(document.querySelector('#question-manager'));assert(visible('[data-action="add-example"]'));
assert.equal(document.querySelector('#question-manager .builtin-example'),null);
assert.equal(JSON.stringify(state.config.request_pack),saved);
await click('setup-workspace-back');selectSource('builtin');selectSource('request_pack');
assert.equal(JSON.stringify(state.config.request_pack),saved);assert.equal(state.config.request_source,'request_pack');
assert.equal(requests.length,0,'Browsing examples and switching sources do not send requests');
""")


@pytest.mark.realtime(reason="renders the question editor in a Node subprocess")
def test_multiple_choice_add_edit_filter_and_bulk_use_the_same_question():
    navigation_browser(r"""
renderNew();await click('manage-questions');await click('add-example');
let form=visible('#dataset-example-form');
assert.equal(form.elements.example_scorer.value,'judge');
assert.equal(form.elements.example_scorer.querySelector('option[value="choice"]').textContent,'Multiple choice');
change(form.elements.example_scorer,'choice');
assert.match(visible('#field-example_scorer-hint').textContent,/one letter.*first nonblank line/);
type(form.elements.message_0_content,'Pick A or B');type(form.elements.example_expected,'B');
await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
const filter=visible('[name="question_scorer_filter"]');
assert(filter.querySelector('option[value="choice"]'));change(filter,'choice');
assert.equal(visibleQuestionCases().length,1);
assert.match(visible('#question-manager-list').textContent,/Expected: B.*Multiple choice/);
assert.equal(evaluatorReadiness(state.config).needed,false);
await click('edit-example');form=visible('#dataset-example-form');
assert.equal(form.elements.example_scorer.value,'choice');assert.equal(form.elements.example_expected.value,'B');
type(form.elements.example_expected,'A');await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
const selected=visible('[data-dataset-select="example-1"]');selected.checked=true;change(selected);
const bulk=visible('#dataset-bulk-scorer');assert(bulk.querySelector('option[value="choice"]'));
change(bulk,'exact');await click('apply-answer-check');await until(()=>datasetCases().at(-1).scorer==='exact');
change(visible('#dataset-bulk-scorer'),'choice');await click('apply-answer-check');await until(()=>datasetCases().at(-1).scorer==='choice');
assert.match(visible('#question-manager-list').textContent,/Expected: A.*Multiple choice/);
""")


@pytest.mark.realtime(reason="renders the question import flow in a Node subprocess")
@pytest.mark.parametrize('kind', ['csv', 'json', 'pack'])
def test_multiple_choice_preview_and_reopen_saved_question(kind):
    text = {'csv': 'question,answer\nPick A or B,b',
            'json': '[{"question":"Pick A or B","answer":"b"}]',
            'pack': json.dumps({'version': 1, 'cases': [
                {'fixture_id': 'first', 'messages': [{'role': 'user', 'content': 'Pick A or B'}],
                 'expected': 'b', 'scorer': 'choice'}]})}[kind]
    fmt = 'csv' if kind == 'csv' else 'json'
    initial = preview_dataset(text, fmt)
    preview = preview_dataset(text, fmt, input_field='question', expected_field='answer', scorer='choice')
    navigation_browser('const [filename,raw,initial,preview]=' + json.dumps(
        ['test.' + fmt, text, initial, preview]) + r""";
renderNew();await click('manage-questions');await click('import-pack');
api=async(path,options)=>{
 assert.equal(path,'/api/datasets/preview');const body=JSON.parse(options.body);
 if(!body.input_field)return initial;
 assert.equal(body.scorer,'choice');return preview;
};
await importRequestPack({name:filename,size:raw.length,text:async()=>raw});
const form=visible('#dataset-import-form');
if(initial.needs_mapping){
 const method=form.elements.import_scorer;assert.equal(method.value,'judge');
 assert(method.querySelector('option[value="choice"]'));change(method,'choice');
 await previewDatasetMapping();
 assert.equal(form.elements.import_scorer.value,'choice');
 assert.match(visible('#field-import_scorer-hint').textContent,/one letter/);
}else assert(!form.elements.import_scorer);
assert.match(visible('.import-table').textContent,/Pick A or B.*B.*Multiple choice/);
await submit(form);await until(()=>state.setupWorkspace?.view==='questions');
assert.match(visible('#question-manager-list').textContent,/Expected: B.*Multiple choice/);
await click('edit-example');const editor=visible('#dataset-example-form');
assert.equal(editor.elements.example_scorer.value,'choice');assert.equal(editor.elements.example_expected.value,'B');
""")
