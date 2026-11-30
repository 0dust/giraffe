"""Exercise credential entry and async connection invalidation in the shipped JS."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


def test_pasted_key_is_not_restored_with_saved_setup_draft():
    from tests.test_ui_navigation import run_browser_script

    run_browser_script(r"""
const page=browser();await page.run('init()');
page.run(`
sessionAPIKey={url:state.config.targets[0].url,key:'secret-excluded-from-draft'};
state.config.targets[0].api_key_env='GIRAFFE_API_KEY';
windowListeners.pagehide();
`);
const saved=storage.get('giraffe-draft-v1');
assert(saved.includes('GIRAFFE_API_KEY'));
assert(!saved.includes('secret-excluded-from-draft'));
const reload=browser();await reload.run('init()');
assert.equal(reload.run('state.config.targets[0].api_key_env'),'GIRAFFE_API_KEY');
assert.equal(reload.run('sessionAPIKey'),null);
""")


def test_tab_key_scope_clearing_and_inflight_connection_changes():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for browser behavior checks")
    script_path = Path(__file__).parents[1] / "src/giraffe/static/app.js"
    script = r"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const {appModules,appSource}=await import(process.env.GIRAFFE_TEST_APP_VM);
const nodes={}, listeners={};
const context={...appModules,structuredClone,nodes,listeners,assert,setTimeout,clearTimeout,
  document:{querySelector:q=>nodes[q],addEventListener:(event,fn)=>listeners[event]=fn},
  window:{addEventListener(){}}};
const source=appSource();
await vm.runInNewContext(source+`
(async()=>{
  const form={elements:{}};
  for(const [name,value] of Object.entries({url:'http://server/v1',model:'test',name:'local',api_key:'',api_key_env:''})){
    form.elements[name]={name,value,id:'field-'+name,setCustomValidity(){},checkValidity(){return true;},
      matches(){return false;},closest(q){return q==='#new-run-form'?form:null;}};
  }
  nodes['#new-run-form']=form;nodes['#cli-fallback']={hidden:true};nodes['#model-options']={open:true};
  state.config={targets:[{name:'local',url:'http://server/v1',model:'test',api_key_env:null}]};
  state.jsonBase=state.jsonDraft='same';
  configChanged=()=>{};updateBounds=()=>{};renderModelDiscovery=()=>{};
  function input(name,value){form.elements[name].value=value;listeners.input({target:form.elements[name]});}
  assert.equal(apiKeyFor(undefined),'');
  input('api_key','tab-secret');
  assert.equal(apiKeyFor('http://server/v1'),'tab-secret');
  assert.equal(apiKeyFor('http://different/v1'),'');
  assert(!JSON.stringify(state.config).includes('tab-secret'));
  assert(!modelDiscoveryKey().includes('tab-secret'));
  const credentials=sessionAPIKeys(state.config);
  assert.equal(credentials[0].target,'local');assert.equal(credentials[0].url,'http://server/v1');
  assert.equal(credentials[0].api_key,'tab-secret');
  assert.equal(sessionAPIKeys({targets:[{name:'other',url:'http://different/v1'}]}).length,0);
  let sent,finish;
  api=async(path,options)=>{sent=JSON.parse(options.body);return new Promise(resolve=>finish=resolve);};
  const probe=testConnection();
  assert.equal(sent.api_key,'tab-secret');
  input('api_key','replacement');
  finish({status:'connected',model:'stale-response',latency_ms:1});await probe;
  assert.equal(form.elements.model.value,'test');assert.equal(state.modelDiscovery,null);
  input('api_key_env','OPENAI_API_KEY');
  assert.equal(apiKeyFor('http://server/v1'),'');assert.equal(form.elements.api_key.value,'');
  input('api_key','new-secret');assert.equal(form.elements.api_key_env.value,'');
  input('url','http://different/v1');
  assert.equal(apiKeyFor('http://server/v1'),'');assert.equal(form.elements.api_key.value,'');
  input('api_key','another-secret');clearAPIKey();
  assert.equal(sessionAPIKey,null);assert.equal(form.elements.api_key.value,'');
})();`,context);
""".replace("SCRIPT_PATH", json.dumps(str(script_path)))
    result = subprocess.run([node, "--input-type=module", "-"], input=script,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
