"""Minimal serialization changes required by backend run-limit semantics."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


def test_restore_draft_normalizes_old_rate_threshold_without_losing_custom_values():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is needed to execute draft restoration')
    static = Path('src/giraffe/static').resolve()
    script = r'''
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const {loadApp}=await import(process.env.GIRAFFE_TEST_APP_VM);
const bootstrap={config_version:2,targets:[{name:'one'}],limits:{regression_percent:10}};
let stored;
const storage={getItem(){return stored},setItem(key,value){stored=value},removeItem(){stored=null}};
const context={assert,structuredClone,sessionStorage:storage,bootstrap,get stored(){return stored},set stored(value){stored=value},
 document:{querySelector(){return null},addEventListener(){}},window:{addEventListener(){}}};
await (await loadApp(context)).run(`
(async()=>{
state.bootstrap={config:{...bootstrap,limits:{...bootstrap.limits,regression_rate_points:5}},
 limits_schema:{properties:{regression_rate_points:{default:5}}}};
for(const value of [undefined,null,7]){
 const config=structuredClone(bootstrap);config.limits.regression_rate_points=value;
 stored=JSON.stringify({bootstrap,config});
 await restoreDraft();
 assert.notEqual(stored,null);
 assert.equal(state.config.limits.regression_rate_points,value ?? 5);
 assert.equal(state.config.limits.regression_percent,10);
}
stored=JSON.stringify({bootstrap:{...bootstrap,config_version:3},config:bootstrap});
await restoreDraft();assert.equal(stored,null);
})()
`);
'''.replace(
        'PATH', json.dumps(str(static / 'app.js')))
    result = subprocess.run([node, '--input-type=module', '-'], input=script,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
