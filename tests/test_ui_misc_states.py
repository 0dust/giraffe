"""Performance resets and rerun setup landings."""

import pytest

from tests.test_ux_catalogue import browser_logic

pytestmark = pytest.mark.realtime(reason="Runs the application ES modules in an external Node process.")


PERFORMANCE_SETUP = r"""
location.hash='#runs/saved-run';
state.detail={id:'saved-run',state:RESET==='terminal'?'running':'completed',config};
state.reportRouteActive=true;
renderDetail=()=>{};
nodes['#toast']={};
syncReportView();
const view=runViewState.reportView,loads=[];
view.target='local';view.window='full';
const runURL='/api/runs/saved-run';
api=(path,options)=>{
  if(path===runURL+'/compare'){
    assert.equal(options.method,'POST');
    assert.equal(JSON.parse(options.body).baseline_id,'reference');
    return {};
  }
  if(path===runURL)return {...state.detail,baseline_id:'reference'};
  assert(path.startsWith(runURL+'/performance'),path);
  return new Promise((resolve,reject)=>loads.push({path,resolve,reject}));
};
async function resetPerformanceViaTransition(){
  if(RESET==='terminal'){
    state.detail.state='completed';syncReportView();
  }else{
    globalThis.FormData=class{get(){return 'reference';}};
    const button={},error={},dialog={open:true,close(){this.open=false;}};
    nodes['#comparison-dialog']=dialog;
    const form={dataset:{runId:'saved-run'},isConnected:true,
      querySelector:selector=>selector==='[type="submit"]'?button:error};
    await compareSavedRun({preventDefault(){},target:form});
    assert.equal(state.detail.baseline_id,'reference');
    assert.equal(dialog.open,false);
    assert.equal(error.hidden,true);
  }
  assert.equal(view.target,RESET==='terminal'?null:'local');
  assert.equal(view.window,RESET==='terminal'?null:'full');
}
"""


@pytest.mark.parametrize("reset", ["terminal", "comparison"])
@pytest.mark.parametrize("stale_first", [False, True])
def test_performance_reset_discards_queued_refresh_and_stale_completion(reset, stale_first):
    browser_logic(PERFORMANCE_SETUP.replace("RESET", repr(reset)) + r"""
const old=loadPerformance({force:true});
await loadPerformance({force:true});
assert.equal(loads.length,1);
await resetPerformanceViaTransition();
const fresh=loadPerformance({force:true});
assert.equal(loads.length,2);
assert.equal(loads[1].path,runURL+'/performance'+(view.target?'?target=local&window=full':''));
if(STALE_FIRST){
  loads[0].reject(new Error('Superseded request'));await old;
  assert.equal(view.pending,true);
  assert.equal(view.error,'');
  assert.equal(view.performance,null);
}
const latest={targets:[]};
loads[1].resolve(latest);await fresh;
assert.equal(loads.length,2,'the obsolete queued refresh must not start');
if(!STALE_FIRST){
  loads[0].resolve({targets:[{target:'obsolete'}]});await old;
}
assert.equal(view.performance,latest);
assert.equal(view.pending,false);
assert.equal(view.error,'');
""".replace("STALE_FIRST", str(stale_first).lower()))


@pytest.mark.parametrize("reset", ["terminal", "comparison"])
def test_performance_reset_clears_error_before_loading_and_accepts_a_new_queued_refresh(reset):
    browser_logic(PERFORMANCE_SETUP.replace("RESET", repr(reset)) + r"""
const old=loadPerformance({force:true});
loads[0].reject(new Error('Previous performance error'));await old;
assert.equal(view.error,'Previous performance error');
await resetPerformanceViaTransition();
assert.equal(view.error,'','reset must clear the previous warning immediately');
assert.equal(view.performance,null);
assert.equal(view.pending,false);
assert.equal(view.lastFetch,0);

const fresh=loadPerformance();
await loadPerformance({force:true});
assert.equal(loads.length,2);
loads[1].resolve({targets:[]});await fresh;
assert.equal(loads.length,3,'an explicit refresh queued after the reset still runs');
const latest={targets:[]};
loads[2].resolve(latest);await Promise.resolve();
assert.equal(view.performance,latest);
assert.equal(view.pending,false);
""")


@pytest.mark.parametrize(("step", "model", "landing"), [(1, "test", 1), (2, "", 1), (2, "test", 2)])
def test_rerun_landing_clears_return_to_review(step, model, landing):
    browser_logic(r"""
const saved=structuredClone(config);delete saved.config_version;
state.detail={config:saved};
state.setupStep=2;state.returnToReview=true;
api=async(path,options)=>{
  assert.equal(path,'/api/config/draft');
  assert.equal(options.body,JSON.stringify(saved));
  const draft=structuredClone(config);draft.targets[0].model=MODEL;
  return {config:draft};
};
await rerun({step:STEP});
assert.equal(state.setupStep,LANDING);
assert.equal(state.focusSetupOnEntry,LANDING===2);
assert.equal(state.returnToReview,false);
const go=[];
navigateSetup=step=>go.push(step);
await listeners.click({target:{closest:selector=>selector==='[data-action]'?{dataset:{action:'setup-next'}}:null}});
assert.deepEqual(go,[LANDING+1]);
""".replace("MODEL", repr(model)).replace("STEP", str(step)).replace("LANDING", str(landing)))


def test_failed_or_stale_rerun_keeps_the_review_edit():
    browser_logic(r"""
state.setupStep=3;
state.detail={config};
nodes['#toast']={};
const go=[];
navigateSetup=step=>go.push(step);
await listeners.click({target:{closest:selector=>selector==='[data-setup-step]'?{dataset:{setupStep:'1',reviewEdit:'true'}}:null}});
assert.deepEqual(go,[1]);
assert.equal(state.returnToReview,true);
api=async()=>{throw new Error('Invalid saved config');};
await rerun();
assert.equal(state.returnToReview,true);
assert.equal(nodes['#toast'].textContent,'Invalid saved config');
let finish;
api=()=>new Promise(resolve=>finish=resolve);
const old=rerun();
state.routeVersion++;
finish({config});await old;
assert.equal(state.returnToReview,true);
""")
