"""Disk-owned CLI runs are view-only and do not block web runs."""
import pytest

from tests.test_ui_navigation import run_browser_script


def test_cli_notice_leaves_start_enabled_and_live_detail_has_no_stop():
    run_browser_script(r"""
const page=await browser();await page.run('init()');
await page.run(`
(async()=>{
  api=async()=>({active_run_id:null,disk_active_id:'cli',runs:[{id:'cli',state:'running'}]});
  await refreshRuns();assert.equal(state.active,null);assert.equal(state.diskActive,'cli');
  currentRequestPlan=()=>({});currentSettingErrors=()=>[];currentResourceErrors=()=>[];tokenizerSetupReady=()=>true;
  assert.equal(canStartRun(),true);
  assert.match(newActiveNotice(),/Running from the CLI/);assert.doesNotMatch(newActiveNotice(),/stop it/);
  state.detail={id:'cli',state:'running',stoppable:false,config:state.config,events:[],live_requests:[]};
  renderDetail();assert.equal(state.active,null);assert.doesNotMatch(nodes['#main'].innerHTML,/data-action="stop"/);
  assert.match(nodes['#main'].innerHTML,/Running from the CLI/);
  let requests=0;api=async()=>{requests++;};await stopRun();assert.equal(requests,0);
})()
`);
""")


def test_memory_panel_discloses_separate_helper_memory():
    run_browser_script(r"""
const page=await browser();await page.run('init()');
page.run(`assert.match(renderResources({},{}),/helper.*separate process.*not included/);`);
""")


@pytest.mark.realtime(reason="renders the run view in a Node subprocess")
def test_external_run_activity_updates_without_hiding_requests_or_stopping_polling():
    run_browser_script(r"""
const page=await browser();await page.run('init()');
await page.run(`
(async()=>{
  nodes['#run-filter']={};nodes['#rail-runs']={};nodes['#rail-recent']={};
  const row={id:'cli',state:'running',activity:'suspended'};
  location.hash='#runs';
  state.active='web';state.diskActive=row.id;
  api=async path=>{
    if(path==='/api/storage')return {};
    assert.equal(path,'/api/runs');
    return {active_run_id:'web',disk_active_id:'cli',runs:[{id:'web',state:'running'},row]};
  };
  await pollRuns(state.routeVersion);
  assert.match(nodes['#main'].innerHTML,/data-state="suspended"/);
  assert.match(nodes['#rail-runs'].innerHTML,/Suspended/);
  setActive(null);assert.match(newActiveNotice(),/Suspended/);
  const record={id:'request-1',slot:0,status:'completed',target:'local',scenario:'connectivity'};
  state.detail={...row,stoppable:false,seq:0,config:state.config,live_requests:[record]};
  location.hash='#runs/cli';renderDetail();
  let scheduled=null;schedulePoll=callback=>{scheduled=callback;};
  let activity='no_recent_activity';
  api=async path=>{assert.ok(path.includes('/events?after='));return {seq:0,state:'running',activity,idle:true};};
  for(const title of ['Suspended','No recent activity','Running from the CLI']){
    assert.ok(nodes['#main'].innerHTML.includes('<h1>'+title+'</h1>'),title);
    const badgeLabel=title==='Running from the CLI'?'Running':title;
    assert.ok(nodes['#rail-runs'].innerHTML.includes(badgeLabel),badgeLabel);
    assert.deepEqual(state.detail.live_requests,[record]);
    assert.match(nodes['#main'].innerHTML,/data-live-slot="0"/);
    assert.doesNotMatch(nodes['#main'].innerHTML,/data-action="stop"/);
    if(title==='Running from the CLI')break;
    await pollDetail(state.routeVersion);assert.equal(scheduled,pollDetail);activity=null;
  }
  api=async path=>path.includes('/events?')?{seq:1,state:'interrupted',activity:null}:
    {id:'cli',state:'interrupted',config:state.config,live_requests:[record],report:null};
  refreshRuns=async()=>{};scheduled=null;
  await pollDetail(state.routeVersion);
  assert.equal(state.detail.state,'interrupted');assert.equal(scheduled,null);
  assert.doesNotMatch(nodes['#main'].innerHTML,/Suspended|Running from the CLI|No recent activity/);
})()
`);
""")
