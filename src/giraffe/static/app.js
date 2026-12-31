import {configureGatewayAccess, configureGatewayPolicy, gatewayPolicySettings, positiveBoundErrors, inferSetupPreset, configureLoadTest, loadTestIssues, loadTestSettings, loadFieldName, convertExpectedAnswer, datasetCaseFromValues, messagesFromValues, toolsFromValues, stackDetails, stackRowText, stackToolsText, messageType, messageExcerpt, contentText, imageCount, imagesLabel, questionChars, usesTools, MESSAGE_TYPE_LABELS, EDITOR_ORIGIN, EDITOR_CALL, EDITOR_SCHEMA, linkToolResults, answersCallValue, changeDatasetScorer, configureJudging, configureSessions, configureMultiUser, multiUserSettings, configureProfiles, parseLogprobSettings, parseToolFixtures, effectiveProfileDefaults, configureTests, configureRunLimits, limitValue, optionDefault, optionValue, sameConfig} from './form-config.mjs?v=20261028-results-merge-ci';
import {patchMarkup, escape, icon, number, performanceNumber, counted, ms, date, elapsed, kneeTimeLimit, duration, human, runPath, linkRun, notice, metric, coatGeometry, RUN, RUN_IN_PROGRESS_STATES, RUN_TERMINAL_STATES, activeState, statusLabels, statusIcons, createRunView, inProgress, renderRequestTermination, renderRequestTimings, checkGroups, checkGuide, catalogTitle, loadSizes, loadShapes, loadTitles, loadInterferenceTitle, loadPointIdentity, loadShapeLabel, loadPointLabel, loadElapsed, summaryReport, infoHelp, resultActions, renderDiagnostics, createRunViewState, runActivity, runOutcome, answerChecks, answerCheckLabel} from './run-view.mjs';


// A live run never moves backwards: stopping does not return to running/queued, and a terminal run does not become active again.
function nextLiveRunState(previous, incoming, {stopRequested=false}={}) {
  if(RUN_TERMINAL_STATES.includes(previous)&&!RUN_TERMINAL_STATES.includes(incoming))return previous;
  if((previous===RUN.STOPPING||stopRequested)&&[RUN.RUNNING,RUN.QUEUED].includes(incoming))return RUN.STOPPING;
  return incoming;
}

// Connection-test values from src/giraffe/preflight.py, plus the local pending state.
const DISCOVERY={PENDING:'pending',CONNECTED:'connected',UNVERIFIED:'unverified',NEEDS_MODEL:'needs_model',ERROR:'error'};
const DISCOVERY_USABLE=[DISCOVERY.CONNECTED,DISCOVERY.UNVERIFIED];

const clone = (value) => structuredClone(value);
// Credentials live only in this tab, outside config, exports and browser storage.
let sessionAPIKey = null;
function apiKeyFor(url) {
  return sessionAPIKey && sessionAPIKey.url === url?.trim() ? sessionAPIKey.key : '';
}
function sessionAPIKeys(config) {
  const target=config.targets?.[0],key=apiKeyFor(target?.url);
  return key ? [{target:target.name,url:target.url,api_key:key}] : [];
}
function clearAPIKey() {
  sessionAPIKey=null;
  const input=$('#new-run-form')?.elements.api_key;
  if(input)input.value='';
}
function updateAPIKeySummary() {
  const form=$('#new-run-form'),summary=$('#connection-auth > summary');
  if(!form||!summary)return;
  const key=apiKeyFor(form.elements.url.value),ref=form.elements.api_key_env?.value.trim();
  $('.row-value',summary).textContent=key?'Set for this tab':ref||'Not set';
}
// Review edits set returnToReview until review or a fresh setup landing clears it.
const state = {bootstrap:null, runs:[], storage:null, storageUnavailable:false, cleanup:null, cleanupResult:null, baselines:[], detail:null, config:null, active:null, diskActive:null, routeVersion:0, setupNavigationSequence:0, poll:null, pollGeneration:0, handoff:null, listOwed:null, listRead:false, listRetryAt:0, filter:'all', historySearch:'', submitting:false, openTest:null, configView:'form', jsonDraft:null, jsonBase:null, configRevision:0, configBusy:false, showAvailableTests:false, formMode:'normal', formRestartTarget:null, requestPreview:null, previewSequence:0, planTimer:null, setupPreset:null, catalogueFilter:'all', catalogueCategory:'all', catalogueSearch:'', setupStep:1, focusSetupOnEntry:false, returnToReview:false, modelDiscovery:null, modelDiscoverySequence:0, connectionTestsInFlight:0, autoModel:null, datasetSelection:[], datasetImportSequence:0, judgeEditorOpen:null, datasetImport:null, datasetEditor:null, datasetTry:null, loadPanels:{}, limitValues:{}, jsonValidation:null};
// The run report view reads app data only through this source and its own view state.
const runViewSource={get detail(){return state.detail;},get bootstrap(){return state.bootstrap;},get baselines(){return state.baselines;},get runs(){return state.runs;},
  get routeVersion(){return state.routeVersion;},get reportRouteActive(){return state.reportRouteActive;},plannedRequests:detail=>plannedRequests(detail),keepPending:id=>keepPending(id)};
const runViewEnv={get document(){return document;},get window(){return window;},get location(){return typeof location==='undefined'?undefined:location;},get history(){return typeof history==='undefined'?undefined:history;},
  get ResizeObserver(){return typeof ResizeObserver==='undefined'?undefined:ResizeObserver;},get setTimeout(){return typeof setTimeout==='function'?(...args)=>setTimeout(...args):undefined;},now:()=>Date.now(),
  patch:(...args)=>patchHTML(...args),rerender:()=>renderDetail(),openLiveRequest:slot=>openLiveRequest(slot),guardHeroActions:guard=>{state.heroActionGuard=guard;}};
// Server reads for the run report: the same endpoints and JSON shapes the report always used.
const runViewData={
  loadPerformance:(target,window)=>{const params=Object.entries({target,window}).filter(([,value])=>value!=null).map(([key,value])=>`${key}=${encodeURIComponent(value)}`).join('&');return api(`${runPath(state.detail.id)}/performance${params?'?'+params:''}`);},
  loadRequest:id=>api(`${runPath(state.detail.id)}/requests/${encodeURIComponent(id)}`),
  loadConditionRequests:({conditionId,target,status,page,pageSize})=>api(`${runPath(state.detail.id)}/conditions/${encodeURIComponent(conditionId)}/requests?${Object.entries({target,status,page,page_size:pageSize}).map(([key,value])=>`${key}=${encodeURIComponent(value)}`).join('&')}`),
  loadFindingEvidence:ids=>ids.map(id=>runViewData.loadRequest(id))};
// Server-side actions the run report offers; the UI keeps its existing dialogs and flows.
const runViewActions={renderSavedAnalysis:()=>renderSavedAnalysisActions(),saveBaseline:()=>openBaselineDialog(),runAgain:options=>rerun(options),compareWithBaseline:()=>openComparisonDialog(),keepRun:()=>toggleKept(),chooseNextChecks:()=>rerun({step:2}),download:kind=>({href:`${runPath(state.detail.id)}/${{config:'config.json',reproduction:'reproduction.json'}[kind]||`report.${kind}`}`})};
const runViewState=createRunViewState();
const runView=createRunView({source:runViewSource,view:runViewState,env:runViewEnv,data:runViewData,actions:runViewActions});
const {badge,requestStatus,conditionInfo,testLabel,scenarioLabel,requestIdentityContent,renderRequestContext,renderPhases,renderLoadTestResults,reportConfig,userStopped,bestKnownCounts,renderRequestCounts,renderAllRequests,renderTests,refreshConditionDialog,closeConditionDialog,handleConditionClick,syncAllRequestsFilter,focusMosaicStart,keepButton,renderGuidance,reportRoute,reportRouteKey,reportToken,reportStillShown,sameReportVisit,resetPerformance,syncReportView,chooseReportTab,syncPerformanceSelection,renderReportToolbar,hidePerformanceTooltip,handlePerformanceClick,renderPerformance,loadPerformance,focusComparisonEvidence,revealReportSection,renderReport,renderChecks,liveStopReasons,conditionEvidenceIdentityText,closeRequestEvidence,openRequest,$,$$,handleReportNavigationClick,handleMosaicAction,handleReportSelectionClick,handleReportAction,handleReportChange,handleReportKeydown,hideSpotTip,refreshSpotTip,positionFieldHelp,handleSpotKeydown,handleFocusOut,handlePointerOut,handlePointerOver,handleFocusIn,handlePointerMove,handleToggle,handleResize,handleScroll,handleDialogClose,handleDialogCancel}=runView;
state.setupWorkspace=null;
function resetJsonDraft(){state.jsonDraft=null;state.jsonBase=null;}
const diskSize = (value) => {const size=Number(value || 0),units=['B','KiB','MiB','GiB','TiB'],i=size>0?Math.min(4,Math.floor(Math.log(size)/Math.log(1024))):0;return `${number(size/1024**i,i?1:0)} ${units[i]}`;};

const landedItems=new Set(),landingAnimations=new Set(),terminalRequests=new Map();
let landedRun=null;
function cancelLandings(root=null) {
  for(const animation of landingAnimations)if(!root||root.contains(animation.effect.target)){animation.cancel();landingAnimations.delete(animation);}
}
function syncLiveRun() {
  if(landedRun!==state.detail?.id){cancelLandings();landedRun=state.detail?.id;landedItems.clear();terminalRequests.clear();}
  if(!activeState(state.detail)||window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)cancelLandings();
}
window.matchMedia?.('(prefers-reduced-motion: reduce)').addEventListener?.('change',event=>{if(event.matches)cancelLandings();});
function stableLiveRequests(records) {
  syncLiveRun();
  return records.map(record=>{
    if(record.slot==null)return record;
    const previous=terminalRequests.get(record.slot),reused=previous?.id&&record.id&&previous.id!==record.id;
    if(previous&&!reused&&inProgress(record.status)){
      console.warn('Ignoring regressed live request status',{run:state.detail.id,slot:record.slot,status:record.status});
      return {...record,...previous,id:record.id || previous.id};
    }
    if(reused)terminalRequests.delete(record.slot);
    if(!inProgress(record.status))terminalRequests.set(record.slot,{...record});
    return record;
  });
}
function landOnce(element,identity) {
  if(landedItems.has(identity))return;
  landedItems.add(identity);
  if(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches||document.hidden||!element.isConnected||element.closest('details:not([open])')||!element.getClientRects().length||window.getComputedStyle?.(element).visibility==='hidden')return;
  const animation=element.animate([{opacity:0},{opacity:1}],{duration:400,easing:'cubic-bezier(.2,.8,.2,1)',fill:'none'});
  landingAnimations.add(animation);
  animation.finished.then(()=>{animation.cancel();landingAnimations.delete(animation);},()=>landingAnimations.delete(animation));
}
function patchHTML(parent,html,{landing=false}={}) {
  syncLiveRun();
  const pendingLandings=patchMarkup(parent,html,{document,cancel:cancelLandings,landing:landing?(current,wanted)=>{const before=current.getAttribute('data-state'),after=wanted.getAttribute('data-state');return RUN_IN_PROGRESS_STATES.includes(before)&&after&&!inProgress(after)&&after!=='idle';}:null});
  if(!pendingLandings)return;
  for(const popover of $$('.field-help:popover-open',parent))positionFieldHelp(popover);
  for(const [element,identity] of pendingLandings)landOnce(element,identity);
}
// A giraffe coat is a Voronoi diagram: each site owns the plane nearest to it.
// layout lets a partial last page reuse a full page's spot size and columns, so 2 leftover requests stay 2 normal spots.


function openLiveRequest(slot) {
  const r=(state.detail.live_requests || []).find(r=>r.slot===slot);if(!r)return;
  const dialog=$('#request-dialog');
  dialog.innerHTML=`<div class="dialog-head"><div><div class="eyebrow">Live request</div><h2 id="request-title">${escape(testLabel(r))}</h2><p class="hint">${escape(conditionInfo(r).purpose)}</p></div><button class="button ghost" data-action="close-dialog" aria-label="Close request evidence">✕</button></div><div class="dialog-body">${renderRequestContext(r,state.detail.live_requests)}${renderRequestTermination(r)}<div class="live-request-status" data-status-slot="${r.slot}" data-request-id="${escape(r.id)}">${badge(requestStatus(r))}</div><p class="hint">Evidence snapshot at opening; status updates live. Full evidence is available when the run finishes.</p><dl class="metrics-grid">${metric('Transport',r.status)}${metric('Elapsed',ms(r.elapsed_ms))}${renderRequestTimings(r)}${metric('Answer',r.score===true?'Correct':r.score===false?'Incorrect':'Unscored')}${metric('Endpoint',r.target)}</dl></div>`;dialog.showModal();
}
function renderOutcomeStrip() {
  const finished=state.runs.filter(r=>!activeState(r)),tally=key=>finished.filter(r=>runOutcome(r)===key).length;
  const stats=[['Runs',number(state.runs.length),''],['Passed',number(tally('pass')),'pass'],['Failed',number(tally('fail')),'fail'],['Latest',(rel=>!rel?'—':rel==='now'||!/^\d+[mhd]$/.test(rel)?rel:`${rel} ago`)(relativeTime(state.runs[0]?.started_at)),'']];
  return `<section class="outcome-overview"><dl class="run-stats">${stats.map(([label,value,kind])=>`<div class="${kind}"><dt>${label}</dt><dd${/^\d+$/.test(value)?` data-count="${value}"`:''}>${escape(value)}</dd></div>`).join('')}</dl><div class="outcome-track"><div class="viz-heading"><h2>Run outcomes</h2><span class="hint">${number(state.runs.length)} ${state.runs.length===1?'run':'runs'} · newest first</span></div><div class="outcome-strip">${state.runs.map(r=>`<a href="${linkRun(r.id)}" class="outcome-segment ${runOutcome(r)}" aria-label="${escape((r.targets || []).map(t=>t.model).join(', '))}: ${escape(statusLabels[runOutcome(r)] || runOutcome(r))}, ${date(r.started_at)}"><span class="sr-only">${escape(statusLabels[runOutcome(r)] || runOutcome(r))}</span></a>`).join('')}</div></div></section>`;
}
let heroEntered=false;
function renderHeroCoat() {
  const width=1440,height=760,cells=coatGeometry(64,width,height,{seed:23,inset:15,jitter:.95,relax:false}),entering=!heroEntered;heroEntered=true;
  return `<div class="hero-coat${entering?' is-entering':''}" aria-hidden="true"><svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="xMidYMid slice">${cells.map(({site,points},i)=>`<polygon points="${points}" style="--i:${i};--x:${(site[0]/width).toFixed(3)};--y:${(site[1]/height).toFixed(3)}"/>`).join('')}</svg></div>`;
}
const themeIcons={dark:'<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="3.5"/><path d="M10 2.5v2M10 15.5v2M2.5 10h2M15.5 10h2M4.7 4.7l1.4 1.4M13.9 13.9l1.4 1.4M4.7 15.3l1.4-1.4M13.9 6.1l1.4-1.4"/></svg>',light:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M15.5 12.2A6.5 6.5 0 0 1 7.8 4.5a6.5 6.5 0 1 0 7.7 7.7Z"/></svg>'};
function toggleRail(force) {
  const root=document.documentElement,collapsed=force ?? !root.classList.contains('rail-collapsed');
  root.classList.toggle('rail-collapsed',collapsed);
  try{localStorage.setItem('giraffe-rail',collapsed?'collapsed':'open');}catch{}
  const button=$('[data-action="toggle-rail"]');if(button){button.setAttribute('aria-expanded',String(!collapsed));button.setAttribute('aria-label',collapsed?'Expand sidebar':'Collapse sidebar');}
}
function setTheme(theme) {
  document.documentElement.dataset.theme=theme;
  try{localStorage.setItem('giraffe-theme',theme);}catch{}
  const toggle=$('[data-action="theme"]');if(toggle){toggle.setAttribute('aria-label',`Switch to ${theme==='dark'?'light':'dark'} theme`);toggle.innerHTML=themeIcons[theme==='dark'?'dark':'light'];}
}
const commandIcons={go:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h12m-5-5 5 5-5 5"/></svg>',plus:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v12M4 10h12"/></svg>',history:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3.5 10a6.5 6.5 0 1 0 2-4.7M3.5 3.5v3h3M10 6.5V10l2.5 1.5"/></svg>',theme:'<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="6.5"/><path d="M10 3.5v13a6.5 6.5 0 0 0 0-13Z" fill="currentColor"/></svg>',bolt:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M11 2.5 4.5 11H10l-1 6.5L15.5 9H10z"/></svg>',keys:'<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="2.5" y="5" width="15" height="10" rx="2"/><path d="M5.5 8h1M9.5 8h1M13.5 8h1M6.5 12h7"/></svg>'};
const commandItems=[{label:'New run',key:'N',icon:'plus',group:'Navigate',action:()=>startNewRun()},{label:'Runs',key:'G R',icon:'history',group:'Navigate',action:()=>{location.hash='#runs';}},{label:'Primary action',key:'⌘ ↵',icon:'bolt',group:'Actions',action:()=>primaryAction()},{label:'Toggle sidebar',key:'[',icon:'keys',group:'Actions',action:()=>toggleRail()},{label:'Toggle theme',key:'',icon:'theme',group:'Actions',action:()=>setTheme(document.documentElement.dataset.theme==='light'?'dark':'light')},{label:'Shortcuts',key:'?',icon:'keys',group:'Actions',action:()=>openCommands(true)},{label:'Commands',key:'⌘ K',icon:'go',group:'Actions',action:()=>openCommands()}];
let commandList=commandItems;
function openCommands(shortcuts=false) {
  if(state.setupWorkspace)return;
  const dialog=$('#command-dialog');
  const recent=shortcuts?[]:state.runs.slice(0,5).map(run=>({label:(run.targets || []).map(t=>t.model).filter(Boolean).join(', ') || 'Unknown model',key:'',meta:relativeTime(run.started_at),icon:'go',group:'Recent runs',status:runOutcome(run),action:()=>{location.hash=linkRun(run.id);}}));
  commandList=shortcuts?commandItems.filter(item=>item.key):[...commandItems,...recent];
  const groups=[...new Set(commandList.map(item=>item.group))];
  dialog.innerHTML=`<div class="dialog-head command-head">${shortcuts?'<h2 id="command-title">Keyboard shortcuts</h2>':`<h2 id="command-title" class="sr-only">Go to…</h2><svg class="command-search-icon" viewBox="0 0 20 20" aria-hidden="true"><circle cx="9" cy="9" r="5.5"/><path d="m13 13 3.5 3.5"/></svg><label class="sr-only" for="command-search">Find a command</label><input id="command-search" placeholder="Type a command or search runs…" autocomplete="off">`}<button class="text-button" data-action="close-commands" aria-label="Close commands"><kbd>Esc</kbd></button></div><div class="command-list">${groups.map(group=>`<div class="command-group" role="group" aria-label="${escape(group)}"><p class="command-group-title">${escape(group)}</p>${commandList.map((item,i)=>item.group!==group?'':`<button class="command-item" data-command="${i}">${item.status?`<span class="command-glyph status-spot ${escape(item.status)}" aria-hidden="true"></span>`:`<span class="command-glyph" aria-hidden="true">${commandIcons[item.icon] || ''}</span>`}<span class="command-label">${escape(item.label)}</span>${item.meta?`<span class="command-meta">${escape(item.meta)}</span>`:''}${item.key?`<kbd>${escape(item.key)}</kbd>`:''}</button>`).join('')}</div>`).join('')}</div><p class="command-hint"><span><kbd>↑</kbd><kbd>↓</kbd> navigate</span><span><kbd>↵</kbd> select</span><span><kbd>Esc</kbd> close</span></p>`;
  if(!dialog.open)dialog.showModal();(shortcuts?$('.command-item',dialog):$('#command-search'))?.focus();
}
function primaryAction() {
  if(state.setupWorkspace)return;
  if(document.querySelector('dialog[open]'))return;
  const main=$('#main');
  const action=$$('.button.primary',main).find(el=>!el.disabled&&!el.classList.contains('danger')&&el.id!=='cleanup-confirm'&&el.getClientRects().length);
  action?.click();
}
function initReticulate() {
  let theme='dark';try{theme=localStorage.getItem('giraffe-theme') || theme;}catch{}
  setTheme(theme==='light'?'light':'dark');
  toggleRail(document.documentElement.classList.contains('rail-collapsed'));
}

function expireAccess() {
  if(!state.accessExpired){
    connectionError('Giraffe was restarted. Open the new link printed by giraffe ui in your terminal.');
    state.accessExpired=true;
    applyPollMode();
  }
  return Object.assign(new Error('Access expired.'),{status:401});
}
async function api(path, options={}) {
  if(state.accessExpired)throw expireAccess();
  let response;
  try { response = await fetch(path,{...options,headers:{'Content-Type':'application/json',...(options.headers || {})}}); }
  catch(error) { if(error.name==='AbortError')throw error;throw new Error('The local UI server could not be reached. Check that giraffe ui is still running.'); }
  if(response.status===401)throw expireAccess();
  let body;
  try { body = await response.json(); } catch(error) { if(error.name==='AbortError')throw error;throw new Error(`The local server returned an unreadable response (${response.status}).`); }
  if (!response.ok) {
    if(response.status===404 && (path.startsWith('/api/config/')||path==='/api/datasets/preview'||path==='/api/runs/try-example')){
      const error=new Error('The running Giraffe server does not support this configuration operation. Restart giraffe ui from the updated installation, then refresh this page and try again.');
      error.status=response.status;throw error;
    }
    const detail = body.detail || body.errors || body.error || `Request failed (${response.status}).`;
    const clean = message => message.replace(/^body:\s*/,'').replace(/^Value error,\s*/,'');
    const message = Array.isArray(detail) ? detail.map(e => {
      if(typeof e==='string')return clean(e);
      const location=(e.loc || []).filter((part,i)=>i!==0||part!=='body').join('.');
      return `${location?location+': ':''}${clean(e.msg || JSON.stringify(e))}`;
    }).join('\n') : clean(typeof detail === 'string' ? detail : JSON.stringify(detail));
    const error = new Error(message);error.status=response.status;if(typeof body.server_message==='string')error.serverMessage=body.server_message;error.errors=Array.isArray(detail)?detail.filter(item=>item&&typeof item==='object').map(item=>({...item,field:item.field||(item.loc||[]).filter(part=>!['body','config'].includes(part)).join('.')||'config'})):[];throw error;
  }
  return body;
}
function toast(message) { const el=$('#toast');el.textContent=message;el.hidden=false;setTimeout(()=>{el.hidden=true;},4500); }
function connectionError(message='') { if(state.accessExpired)return;if(document.body)document.body.dataset.runner=message?'unavailable':'connected';$('#connection-error').textContent=message;$('#connection-error').hidden=!message; }
function setActive(id) {
  if(state.detail?.id===id&&!activeState(state.detail))id=null;
  state.active=id || null;
  updateTitle();
  const link=$('#active-run-link');link.hidden=!id;link.href=id?linkRun(id):'#runs';
  const html=id?`${badge(RUN.RUNNING,'Run in progress',{state:RUN.RUNNING})}<span aria-hidden="true"> →</span>`:'';if(link.innerHTML!==html)link.innerHTML=html;
}
function updateNav(section, label) {
  renderRailRuns();
  $('#nav-runs').classList.toggle('current',section==='runs');$('#nav-new').classList.toggle('current',section==='new');$('#nav-new').hidden=false;
  $('#nav-runs').setAttribute('aria-current',section==='runs'?'page':'false');$('#nav-new').setAttribute('aria-current',section==='new'?'page':'false');
  $('#breadcrumb').textContent=label;
  state.pageLabel=label;updateTitle();
}
function updateTitle() {
  const run=(state.detail?.id===state.active?state.detail:null)||state.runs.find(run=>run.id===state.active);
  const label=run?.label||run?.targets?.map(target=>target.model).filter(Boolean).join(', ')||run?.config?.targets?.map(target=>target.model).filter(Boolean).join(', ')||state.pageLabel||'Run';
  document.title=state.active?`● In progress · ${label} · Giraffe`:`${state.pageLabel||'Giraffe'}${state.pageLabel?' · Giraffe':''}`;
}
function pageVisible() { return document.visibilityState!=='hidden'; }
function storageVisible() { return pageVisible()&&(location.hash==='#runs'||Boolean($('#storage-dialog')?.open)); }
function clearPoll() { if(state.poll!=null)clearTimeout(state.poll);state.poll=null; }
function cancelLiveFetch() { state.eventAbort?.abort();state.eventAbort=null; }
function pollCurrent(version, generation) { return version===state.routeVersion&&generation===state.pollGeneration&&!state.accessExpired&&pageVisible(); }
function schedulePoll(callback, version, delay=1800) {
  const generation=state.pollGeneration;
  clearPoll();if(!pollCurrent(version,generation))return;
  state.poll=setTimeout(()=>{state.poll=null;if(pollCurrent(version,generation))return callback(version,{generation});},Math.max(300,delay,(state.eventPollAfter || 0)-Date.now()));
}
function applyPollMode(delay) {
  clearPoll();cancelLiveFetch();++state.pollGeneration;
  if(delay===undefined&&pageVisible())state.pollStatusOnly=location.hash!=='#runs'&&location.hash!=='#new'&&!reportRoute();
  if(delay===null||state.accessExpired||!pageVisible())return;
  let callback,nextDelay=300;
  if(state.pollStatusOnly){if(state.active)callback=pollRunStatus;}
  else if(location.hash==='#new'){callback=pollNew;nextDelay=state.active?300:10000;}
  else if(!reportRoute())callback=pollRuns;
  else if(state.reportRouteActive&&state.detail?.id===reportRoute().id&&(activeState(state.detail)||handoffOwed()))callback=pollDetail;
  else if(state.active)callback=pollRunStatus;
  // An owed runs list must not hold up live events for a known active run: read it beside them.
  if(state.listOwed){if(callback)readOwedListBeside();else callback=pollOwedList;}
  if(callback)schedulePoll(callback,state.routeVersion,delay??nextDelay);
}
// A run that finished in view still owes that route visit its final report.
function handoffOwed() { const h=state.handoff;return Boolean(h&&h.id===state.detail?.id&&h.version===state.routeVersion); }
async function refreshStorage(current=()=>true) {
  if(!storageVisible())return;
  try{const storage=await api('/api/storage');if(!current())return;state.storage=storage;state.storageUnavailable=false;}
  catch{if(!current())return;state.storage=null;state.storageUnavailable=true;}
}
// Reads and writes share a clock: arrival order alone cannot establish freshness.
const runWrites=new Map(),runListReads=new Set(),runDetailReads=new WeakMap();
let runWriteClock=0;
function runWriteEntry(id){
  if(!runWrites.has(id))runWrites.set(id,{sequence:0,pending:new Set(),readers:0,reads:new Set(),confirmed:0,comparison:0,keep:null,latestKeep:0,detail:null,detailStart:0,detailKept:false});
  return runWrites.get(id);
}
function retireRunWrites(id,entry){
  if(![...entry.reads].some(read=>read.start<entry.detailStart))entry.detail=null;
  if(runWrites.get(id)===entry&&!entry.pending.size&&!entry.readers&&![...runListReads].some(start=>start<entry.confirmed))runWrites.delete(id);
}
function beginRunWrite(id,kind){
  const entry=runWriteEntry(id),write={entry,kind,sequence:++entry.sequence};
  entry.pending.add(write);
  if(kind==='keep')entry.latestKeep=write.sequence;
  return write;
}
function finishRunWrite(id,write){write.entry.pending.delete(write);retireRunWrites(id,write.entry);}
function confirmRunWrite(id,write,value){
  const entry=write.entry;
  if(write.kind==='keep'&&entry.latestKeep!==write.sequence)return false;
  entry.confirmed=++runWriteClock;
  if(write.kind==='keep'){
    entry.keep={at:entry.confirmed,value};
    const row=state.runs.find(run=>run.id===id);if(row)row.kept=value;
    if(state.detail?.id===id)state.detail.kept=value;
    if(row&&typeof location!=='undefined'&&location.hash==='#runs'&&!state.reportRouteActive)renderRunsIfChanged();
  }else entry.comparison=entry.confirmed;
  return true;
}
function keepPending(id){return [...(runWrites.get(id)?.pending||[])].some(write=>write.kind==='keep');}
// Only older readers need a private, immutable snapshot of a newer payload.
async function fetchRunDetail(id,{handoff=false}={}){
  const entry=runWriteEntry(id),start=++runWriteClock,read={id,entry,start,handoff:false};
  entry.readers++;entry.reads.add(read);
  try{
    let detail=await api(runPath(id));
    // A pre-comparison read cannot be final. Reuse the newer refetch, or fetch now.
    if(entry.comparison>start&&entry.detailStart<entry.comparison)detail=await fetchRunDetail(id);
    if(entry.detailStart>start)detail=JSON.parse(entry.detail);
    else {
      entry.detailStart=start;entry.detailKept=detail.kept;
      entry.detail=[...entry.reads].some(reader=>reader.start<start)?JSON.stringify(detail):null;
    }
    if(entry.keep&&entry.keep.at>entry.detailStart)detail.kept=entry.keep.value;
    read.start=entry.detailStart;read.handoff=handoff;runDetailReads.set(detail,read);
    if(handoff)entry.readers++;
    return detail;
  }finally{if(!read.handoff)entry.reads.delete(read);entry.readers--;retireRunWrites(id,entry);}
}
// Report consumers hold their reader through the await handoff, then reconcile before assignment.
function reconcileRunDetail(detail){
  const read=runDetailReads.get(detail);if(!read)return detail;
  runDetailReads.delete(detail);
  const {id,entry,start,handoff}=read;
  try{
    if(entry.detailStart>start)detail=JSON.parse(entry.detail);
    if(entry.keep&&entry.keep.at>entry.detailStart)detail.kept=entry.keep.value;
    return detail;
  }finally{if(handoff){entry.reads.delete(read);entry.readers--;retireRunWrites(id,entry);}}
}
let listedDirectoryIds=new Set();
async function refreshRuns({includeStorage=true,current=()=>true}={}) {
  const diskRowsAtStart=state.storage?.runs || [];
  const start=++runWriteClock;runListReads.add(start);
  let runs;
  try{[runs]=await Promise.allSettled([api('/api/runs'),includeStorage&&refreshStorage(current)]);
    if(!current())return;
    if(runs.status==='fulfilled')for(const row of runs.value.runs||[]){
      const entry=runWrites.get(row.id),keep=entry?.keep;
      if(keep&&keep.at>start)row.kept=entry.detailStart>keep.at?entry.detailKept:keep.value;
    }
  }finally{runListReads.delete(start);for(const [id,entry] of runWrites)retireRunWrites(id,entry);}
  if(runs.status==='rejected')throw runs.reason;
  const data=runs.value;state.runs=data.runs || [];if(state.listOwed&&start>state.listOwed)state.listOwed=null;
  // A storage scan may see a folder that History omits, or one created after this list read began.
  listedDirectoryIds=new Set([...diskRowsAtStart,...state.runs].map(row=>row.id));
  state.diskActive=data.disk_active_id || null;setActive(data.active_run_id);$('#run-count').textContent=state.runs.length || '';renderRailRuns();return data;
}
async function runEvents(id, after=0, generation=state.pollGeneration) {
  cancelLiveFetch();
  const controller=typeof AbortController==='function'?new AbortController():null;
  state.eventAbort=controller;
  state.eventPollAfter=Date.now()+300;
  try{
    const delta=await api(`${runPath(id)}/events?after=${Number.isFinite(after)?after:0}`,controller?{signal:controller.signal}:{});
    if(controller?.signal.aborted)throw controller.signal.reason??(typeof DOMException==='function'?new DOMException('Aborted','AbortError'):Object.assign(new Error('Aborted'),{name:'AbortError'}));
    if(generation===state.pollGeneration)state.eventPollAfter=Date.now()+(delta.reset||delta.idle?1800:300);
    return delta;
  }finally{if(state.eventAbort===controller)state.eventAbort=null;}
}
function mergeRunEvents(detail, delta) {
  const events=delta.events || [],keys=['state','progress','live_request_count','live_request_summary','live_preparations','timeout_warnings','phases','error','abort_reason','scale_down_control'];
  for(const event of events)for(const key of keys)if(Object.hasOwn(event,key))detail[key]=event[key];
  for(const key of keys)if(Object.hasOwn(delta,key))detail[key]=delta[key];
  detail.activity=delta.activity ?? null;
  detail.seq=delta.seq;
  detail.events=[...(detail.events || []),...events].slice(-100);
  const records=new Map((detail.live_requests || []).map(record=>[record.slot,record]));
  for(const record of delta.records || []){
    // Named completions without a budget slot are report evidence, not mosaic traffic.
    if(!Number.isInteger(record.slot)||record.slot<0)continue;
    records.set(record.slot,{...records.get(record.slot),...record});
  }
  const through=detail.live_request_summary?.through_slot;
  detail.live_requests=[...records.values()].filter(record=>through==null||record.slot>through).sort((a,b)=>a.slot-b.slot).slice(-4096);
  const key=row=>JSON.stringify([row.target || '',row.condition?.id || row.condition_id || row.id || '']);
  const conditions=new Map((detail.live_conditions || []).map(row=>[key(row),row]));
  const checks=new Map((detail.live_checks || detail.report?.checks || []).map(row=>[key(row),row]));
  for(const row of delta.checks || []){const rows=row.condition || row.condition_id?conditions:checks;rows.set(key(row),{...rows.get(key(row)),...row});}
  detail.live_conditions=[...conditions.values()];detail.live_checks=[...checks.values()];
  if(detail.report)detail.report.checks=detail.live_checks;
  return detail;
}
function relativeTime(value) {
  const then=Date.parse(value);if(!Number.isFinite(then))return '';
  const seconds=Math.max(0,(Date.now()-then)/1000);
  return seconds<60?'now':seconds<3600?`${Math.floor(seconds/60)}m`:seconds<86400?`${Math.floor(seconds/3600)}h`:seconds<86400*7?`${Math.floor(seconds/86400)}d`:new Date(then).toLocaleDateString(undefined,{month:'short',day:'numeric'});
}
// The rail keeps the last few runs one click away, wherever the user is.
function renderRailRuns() {
  const list=$('#rail-runs'),section=$('#rail-recent');if(!list||!section)return;
  const current=location.hash.startsWith('#runs/')?decodeURIComponent(location.hash.slice(6).split('/')[0]):null;
  section.hidden=!state.runs.length;
  patchHTML(list,state.runs.slice(0,6).map(saved=>{
    const detail=state.detail?.id===saved.id?state.detail:null;
    const useDetail=detail&&(!activeState(detail)||(current===saved.id&&state.reportRouteActive&&detail.stoppable===false));
    const run=useDetail?{...saved,state:detail.state,activity:detail.activity,overall:detail.report?.overall || saved.overall}:saved;
    const model=(run.targets || []).map(t=>t.model).filter(Boolean).join(', ') || 'Unknown model',outcome=runOutcome(run);
    return `<li data-live-key="${escape(run.id)}"><a href="${linkRun(run.id)}" class="${run.id===current?'current':''}" ${run.id===current?'aria-current="page"':''} title="${escape(model)} · ${escape(statusLabels[outcome] || outcome)}"><span class="status-spot ${escape(outcome)}" aria-hidden="true">${statusIcons[outcome] || '?'}</span><span class="rail-run-model">${escape(model)}<small>${escape(statusLabels[outcome] || outcome)} · ${escape(relativeTime(run.started_at))} · ${escape(run.started_at?new Date(run.started_at).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'}):run.id)}</small></span></a></li>`;
  }).join(''));
}
// Route changes glide in; re-renders within a view (polling, toggles) stay still.
function focusRouteHeading() {const heading=$('#main h1');heading?.setAttribute('tabindex','-1');heading?.focus({preventScroll:true});}
function enterRoute() {
  focusRouteHeading();
  const main=document.querySelector?.('#main');
  if(!main?.animate||window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)return;
  main.animate([{opacity:0,transform:'translateY(8px)'},{opacity:1,transform:'none'}],{duration:420,easing:'cubic-bezier(.2,.8,.2,1)'});
  // Headline counts tick up from zero; the final text is always the real value.
  for(const element of main.querySelectorAll('[data-count]')){
    const target=Number(element.dataset.count),start=performance.now();if(!Number.isFinite(target)||target<2)continue;
    const tick=now=>{const t=Math.min(1,(now-start)/650),eased=1-Math.pow(1-t,3);element.textContent=t<1?Math.round(target*eased).toLocaleString():element.dataset.countText || target.toLocaleString();if(t<1)requestAnimationFrame(tick);};
    element.dataset.countText=element.textContent;requestAnimationFrame(tick);
  }
}
async function route() {
  if(location.hash!=='#new')pendingTimeoutSetting=null;
  if(state.setupWorkspace&&location.hash!=='#new'){
    cleanupQuestionWorkspace({resetContext:true});state.setupWorkspace=null;
  }
  const destination=reportRoute();
  const analysisDialog=$('#saved-analysis-dialog');
  if(analysisDialog?.open&&analysisDialog.dataset.route!==location.hash)closeSavedAnalysis();
  const comparisonFocus=runViewState.pendingComparisonFocus;runViewState.pendingComparisonFocus=null;
  runViewState.pendingReportReveal=null;
  if(!destination||!state.reportRouteActive||state.detail?.id!==destination.id)cancelStopConfirmationTimer({reset:true});
  if(destination&&state.reportRouteActive&&state.detail?.id===destination.id){
    const openedPerformance=destination.tab==='performance'&&runViewState.reportView.tab!=='performance';
    syncReportView();
    if(destination.tab){runViewState.reportView.tab=destination.tab;runViewState.reportView.explicit=true;}
    else {runViewState.reportView.tab='results';runViewState.reportView.explicit=false;}
    renderDetail();
    if(openedPerformance&&typeof fetch==='function')loadPerformance({force:true});
    if(destination.section)revealReportSection(destination.section);
    if(comparisonFocus?.id===destination.id&&comparisonFocus.hash===location.hash&&comparisonFocus.version===state.routeVersion)focusComparisonEvidence(comparisonFocus);
    if(destination.requestId)await openRequest(destination.requestId);
    return;
  }
  state.reportRouteActive=false;
  detailPlan={id:null,plan:null,pending:false,done:false};
  runViewState.findingEvidence={id:null,records:new Map(),pending:new Set(),errors:new Map()};
  const reportRail=$('#report-sections');if(reportRail)reportRail.hidden=true;
  if($('#test-dialog')?.open)closeConditionDialog();
  hideSpotTip();hidePerformanceTooltip();state.cleanup=null;
  if($('#dataset-dialog')?.open)closeDatasetDialog();
  closeRequestEvidence();
  for(const id of ['baseline-dialog','comparison-dialog','storage-dialog']){const dialog=$('#'+id);if(dialog?.open)dialog.close();}
  if ($('#new-run-form')) captureFormDraft();
  window.scrollTo?.({top:0,left:0,behavior:'instant'});
  state.pollStatusOnly=false;state.handoff=null;applyPollMode(null);const version=++state.routeVersion;const hash=location.hash;
  try {
    if(!hash){location.hash=state.active?linkRun(state.active):'#new';return;}
    if (hash==='#new') { updateNav('new','New run');state.config ||= clone(state.bootstrap.config);const focusSetup=state.focusSetupOnEntry;state.focusSetupOnEntry=false;renderNew();enterRoute();if(pendingTimeoutSetting){const path=pendingTimeoutSetting;pendingTimeoutSetting=null;focusSetting(path,{explicit:true});}else if(focusSetup)syncSetupStep({focus:true});applyPollMode(state.active?3000:10000);return; }
    if (destination) {
      const id=destination.id;updateNav('runs','Run detail');
      state.detail=null;
      $('#main').innerHTML='<div class="loading">Loading run…</div>';
      const detail=reconcileRunDetail(await fetchRunDetail(id,{handoff:true}));if(version!==state.routeVersion)return;
      state.detail=detail;runViewState.failingRequestsOnly=false;runViewState.mosaicPage=0;runViewState.mosaicFollow=true;runViewState.mosaicAutoFocus=null;runViewState.selectedCheck=null;runViewState.checkNavigatorOpen=false;runViewState.tab='checks';runViewState.comparisonFilter=null;runViewState.comparisonCheck='all';runViewState.reportView.id=null;renderDetail();enterRoute();if(destination?.section)revealReportSection(destination.section);
      if(runViewState.reportView.tab==='performance'&&typeof fetch==='function')loadPerformance({force:true});
      if(destination?.requestId)await openRequest(destination.requestId);
      if(version!==state.routeVersion)return;
      applyPollMode(activeState(detail)?300:3000);return;
    }
    updateNav('runs','Runs');$('#main').innerHTML='<div class="loading">Loading runs…</div>';
    await refreshRuns();if(version!==state.routeVersion)return;
    renderRuns();enterRoute();applyPollMode(3000);
  } catch(error) {
    if(version!==state.routeVersion)return;
    state.pollStatusOnly=true;
    if(destination&&error.status===404){
      updateNav('runs','Run not found');
      $('#main').innerHTML='<div class="page-heading"><h1>Run not found</h1><p>This run is not available in the current run directory.</p></div><a class="button" href="#runs">Back to runs</a>';applyPollMode(3000);focusRouteHeading();return;
    }
    $('#main').innerHTML=`<div class="page-heading"><h1>Could not open this view</h1></div>${notice(error.message,'error')}<button class="button" data-action="retry">Try again</button>`;
    applyPollMode(3000);focusRouteHeading();
  }
}
async function pollRuns(version,{generation=state.pollGeneration}={}) {
  const current=()=>pollCurrent(version,generation);if(!current())return;
  try {
    const watchingWebRun=state.active&&!state.diskActive;
    if(watchingWebRun){
      await Promise.all([pollRunStatus(version,{schedule:false,generation}),refreshStorage(current)]);
      if(!current())return;
      if(state.storage?.runs?.some(row=>!listedDirectoryIds.has(row.id)))await refreshRuns({includeStorage:false,current});
    }else await refreshRuns({current});
    if(!current())return;
    if(!watchingWebRun)connectionError();
    renderRunsIfChanged();
  }catch(error){if(error.name==='AbortError')return;if(current())connectionError(error.message+' Your saved runs have not changed.');}
  if(current())applyPollMode(3000);
}
async function pollRunStatus(version,{schedule=true,generation=state.pollGeneration}={}) {
  const current=()=>pollCurrent(version,generation);
  const id=state.active;if(!id||!current())return;let delay=300;
  try{
    if(state.statusRun?.id!==id)state.statusRun={id,state:RUN.RUNNING,seq:0};
    const delta=await runEvents(id,state.statusRun.seq,generation);
    if(!current())return;
    if(state.active!==id){if(schedule)applyPollMode(300);return;}
    if(delta.reset||delta.idle)delay=1800;
    const status=delta.reset?reconcileRunDetail(await fetchRunDetail(id,{handoff:true})):mergeRunEvents(state.statusRun,delta);
    if(!current())return;
    if(state.active!==id){if(schedule)applyPollMode(300);return;}
    state.statusRun=status;
    const saved=state.runs.find(run=>run.id===id);if(saved)saved.state=state.statusRun.state;
    if(!activeState(state.statusRun)){setActive(null);oweRunList();await refreshRuns({current});if(!current())return;}
    connectionError();renderRailRuns();
  }catch(error){if(error.name==='AbortError')return;delay=3000;if(current())connectionError(error.message);}
  if(schedule&&current())applyPollMode(delay);
}
async function pollNew(version,{generation=state.pollGeneration}={}) {
  const current=()=>pollCurrent(version,generation);if(!current())return;
  try{if(state.active)await pollRunStatus(version,{schedule:false,generation});else await refreshRuns({current});}
  catch(error){if(error.name==='AbortError')return;if(current())connectionError(error.message);}
  if(!current())return;
  const button=$('#start-run');if(button&&!state.submitting)button.disabled=!canStartRun();const activeNotice=$('#new-active-notice');if(activeNotice){activeNotice.hidden=!(state.active||state.diskActive);activeNotice.innerHTML=newActiveNotice();}
  applyPollMode(state.active?3000:10000);
}
let detailEpoch=0,detailSequence=0,lastDetailSequence=0;
async function pollDetail(version,{generation=state.pollGeneration}={}) {
  const current=()=>pollCurrent(version,generation);if(!current())return;
  const key=reportRouteKey(),id=state.detail.id,epoch=detailEpoch,sequence=++detailSequence;
  try {
    const delta=await runEvents(id,state.detail.seq,generation);if(!current() || state.detail?.id!==id || sequence<lastDetailSequence||reportRouteKey()!==key)return;
    if(!activeState(state.detail)&&activeState({state:delta.state}))return;
    const wasStopping=state.detail.state===RUN.STOPPING;
    let detail=delta.reset?reconcileRunDetail(await fetchRunDetail(id,{handoff:true})):mergeRunEvents(state.detail,delta);
    if(!current() || state.detail?.id!==id || sequence<lastDetailSequence||reportRouteKey()!==key)return;
    const completed=!activeState(detail);
    if(completed&&!handoffOwed())state.handoff={id,version};
    if(completed&&!delta.reset){detail=reconcileRunDetail(await fetchRunDetail(id,{handoff:true}));if(!current()||state.detail?.id!==id||sequence<lastDetailSequence||reportRouteKey()!==key)return;}
    detail.state=nextLiveRunState(wasStopping?RUN.STOPPING:null,detail.state);
    if([RUN.RUNNING,RUN.QUEUED].includes(detail.state)&&(epoch!==detailEpoch||state.stopPending?.id===id&&!state.stopPending.settled)){
      applyPollMode(500);return;
    }
    if(!activeState(state.detail)&&activeState(detail))return;
    detail.state=nextLiveRunState(state.detail.state,detail.state);
    lastDetailSequence=sequence;
    if(state.liveError?.id===id&&sequence>state.liveError.sequence)state.liveError=null;
    const focused=document.activeElement,slot=focused?.dataset?.liveSlot,action=focused?.dataset?.action,autoFocused=slot!==undefined&&slot===runViewState.mosaicAutoFocus,summaryFocus=focused?.tagName==='SUMMARY'&&Boolean(focused.closest?.('.all-requests'));
    connectionError();state.detail=detail;renderDetail();
    if(completed&&typeof fetch==='function')loadPerformance({force:true});
    if(slot!==undefined){const scope=$('.all-requests'),spot=scope?scope.querySelector(`[data-live-slot="${slot}"]`):$(`[data-live-slot="${slot}"]`);if(spot)spot.focus({preventScroll:true});else if(autoFocused&&activeState(detail)&&runViewState.mosaicFollow!==false)focusMosaicStart();}
    else if(summaryFocus){const disclosure=$('.all-requests');disclosure?.querySelector('summary')?.focus({preventScroll:true});}
    else if(action==='stop')$('[data-action="stop"]')?.focus({preventScroll:true});
    if(activeState(detail))applyPollMode(delta.reset||delta.idle?1800:300);
    else {state.handoff=null;if(state.active===id)setActive(null);oweRunList();await pollOwedList(version,{generation});}
  } catch(error) {if(error.name==='AbortError'||!current()||state.detail?.id!==id||sequence<lastDetailSequence||reportRouteKey()!==key)return;if(epoch!==detailEpoch){applyPollMode(500);return;}connectionError(error.message+' Reconnecting; the suite may still be running.');applyPollMode(3000);}
}
// A finished run owes the sidebar and History a runs list read after it ended. That
// belongs to the app, not one view: whichever polling mode is current finishes it.
function oweRunList() { state.listOwed=++runWriteClock; }
async function pollOwedList(version,{generation=state.pollGeneration}={}) {
  const current=()=>pollCurrent(version,generation);if(!current())return;
  const owed=state.listOwed;
  try{await refreshRuns({current});}
  catch(error){if(error.name==='AbortError'||!current())return;connectionError(error.message+' Your saved runs have not changed.');applyPollMode(3000);return;}
  if(!current())return;
  if(state.listOwed===owed)state.listOwed=null;
  connectionError();applyPollMode(3000);
}
async function readOwedListBeside() {
  const owed=state.listOwed,active=state.active;if(state.listRead||Date.now()<state.listRetryAt)return;
  state.listRead=true;
  try{const data=await refreshRuns({current:()=>!state.accessExpired&&pageVisible()&&state.listOwed===owed&&state.active===active});if(data&&state.listOwed===owed)state.listOwed=null;}
  catch{state.listRetryAt=Date.now()+3000;}
  finally{state.listRead=false;}
}
function suiteList() { return `<ol class="suite-list">${(state.bootstrap.checks || []).map((c,i)=>`<li><span class="index">${String(i+1).padStart(2,'0')}</span><span>${escape(c.title)}</span>${c.optional?'<small>OPT</small>':''}</li>`).join('')}</ol>`; }
function filteredRuns() {
  const query=state.historySearch.trim().toLowerCase();
  return state.runs.filter(run=>(state.filter==='all'||(activeState(run)?'active':runOutcome(run))===state.filter)&&
    (!query||[run.id,run.run_id,...(run.targets || []).flatMap(target=>[target.name,target.model,target.url])].join(' ').toLowerCase().includes(query)));
}
function storageLine() {
  const s=state.storage,policy=s?.auto_cleanup||{},rules=[];
  if(policy.keep_latest!=null)rules.push(`keep newest ${number(policy.keep_latest)} runs`);
  if(policy.older_than_days!=null)rules.push(`older than ${number(policy.older_than_days)} days`);
  if(policy.max_total_bytes!=null)rules.push(`oldest first to ${diskSize(policy.max_total_bytes)}`);
  return `<div class="storage-line"><p>${s?`Saved runs on disk: ${diskSize(s.runs_bytes)}${s.limits?.max_total_storage?` of ${diskSize(s.limits.max_total_storage)} limit`:' · no total limit'} · Baselines ${diskSize(s.baselines_bytes)}${s.baselines_shared_bytes?` (${diskSize(s.baselines_shared_bytes)} shared with source run)`:''} · Automatic cleanup: ${rules.length?escape(rules.join(' or ')):'off'}${s.last_auto_cleanup?.deleted?.length?` · Automatically deleted: ${s.last_auto_cleanup.deleted.map(escape).join(', ')}`:''}${s.last_auto_cleanup?.error?` · Automatic cleanup failed: ${escape(s.last_auto_cleanup.error)}`:''} · Free disk ${diskSize(s.free_bytes)}`:state.storageUnavailable?'Storage information unavailable':'Saved runs on disk: loading…'}</p><button type="button" class="button small" data-action="storage-dialog">Clean up…</button></div>`;
}
function openStorageDialog() {
  state.cleanup={revision:0,preview:null,busy:false};
  const dialog=$('#storage-dialog');
  dialog.innerHTML=`<div class="dialog-head"><h2 id="storage-title">Clean up saved runs on disk</h2><button type="button" class="button ghost" data-action="close-storage" aria-label="Close cleanup">✕</button></div><div class="dialog-body"><p>Preview which runs to delete. Runs matching any criterion are included. Protected runs and baselines stay on disk.</p><form id="cleanup-form" novalidate><div class="fields"><label for="cleanup-age">Older than (days)<input id="cleanup-age" name="older_than_days" type="number" min="${state.bootstrap.limits['cleanup.older_than_days'].minimum}" step="1" placeholder="Disabled"></label><label for="cleanup-latest">Keep newest runs (counts protected runs too)<input id="cleanup-latest" name="keep_latest" type="number" min="${state.bootstrap.limits['cleanup.keep_latest'].minimum}" step="1" placeholder="Disabled"></label><label for="cleanup-total">Maximum saved runs on disk (MiB)<input id="cleanup-total" name="max_total_mib" type="number" min="${(state.bootstrap.limits['cleanup.max_total_bytes'].minimum/1024**2).toFixed(6)}" step="0.000001" placeholder="Disabled"></label></div><button type="submit" class="button" id="cleanup-preview-button">Preview</button></form><div id="cleanup-error" class="error-message" role="alert" hidden></div><div id="cleanup-preview" aria-live="polite"></div></div><div class="dialog-footer"><button type="button" class="button" data-action="close-storage">Cancel</button><button type="button" class="button danger" id="cleanup-confirm" data-action="cleanup-confirm" disabled>Delete runs</button></div>`;
  dialog.showModal();$('#cleanup-age').focus();
}
function invalidateCleanup() {
  if(!state.cleanup)return;
  state.cleanup.revision++;state.cleanup.preview=null;$('#cleanup-confirm').disabled=true;$('#cleanup-confirm').textContent='Delete runs';$('#cleanup-preview').innerHTML='<p class="hint">Criteria changed. Preview again before deleting.</p>';
}
async function previewCleanup(event) {
  event.preventDefault();const form=$('#cleanup-form');
  const current=state.cleanup,revision=++current.revision,criteria={};current.preview=null;$('#cleanup-confirm').disabled=true;
  for(const name of ['older_than_days','keep_latest']){const value=form.elements[name].value;if(value!=='')criteria[name]=Number(value);}
  if(form.elements.max_total_mib.value!==''){
    const bytes=Math.round(Number(form.elements.max_total_mib.value)*1024**2);
    if(!Number.isFinite(bytes)||bytes<=0){$('#cleanup-error').textContent='Maximum saved runs on disk must be greater than 0. Use Older than 0 days (--older-than 0 in the CLI) to remove all unprotected runs.';$('#cleanup-error').hidden=false;return;}
    criteria.max_total_bytes=bytes;
  }
  if(!form.reportValidity())return;
  $('#cleanup-error').hidden=true;$('#cleanup-preview-button').disabled=true;
  try {
    const plan=await api('/api/storage/cleanup-preview',{method:'POST',body:JSON.stringify(criteria)});
    if(state.cleanup!==current||revision!==current.revision||!$('#storage-dialog').open)return;
    current.preview={criteria,ids:plan.candidates.map(run=>run.id)};
    const reason=run=>String(run.criterion || '').split(', ').map(key=>({older_than_days:`Older than ${criteria.older_than_days} ${criteria.older_than_days===1?'day':'days'}`,keep_latest:criteria.keep_latest===1?'Beyond the newest run':`Beyond the newest ${criteria.keep_latest} runs`,max_total_bytes:`Oldest first to reach ${diskSize(criteria.max_total_bytes)} on disk`}[key] || key)).join(' · ');
    const list=(runs,protectedRun)=>runs.map(run=>`<li><strong>${escape(run.id)}</strong> · ${diskSize(run.bytes)} on disk · ${date(run.started_at)}<small>${escape(protectedRun?run.protected_reason || run.reason:reason(run))}</small></li>`).join('');
    $('#cleanup-preview').innerHTML=`<h3>${number(plan.candidates.length)} ${plan.candidates.length===1?'run':'runs'} to delete</h3>${plan.candidates.length?`<ul class="cleanup-runs">${list(plan.candidates,false)}</ul>`:'<p>No runs match these criteria.</p>'}<p>${diskSize(plan.bytes_freed)} on disk would be freed · ${diskSize(plan.runs_bytes_after)} would remain on disk.</p><h3>${number(plan.protected.length)} protected ${plan.protected.length===1?'run':'runs'}</h3>${plan.protected.length?`<ul class="cleanup-runs">${list(plan.protected,true)}</ul>`:'<p>No protected runs.</p>'}`;
    const confirm=$('#cleanup-confirm');confirm.textContent=`Delete ${plan.candidates.length} ${plan.candidates.length===1?'run':'runs'} (${diskSize(plan.bytes_freed)})`;confirm.disabled=!plan.candidates.length;
  }catch(error){if(state.cleanup===current&&revision===current.revision){$('#cleanup-error').textContent=error.message;$('#cleanup-error').hidden=false;}}
  finally{if(state.cleanup===current)$('#cleanup-preview-button').disabled=false;}
}
async function confirmCleanup() {
  const current=state.cleanup,preview=current?.preview,routeVersion=state.routeVersion,key=reportRouteKey();if(!preview||current.busy)return;
  current.busy=true;$('#cleanup-confirm').disabled=true;$('#cleanup-preview-button').disabled=true;$('#cleanup-error').hidden=true;
  try {
    const result=await api('/api/storage/cleanup',{method:'POST',body:JSON.stringify({...preview.criteria,ids:preview.ids})});
    if(state.cleanup!==current)return;
    current.preview=null;state.cleanupResult=result;$('#storage-dialog').close();if(state.routeVersion===routeVersion&&reportRouteKey()===key)renderRuns();
    try{await refreshRuns();if(state.cleanup===current&&state.routeVersion===routeVersion&&reportRouteKey()===key)renderRuns();}
    catch(error){if(state.routeVersion===routeVersion&&reportRouteKey()===key)toast('Cleanup finished, but run history could not be refreshed: '+error.message);}
  }catch(error){if(state.cleanup===current){current.preview=null;$('#cleanup-error').textContent=error.message+' Preview again before deleting.';$('#cleanup-error').hidden=false;}}
  finally{current.busy=false;if(state.cleanup===current)$('#cleanup-preview-button').disabled=false;}
}
async function toggleKept() {
  const detail=state.detail,id=detail.id;if(keepPending(id))return;
  const t=reportToken(),write=beginRunWrite(id,'keep');
  $('[data-action="keep-run"]').disabled=true;
  try{const result=await api(`${runPath(id)}/keep`,{method:'POST',body:JSON.stringify({keep:!detail.kept})});confirmRunWrite(id,write,result.kept);}
  catch(error){if(sameReportVisit(t)&&write.entry.latestKeep===write.sequence)toast(error.message);}
  finally{finishRunWrite(id,write);if(reportStillShown(t))renderDetail();}
}
function cleanupResultNotice() {
  const result=state.cleanupResult;if(!result)return '';
  const count=result.deleted.length,skipped=result.skipped || [];
  const message=`Deleted ${count} ${count===1?'run':'runs'}, freed ${diskSize(result.bytes_freed)} on disk.${skipped.length?` Skipped ${skipped.length}: ${skipped.map(run=>`${run.id} — ${run.reason}`).join('; ')}.`:''}`;
  return `<div class="notice ${skipped.length?'warning':'info'}" role="status">${escape(message)}</div>`;
}
let runsRenderedSignature=null;
function runsSignature(){return JSON.stringify([state.runs,state.storage,state.storageUnavailable,state.active,state.filter,state.historySearch,state.cleanupResult]);}
function renderRunsIfChanged(){if(runsRenderedSignature!==runsSignature())renderRuns();}
function renderRuns() {
  cancelStopConfirmationTimer({reset:true});
  const focused=document.activeElement,focusId=['run-search','run-filter'].includes(focused?.id)?focused.id:null;
  const selection=focusId==='run-search'?[focused.selectionStart,focused.selectionEnd]:null;

  if(!state.runs.length&&!state.active){
    $('#main').innerHTML=`<section class="first-run"><h1>Run history</h1><p>No runs yet.</p>${storageLine()}${cleanupResultNotice()}<a class="button primary" href="#new">${icon('plus')} New run</a></section>`;
    runsRenderedSignature=runsSignature();
    return;
  }
  const runs=filteredRuns();
  $('#main').innerHTML=`<div class="page-heading"><h1>Runs</h1><a class="button primary" href="#new">${icon('plus')} New run</a></div>${storageLine()}${cleanupResultNotice()}${renderOutcomeStrip()}<div class="history-chips" aria-label="Filter runs">${['all','pass','fail','inconclusive','blocked','skipped','active','stopped',RUN.INTERRUPTED,RUN.ERROR].filter(status=>status==='all'||status===state.filter||state.runs.some(r=>(activeState(r)?'active':runOutcome(r))===status)).map(status=>`<button class="filter-chip" data-run-filter="${status}" aria-pressed="${state.filter===status}">${status==='all'?'All runs':status==='active'?'Active':statusLabels[status]}</button>`).join('')}</div>
  <div class="history-layout history-focused"><section class="panel"><div class="section-heading"><div class="history-tools"><label class="history-search"><span class="sr-only">Search runs</span><input id="run-search" type="search" placeholder="Search runs" value="${escape(state.historySearch)}" autocomplete="off"></label><div class="filter-group"><label class="sr-only" for="run-filter">Filter run status</label><select id="run-filter" aria-label="Filter run status"><option value="all">All outcomes</option><option value="fail">Failed</option><option value="pass">Passed</option><option value="inconclusive">Inconclusive</option><option value="blocked">Blocked</option><option value="skipped">Not run</option><option value="active">Active</option><option value="stopped">Stopped</option><option value="interrupted">Interrupted</option><option value="error">Runner error</option></select></div></div></div>
  ${runs.length?`<div class="history-table"><table aria-label="Saved endpoint runs"><thead><tr><th>Model</th><th>Outcome</th><th>Started</th><th><span class="sr-only">Open run</span></th></tr></thead><tbody>${runs.map(r=>{
    const targets=r.targets || [],model=targets.map(t=>t.model).filter(Boolean).join(', ') || 'Unknown model';
    const names=targets.map(t=>t.name).filter(name=>name&&name!=='local').join(', ');
    const started=`<time${r.started_at?` datetime="${escape(r.started_at)}"`:''}>${date(r.started_at)}</time>`;
    const hosts=[...new Set(targets.map(t=>{try{return new URL(t.url).host;}catch{return '';}}).filter(Boolean))].join(', ');
    return `<tr class="history-row ${escape(runOutcome(r))}"><td class="history-identity"><span class="status-spot ${escape(runOutcome(r))}" aria-hidden="true"></span><span class="history-names"><a class="run-link" href="${linkRun(r.id)}"${names?` title="${escape(names)}"`:''}>${escape(model)}</a>${hosts?`<small class="history-host">${escape(hosts)}</small>`:''}<small class="history-mobile-date">${started}</small><small class="history-storage">${diskSize(r.bytes)} on disk${r.kept?' · <span class="kept-marker">Kept</span>':''}</small></span></td><td class="history-result">${badge(runOutcome(r),null,r)}</td><td class="history-date">${started}</td><td class="history-open"><a class="text-button history-run-action" href="${linkRun(r.id)}" aria-label="Open run for ${escape(model)}${r.started_at?` from ${escape(date(r.started_at))}`:''}">${icon('arrow')}</a></td></tr>`;}).join('')}</tbody></table></div>`:
  `<div class="empty-state"><h2>No matching runs</h2><button class="button" data-action="clear-filter">Clear filters</button></div>`}</section></div>`;
  $('#run-filter').value=state.filter;
  if(focusId){const control=$('#'+focusId);control?.focus({preventScroll:true});if(selection&&selection[0]!=null)control?.setSelectionRange?.(...selection);}
  runsRenderedSignature=runsSignature();
}
const numericFields=['context_limit','concurrency','max_requests','max_memory_mb','max_duration_seconds','request_timeout_seconds','max_output_tokens'].map(name=>[name]);
const limitFields=[['first_output_ms','First output maximum','ms'],['latency_ms','Response time maximum','ms'],['stream_gap_ms','Stream pause maximum','ms'],['min_output_tokens_per_second','Minimum generation rate','tokens / second after first output; needs streamed token counts (logprobs or cumulative usage)']];
const fieldDescriptions={
  url:{hint:'Address of your LLM server.',help:'Use the address Giraffe can reach, such as http://localhost:11434/v1 for Ollama or http://localhost:8000/v1 for vLLM. Giraffe connects to an existing server; it does not start or install a model.'},
  model:{hint:'Model name used by your server.',help:'Use an exact model name from your server, including its tag or alias. For Ollama, use a name from ollama list. The model must already be installed.'},
  api_key_env:{hint:'',help:'Name of an environment variable set on the machine running giraffe ui, set before starting Giraffe. Enter its name, not the key. Saved setups and terminal commands need this variable or a freshly pasted key.'},
  name:{hint:'A name for this endpoint in results.',help:'Choose a unique name such as local or staging. Giraffe uses it to identify this endpoint in reports and comparisons.'},
  context_limit:{help:'The server’s configured limit for the question and answer together, measured in tokens. A token is a small piece of text. Use the context length configured on your server, which can be lower than the model’s advertised maximum.'},
  concurrency:{hint:'Requests running at the same time.',help:'The most requests Giraffe can run at the same time across all servers. You set this number; Giraffe does not detect your hardware limit. Individual tests can use fewer requests. Raising this does not change Maximum requests or Concurrency levels.'},
  max_memory_mb:{hint:'MiB of RAM growth since the run started; 0 = off. Exceeding the limit stops unfinished work with partial results; unfinished required checks make the verdict inconclusive unless a check failed. Completed checks keep their results. The requested workload stays unchanged.'},
  max_requests:{help:'Maximum inference requests charged across all targets. Not charged: the connection preflight and the readiness probe after a cold-start restart; the report lists them as exempt. Some scheduled requests can use budget without being sent to the endpoint. The run can stop with fewer completed requests. AI evaluator calls have separate limits.'},
  max_duration_seconds:{help:'Overall time limit for test traffic, including connection, readiness and warm-up requests. When reached, Giraffe stops sending new requests and cancels all requests still in progress. Completed results are kept; interrupted checks may be inconclusive. AI evaluation and report saving happen afterward.'},
  request_timeout_seconds:{help:'How long a single request may take before Giraffe times it out. This covers waiting for the answer and receiving it. A shorter test-specific or remaining run deadline can stop it sooner.'},
  max_output_tokens:{help:'The most tokens Giraffe asks the model to generate for one request. A token is a small piece of text. The model can stop before reaching this number; the cap does not guarantee a long answer. Reasoning models may need a larger cap; to limit reasoning, set reasoning_effort or chat_template_kwargs in YAML request_options and open the UI with --config.'},
  host_metrics_url:{hint:'Optional server host exporter address.',help:'An existing node_exporter Prometheus-text URL measures server-wide CPU and host RAM alongside the workload. Giraffe does not install an exporter. Inference and runtime metrics credentials are not forwarded to this URL.'},
  expected_placement:{help:'Checks where the server loaded the model after the first successful request. Full GPU: the entire model must be on GPU. Partial GPU: any amount on GPU, and full GPU also passes. CPU only: nothing on GPU. Verifiable only with Ollama and with llama.cpp’s router started with --models-memory-margin. llama.cpp normally keeps some weights on the host, so use Partial GPU there. A mismatch does not establish its cause.'},
  runtime_discovery:{help:'The model server Giraffe asks for read-only version, model and placement information. An expected placement can be verified only with Ollama or llama.cpp; other servers leave it inconclusive.'},
  metrics_url:{hint:'Optional server metrics address.',help:'Use an existing Prometheus metrics URL, such as http://localhost:9400/metrics. Giraffe reads measurements from it; it does not install an exporter. Missing metrics remain unknown.'},
  mode:{help:'Use running server tests the server as it is. Restart one server first runs its configured restart command before testing. Choose this only when you intend to restart that server.'},
  restart_target:{help:'Only this endpoint’s configured restart command runs. Other endpoints keep running. A restart command must already be configured for the selected endpoint.'},
  baseline_id:{help:'Choose a previously saved run to compare with this one. Giraffe reports changes in errors, answers and timing, while still checking this run against its own acceptance settings. Leave this empty for a first run.'},
  baseline_name:{help:'Give this saved run a name you will recognize later, such as before-model-update. Saving a baseline does not change the run’s outcome.'},
  limit_first_output_ms:{help:'The longest acceptable wait for the first useful answer text, in milliseconds. Reasoning text is measured separately. Leave blank if you do not want to require a particular first-answer time.'},
  limit_latency_ms:{help:'The longest acceptable time for a complete answer, in milliseconds. Leave blank if you do not want to require a particular response time.'},
  limit_stream_gap_ms:{help:'The longest acceptable pause between streamed answer chunks, in milliseconds. Network buffering can affect this measurement.'},
  limit_min_output_tokens_per_second:{help:'The minimum acceptable generation speed after the first answer begins, estimated in tokens per second. Single-token answers and responses with missing token usage cannot establish this speed.'},
  limit_max_error_rate:{help:'The largest allowed share of failed, timed-out or invalid responses. Enter a percentage from 0 to 100: 5 means 5%. Intentional cancellation probes are treated separately.'},
  limit_min_correctness:{help:'The smallest allowed share of correct answers among scored requests. Enter a percentage from 0 to 100: 95 means 95%. Missing or unscored answers can leave a test inconclusive.'},
  limit_regression_percent:{help:'How much a timing or output-rate result may worsen compared with a saved baseline before Giraffe flags a material regression. Too few comparable samples can leave the comparison inconclusive.'},
  limit_regression_rate_points:{help:'How many percentage points a rate metric may worsen compared with a saved baseline before Giraffe flags a material regression. Too few comparable samples can leave the comparison inconclusive.'},
  limit_min_samples:{help:'The minimum number of usable measurements needed to judge a result. Fewer samples produce an inconclusive result rather than a pass.'},
  test_samples:{help:'How many sample requests this test should try. Some tests need extra requests to cover every case. Leave blank to use the run setting.'},
  test_concurrency:{help:'How many requests this test asks to run at the same time. An accepted value is not demonstrated delivery capacity. Leave blank to inherit this check’s default.'},
  test_context_limit:{help:'The context length this test should exercise, in tokens. Use the length configured on the server. Leave blank to use the run setting.'},
  test_max_output_tokens:{help:'The answer token cap for this test. The suite value is a default, not a ceiling. Leave blank to use the run setting.'},
  test_request_timeout_seconds:{help:'The deadline for a request in this test, in seconds. The suite value is a default, not a ceiling. Leave blank to use the run setting.'},
  test_sustained_seconds:{help:'How long to keep sending sustained traffic before checking whether the server recovers. Shared request and time limits can stop it sooner.'},
  test_metrics_max_age_seconds:{help:'How old a server metric may be before Giraffe treats it as stale. Missing or stale measurements cannot confirm healthy GPU behavior.'},
  test_server_log:{help:'Server stop is always checked. Path on the machine running Giraffe to the Ollama server log that supplies the evidence; Ollama logs show capacity release only, not a native abort. This setting reads existing evidence; it does not turn on server logging. Without evidence, server stop is Inconclusive. Cancellation is Inconclusive unless another part fails.'},
  test_trace_file:{help:'Server stop is always checked. Path on the machine running Giraffe to the SGLang or vLLM request trace that supplies the evidence: the file written by giraffe sglang-traces, or by vLLM started with --scheduler-cls giraffe.vllm_cancellation_hooks.CancellationScheduler. Giraffe must run on the server\'s machine. Without the trace, server stop is Inconclusive. Cancellation is Inconclusive unless another part fails. Either verdict makes CI exit non-zero with the default --fail-on.'},
  test_cancel_after_ms:{help:'Deliberately cancel a streaming request after this many milliseconds, then check that the service can still answer new requests.'},
  test_deadline_probe_ms:{help:'Give a deliberate test request this short deadline, in milliseconds. Giraffe checks timeout behavior and whether the service recovers afterward.'},
  test_cancel_after_chunks:{help:'Cancel after receiving this many streamed answer chunks. Chunks are pieces sent by the server and can contain more than one token.'},
  test_cleanup_seconds:{help:'Seconds to allow the server to stop cancelled work before checking the result.'},
  test_trace_wait_seconds:{help:'Seconds to wait for cancellation evidence to appear in the configured logs or traces.'},
  judge_model:{help:'Exact model name for the AI evaluator. This model checks generated answers against your expected answers after target traffic finishes.'},
  judge_url:{help:'OpenAI-compatible API address of the AI evaluator. Questions, expected answers and generated answers are sent to this endpoint.'},
  judge_name:{help:'A unique name for this evaluator, used to identify its votes and errors in the results.'},
  judge_api_key_env:{hint:'Environment variable name, not the key itself.',help:'Enter the name of an environment variable containing the evaluator’s API key, such as JUDGE_API_KEY. Set it on the machine running Giraffe. Do not paste the secret key into this field.'},
  judging_concurrency:{help:'Maximum evaluator requests in progress, separate from requests to the model being tested.'},
  judging_request_timeout_seconds:{help:'Time allowed for one evaluator response. A timeout leaves a missing score rather than an incorrect answer.'},
  judging_max_duration_seconds:{help:'Time allowed for all evaluation after test traffic finishes. Unfinished evaluations leave missing scores.'},
  judging_max_output_tokens:{help:'Maximum generated tokens per evaluator response.'},
  example_id:{help:'Filled automatically. Keep the same test name when comparing later runs of this question.'},
  example_weight:{help:'A weight of 2 selects this question about twice as often as weight 1 among the questions used in the same load scenario. It does not control the question sequence in standalone Answer correctness.'},
  example_max_tokens:{help:'Maximum generated tokens for this question. Leave blank to inherit the effective output limit.'},
  example_scorer:{help:'Choose how to check the model’s next reply.'},
  example_expected:{help:'The reference answer for the selected answer check.'},
  example_schema:{help:'A JSON Schema describing the allowed answer structure, field types and required fields. The answer must parse as JSON and match this schema.'},
  example_must_not_contain:{help:'One text per line. The answer fails if it contains any of them, ignoring capitalization and extra whitespace, for example a word only an obeyed injected instruction would produce. Letters or digits next to a match extend it, so PWNED does not match PWNEDX. Works with every answer check; with No answer check it is the only check. Leave blank to skip.'},
  example_rubric:{help:'Optional guidance for the evaluator, such as acceptable wording or how to handle missing details. The question, expected answer and generated answer are still included.'},
  example_options:{help:'Extra request settings as a JSON object, such as {"temperature": 0}. Giraffe keeps control of the model, messages and safety limits.'},
  message_content:{help:'Text sent to the model.'},
  message_role:{help:'Choose who supplied this message in the saved conversation. Assistant tool call holds tool calls the model made earlier in the conversation; Tool result holds what your application returned for one of those calls. Giraffe sends them as stored and does not run tools.'},
  message_tool_call_id:{help:'The earlier tool call this result answers. Each tool call needs exactly one result before the next non-tool message.'},
  message_call_name:{help:'Name of the tool the model called.'},
  message_call_id:{help:'Links this call to its tool result. Each call ID must be unique within one assistant message. A later message may reuse an ID that already has its result.'},
  message_call_arguments:{help:'The inputs the model sent, as JSON. Saved as the arguments string exactly as written.'},
  offered_tool_name:{help:'Name the model uses to call this tool.'},
  offered_tool_description:{help:'Optional. Tells the model what the tool does.'},
  offered_tool_parameters:{help:'Optional JSON schema describing the tool inputs, such as {"type": "object", "properties": {}}.'},
  input_field:{help:'Choose the column that contains each question or saved conversation. Review the import preview before using the dataset.'},
  expected_field:{help:'Choose the column that contains the expected answer for each question.'},
  import_scorer:{help:'Choose the answer check for these questions. You can edit individual questions after import.'},
  dataset_bulk_scorer:{help:'Apply the chosen check to every selected question. Choosing No answer check also removes their saved expected answers; must-not-contain texts stay and are still checked.'},
  try_target:{help:'Send this one question to the selected endpoint. Other endpoints are not used for this preview.'},
  config_editor:{help:'The same run settings as the form, with extra options for multiple endpoints, server metadata and request settings. Apply changes before running. Unapplied edits lock the form so the two views cannot silently disagree.'},
};
function fieldDescription(name) {
  const key=name.replace(/^judge_\d+_/,'judge_').replace(/^message_\d+_call_\d+_/,'message_call_').replace(/^message_\d+_/,'message_').replace(/^offered_tool_\d+_/,'offered_tool_').replace(/^buckets_(input|output)_(short|medium|long)$/,'buckets_$1');
  return fieldDescriptions[key] || {};
}
function settingDestination(path) {
  if(path==='gateway_access'||path.startsWith('gateway_access.'))return {step:2,check:'gateway_access',name:'gateway_access_'+(path==='gateway_access'||path.startsWith('gateway_access.cases')?'cases':path.slice(15)),label:'Gateway access policy'};
  const gatewayIdentity=/^targets\.(\d+)\.test_identities(?:\.|$)/.exec(path);
  if(gatewayIdentity&&state.config?.checks?.includes('gateway_access'))return {step:2,check:'gateway_access',name:'gateway_access_identities_'+gatewayIdentity[1],label:'Environment references'};
  const parts=String(path).split('.'),root=parts[0];
  if(parts[1]==='levels')parts.splice(2);
  let name=path,check=null,step=2;
  if(['checks','request_pack','judging'].includes(path))return {name:path,label:{checks:'checks',request_pack:'questions',judging:'AI evaluator'}[path],step};
  if(['samples','max_output_tokens','context_limit','default_concurrency'].includes(path))return {name:'config_editor',label:human(path).toLowerCase(),step};
  const sections={scale_down:'scale_down',load_test:'load',sessions:'sessions',consistency:'consistency',prefix:'prefix',prefill:'prefill',tool_checks:'tools'};
  if(parts.length===1&&sections[root]||root==='test_options'&&parts.length===2)return {section:true,check:sections[root]||parts[1],step,label:root==='test_options'?`${human(parts[1]).toLowerCase()} settings`:`${human(sections[root]).toLowerCase()} settings`};
  if(root==='targets'&&parts[1]==='0'&&parts[2]==='starting_gpu_memory'){
    return {step:1,name:parts[3]==='devices'?'gpu_devices':'max_starting_gpu_memory_mib',label:'Starting GPU memory'};
  }
  if(root==='targets'&&parts[1]==='0'&&parts[2]==='deployment'&&[undefined,'expected_placement','discovery'].includes(parts[3])){
    return {step:1,name:parts[3]==='discovery'?'runtime_discovery':'expected_placement',label:'Expected model placement'};
  }
  if(root==='stream'){step=1;}
  else if(root==='retention'){step=3;}
  else if(root==='targets'){if(parts[1]!=='0')return {name:'config_editor',label:'advanced configuration'};name=parts[2]==='tokenizer'&&$('#new-run-form')?.elements.tokenizer?.value==='custom'?'tokenizer_custom':parts[2];step=1;}
  else if(root==='gateway_policy'){return {name:'gateway_policy_'+(parts[1]==='users'?'users':parts[1]),check:'gateway_policy',step,label:'Gateway policy settings'};}
  else if(root==='multi_user'){
    const path=parts.slice(1);if(path[0]==='conversations'){
      const key=path[1];name='multi_user_conversation_'+(key||'profile');
      if(key==='sampling')name+='_'+(path[2]==='seed'?'seed':path[2]||'seed');
      if(key==='sampling'&&path[2]!=='seed')name='multi_user_conversation_'+(path[3]==='weights'?'weights_':'sample_')+(path[2]||'think_time_seconds');
      if(key==='turns')name='multi_user_conversation_turn_'+(path[2]||0);
      if(key==='workloads')name='multi_user_conversation_task_'+(path[2]||0)+'_'+({max_tokens:'cap',turns:'turn_'+(path[4]||0)}[path[3]]||path[3]||'name');
    }else if(path[0]==='scenarios')name='multi_user_scenario_repeated_requests';else if(path[0]==='noisy_neighbors'){const key=path[1];name='multi_user_noisy_neighbors_'+(key==='heavy_profiles'?'profile_long_short':key==='triggers'?'trigger_before_output':key||'heavy_user_ids');}else if(path[0]==='arrivals')name='multi_user_arrivals_'+path[1];else if(path[0]==='recovery')name='multi_user_recovery_'+path[1];else if(path[0]==='levels')name='multi_user_levels';else if(path[0]==='shapes')name='multi_user_shape_short_short';else if(path[0]==='think_time_seconds')name='multi_user_think_time_'+(path[1]==='weights'?'weights':'values');else name='multi_user_'+path.join('_').replace(/^pass_criteria_/,'criteria_');
    return {name,check:'multi_user',step,label:'Multi-user settings'};
  }
  else if(root==='load_test'){
    check='load';
    if(parts[1]==='patterns'&&parts[2]==='concurrent'&&parts[3]==='levels')parts.splice(4);
    if(parts[1]==='patterns'&&parts[2]==='rates')parts.splice(3);
    if(parts[1]==='workloads'){
      if(parts.length===2)parts.push('combinations','enabled');
      if(parts.length===3)parts.push('enabled');
      if(parts[3]==='selected')parts.splice(4,parts.length-4,'short_short');
      if(parts[2]==='stress'&&parts[3]==='cases')parts.splice(4,parts.length-4,'long_short');
      if(parts[2]==='mixed'&&parts[3]==='shares'&&parts.length===4)parts.splice(3,1,'share_mode');
    }
    name=loadFieldName(parts.join('.'));
    return {name,check,step,label:loadFieldLabel(parts.slice(1).join('.'))};
  }
  else if(root==='scale_down'){check='scale_down';name=`scale_down_${parts[1]}`;}
  else if(root==='test_options'){check=parts[1];name=check==='correctness'&&state.config?.request_source==='request_pack'&&parts[2]!=='limits'?'request_pack_correctness':`test_${check}_${parts.slice(2).join('_').replace('limits_','limit_')}`;}
  else if(root==='sessions'&&parts[1]==='sampling'){
    check='sessions';name=parts[2]==='seed'?'session_sampling_seed':`session_${parts[3]==='weights'?'weights':'sample'}_${parts[2]||'think_time_seconds'}`;
  }
  else if(root==='sessions'&&parts[1]==='workloads'&&parts.length===2)return {section:true,check:'sessions',step,label:'Conversation sessions'};
  else if(root==='sessions'&&parts[1]==='workloads'){
    check='sessions';const form=$('#new-run-form'),count=Number(form?.elements?.session_workload_count?.value),selected=[];
    for(let index=0;index<count;index++)if(form.elements[`session_enabled_${index}`]?.checked)selected.push(index);
    const index=selected[Number(parts[2])]??parts[2];
    name=parts[3]==='turns'?`session_turn_${index}_${parts[4]||0}`:`session_${parts[3]==='max_tokens'?'cap':parts[3]}_${index}`;
  }
  else if(root==='sessions'&&($('#new-run-form')?.elements?.sessions_profile?.value||state.config?.sessions?.profile)==='performance'){
    name={max_tokens:'profile_sessions_max_tokens',sessions:'sessions_count',delay_seconds:'profile_sessions_delay_seconds',concurrency:'profile_sessions_concurrency'}[parts[1]]||`profile_sessions_${parts[1]}`;check=name==='concurrency'?null:'sessions';
  }
  else if(['prefix','prefill','sessions','consistency'].includes(root)){check=root;name=`profile_${root}_${parts[1]}`;}
  else if(root==='tool_checks'){check='tools';name=`profile_tools_${parts[1]}`;}
  else if(root==='limits'){name=`limit_${parts[1]}`;if(['regression_percent','regression_rate_points'].includes(parts[1]))step=3;}
  else if(root==='judging')name=parts[1]==='judges'?`judge_${parts[2]}_${parts[3]}`:`judging_${parts[1]}`;
  else if(root==='config')name='config_editor';
  const labels={session_sampling_seed:'sampling seed',session_sample_think_time_seconds:'pause values',session_sample_input_tokens:'input message lengths',session_sample_output_tokens:'output cap values',session_sample_turn_count:'turns per conversation',max_memory_mb:'Maximum memory',concurrency:'Simultaneous limit',max_duration_seconds:'Maximum duration',request_timeout_seconds:'request timeout',max_output_tokens:'output cap',max_requests:'Maximum requests',load_schedule_levels:'concurrency levels',load_schedule_duration_seconds:'send new requests for',load_combinations_enabled:'load types',load_combinations_selected_short_short:'combinations',load_mixed_shares_short_short:'mixed request shares',load_interference_enabled:'stream interference',load_stress_large_input:'stress cases',config_editor:'advanced configuration',sessions_max_tokens:'output cap per turn',sessions_count:'total conversations',sessions_delay:'pause between turns'};
  if(name.startsWith('session_cap_'))return {name,check,step,label:'task output cap'};
  return {name,check,step,label:labels[name]||human(name.replace(/^load_|^profile_|^test_/,'')).toLowerCase()};
}
function runLimitIssues(config) {
  const issues=[];
  for(const [name,label] of [['concurrency','Simultaneous limit'],['max_duration_seconds','Maximum duration'],['max_requests','Maximum requests']]){
    const value=config[name];if(value!=null&&(typeof value!=='number'||!Number.isFinite(value)||value<=0||(name!=='max_duration_seconds'&&!Number.isInteger(value))))issues.push({fields:[name],msg:`Enter ${name==='max_duration_seconds'?'a number':'a whole number'} greater than 0 for ${label}.`});
  }
  const saved=state.requestPreview?.config?state.requestPreview:state.bootstrap?.request_plan?{plan:state.bootstrap.request_plan,config:state.bootstrap.config}:null;
  // Reuse the server's expansion when only global limits change. A changed
  // workload waits for its new preview; no second count/time formula lives here.
  const plan=saved?.plan?.load_test;
  if(config.checks?.includes('load')&&plan&&sameConfig(loadSettings(config),loadSettings(saved.config))){
    if(config.max_requests!=null&&plan.expected_scheduled_requests*(config.targets?.length||1)>config.max_requests)issues.push({blocking:false,fields:['max_requests'],msg:'Expected scheduled requests exceed the total request budget.'});
    if(config.max_requests!=null&&plan.minimum_initial_requests_per_target*(config.targets?.length||1)>config.max_requests)issues.push({fields:['max_requests'],msg:'The request budget cannot cover even the initial concurrent groups.'});
  }
  return issues;
}
function localSettingErrors(config=null) {
  if(hasJsonChanges())return [];
  try {config ||= readForm(true).config;return [...loadTestIssues(config,loadFormDefaults(),state.bootstrap.limits),...runLimitIssues(config).filter(issue=>issue.blocking!==false),...positiveBoundErrors(config,state.bootstrap.limits,state.bootstrap.cap_explanations).filter(issue=>!issue.fields?.some(path=>path.startsWith('load_test.')))];}catch{return [];}
}
function localSettingWarnings() {
  if(hasJsonChanges())return [];
  try{return runLimitIssues(readForm(true).config).filter(issue=>issue.blocking===false);}catch{return [];}
}
function currentSettingErrors() {
  if(hasJsonChanges()){const saved=state.jsonValidation;return saved?.draft===state.jsonDraft&&saved.revision===state.configRevision&&saved.route===state.routeVersion?saved.errors:[];}
  const saved=state.requestPreview,server=saved?.revision===state.configRevision&&saved.route===state.routeVersion?(saved.status==='error'?saved.errors||[]:saved.status==='current'?saved.plan?.errors||[]:[]):[];
  return [...localSettingErrors(),...server].filter((issue,i,all)=>all.findIndex(row=>row.msg===issue.msg&&JSON.stringify(row.fields)===JSON.stringify(issue.fields))===i);
}
function currentResourceErrors() {
  return (currentRequestPlan()?.resource_issues || []).filter(issue=>issue.blocking);
}
function settingActions(fields) {
  return [...new Set(fields)].map(path=>`<button type="button" class="text-button" data-action="edit-setting" data-setting-path="${escape(path)}">Edit ${escape(settingDestination(path).label)}</button>`).join(' ');
}
function concurrencySetting(check) {
  return {sessions:'sessions.concurrency',consistency:'consistency.levels',load:'load_test.patterns.concurrent.levels'}[check]||`test_options.${check}.concurrency`;
}
function inheritedConcurrencyNotice(issue) {
  return issue.check&&Number.isFinite(issue.effective_concurrency);
}
function concurrencyNoticeActions(issue) {
  if(issue.check==='correctness'&&state.config?.request_source==='request_pack')return `<button type="button" class="text-button" data-action="edit-setting" data-setting-path="concurrency">Raise limit</button><button type="button" class="text-button" data-action="edit-setting" data-setting-path="default_concurrency">Edit default concurrency (JSON)</button>`;
  return `<button type="button" class="text-button" data-action="edit-setting" data-setting-path="concurrency">Raise limit</button><button type="button" class="button small" data-action="use-check-concurrency" data-concurrency-check="${escape(issue.check)}" data-concurrency="${escape(issue.effective_concurrency)}">Use ${number(issue.effective_concurrency)} for ${escape(catalogTitle(issue.check))}</button>`;
}
function issueFields(issue) {
  return [...new Set([...(issue.fields||[issue.field||'config']),...(issue.check?[concurrencySetting(issue.check)]:[])])];
}
function renderTimingRisk(warning) {
  const groups=[...(warning.check_time_summaries || []),...(warning.setup_time_summaries || [])];
  return `<p>${warning.schedule_exceeds_limit?'The configured schedule exceeds the time limit.':'Some checks may not finish within the time limit.'}</p><details class="setup-disclosure timing-warning-details"><summary>Show timing details</summary><p>${escape(warning.msg)}</p>${warning.details?.length?`<ul class="timing-warning-reasons">${warning.details.map(line=>`<li>${escape(line)}</li>`).join('')}</ul>`:''}${renderCheckTimeSummaries(groups)}<div class="actions">${settingActions(warning.fields || [])}</div></details>`;
}
function settingIssueActions(error,inlineName=null) {
  if(inheritedConcurrencyNotice(error))return concurrencyNoticeActions(error);
  const actions=error.actions ?? [{fields:error.fields||[error.field||'config']}];
  if(inlineName&&actions.length===1&&!Object.hasOwn(actions[0],'value')){
    const fields=actions[0].fields||[actions[0].field];
    if(fields.length===1&&settingDestination(fields[0]).name===inlineName)return '';
  }
  return actions.map(action=>Object.hasOwn(action,'value')&&['max_requests','max_duration_seconds'].includes(action.field)
      ?`<button type="button" class="button small" data-action="${action.field==='max_requests'?'use-request-budget':'use-time-budget'}" data-budget="${escape(action.value)}">${escape(action.label)}</button>`
      :Object.hasOwn(action,'value')&&action.field?.startsWith('load_test.')
        ?`<button type="button" class="button small" data-action="use-setting-correction" data-setting-path="${escape(action.field)}" data-setting-value="${escape(action.value)}">${escape(action.label)}</button>`
        :action.fields?settingActions(action.fields):!Object.hasOwn(action,'value')&&action.field?.startsWith('load_test.')?settingActions([action.field]):`<button type="button" class="text-button" data-action="edit-setting" data-setting-path="${escape(action.field)}">${escape(action.label)}</button>`).join(' ');
}
function warningsOutsideFields(warnings) {
  return warnings.filter(warning=>!issueFields(warning).some(path=>{
    const {name}=settingDestination(path);
    return state.configView!=='json'&&$(`#field-${name}`)&&$(`#field-${name}-warning`);
  }));
}
function renderSettingIssues(errors=currentSettingErrors(),kind='error') {
  return errors.filter(error=>!['context_window_unknown','context_window_exceeded','context_window_conflict'].includes(error.kind)||error.blocking===true).map(error=>{
    if(error.kind==='estimate_risk')return `<div class="notice ${kind} setting-issue">${renderTimingRisk(error)}</div>`;
    const actions=settingIssueActions(error);
    return `<div class="notice ${kind} setting-issue" ${kind==='error'?'role="alert"':''}><p>${escape(error.msg)}</p>${error.note?`<p class="hint">${escape(error.note)}</p>`:''}<div class="actions">${actions}</div></div>`;
  }).join('');
}
function syncInlineErrors() {
  const messages=new Map();
  for(const error of [...currentSettingErrors(),...currentResourceErrors()])for(const path of error.fields||[error.field||'config']){
    const {name}=state.configView==='json'?{name:'config_editor'}:settingDestination(path);messages.set(name,[...(messages.get(name)||[]),[error.msg,error.note].filter(Boolean).join(' ')]);
  }
  for(const name of kneeLimits)if(messages.has(name))messages.set('knee_'+name,messages.get(name));
  for(const name of new Set([...(state.inlineErrorFields||[]),...messages.keys()])){
    const input=name==='config_editor'?$('#config-editor'):$(`#field-${name}`),message=$(`#field-${name}-error`);if(!input||!message)continue;
    const text=[...new Set(messages.get(name)||[])].join(' ');message.textContent=text;message.hidden=!text;
    if(text){
      for(let details=input.closest?.('details');details;details=details.parentElement?.closest?.('details'))details.open=true;
      if(input.dataset.validationDescription===undefined)input.dataset.validationDescription=input.getAttribute?.('aria-describedby')||'';
      input.setAttribute('aria-invalid','true');input.setAttribute('aria-describedby',[input.dataset.validationDescription,`field-${name}-error`].filter(Boolean).join(' '));
    }else{
      input.removeAttribute('aria-invalid');
      if(input.dataset.validationDescription)input.setAttribute('aria-describedby',input.dataset.validationDescription);else input.removeAttribute('aria-describedby');
      delete input.dataset.validationDescription;
    }
    if(name==='request_pack_correctness')input.hidden=!text&&!input.innerHTML;
  }
  state.inlineErrorFields=[...messages.keys()];
  const warnings=new Map(),plan=currentRequestPlan();
  for(const warning of [...localSettingWarnings(),...(plan?.load_warnings || []).filter(issue=>!['context_window_unknown','context_window_exceeded','context_window_conflict'].includes(issue.kind)),...(plan?.concurrency_warnings || []),...(plan?.time_warnings || []),...(plan?.request_warnings || []),...(plan?.resource_warnings || [])])for(const path of warning.kind==='estimate_risk'?['max_duration_seconds']:issueFields(warning)){
    const {name}=settingDestination(path);warnings.set(name,[...(warnings.get(name) || []),warning]);
  }
  for(const name of new Set([...(state.inlineWarningFields || []),...warnings.keys()])){
    const input=name==='config_editor'?$('#config-editor'):$(`#field-${name}`),message=$(`#field-${name}-warning`);if(!input||!message)continue;
    const rows=warnings.get(name) || [],id=`field-${name}-warning`;
    const html=rows.map(row=>row.kind==='estimate_risk'?renderTimingRisk(row):`${escape(row.msg)} ${settingIssueActions(row,name)}`).join(' ');
    if(message.innerHTML!==html)patchHTML(message,html);message.hidden=!rows.length;
    const described=(input.getAttribute('aria-describedby') || '').split(/\s+/).filter(value=>value&&value!==id);
    if(rows.length)described.push(id);
    if(described.length)input.setAttribute('aria-describedby',described.join(' '));else input.removeAttribute('aria-describedby');
  }
  state.inlineWarningFields=[...warnings.keys()];
  for(const element of $$('[data-check-runtime-warning]')){const notices=(plan?.concurrency_warnings||[]).filter(issue=>issue.check===element.dataset.checkRuntimeWarning);element.innerHTML=renderSettingIssues(notices,'warning');element.hidden=!notices.length;}
}
function evaluatorSettingName(path) {
  if(path==='judging')return 'judge_0_model';
  const judge=/^judging\.judges\.(\d+)\.(name|url|model|api_key_env)$/.exec(path);
  if(judge)return `judge_${judge[1]}_${judge[2]}`;
  if(/^judging\.(concurrency|request_timeout_seconds|max_duration_seconds|max_output_tokens)$/.test(path))return path.replace('.','_');
  return null;
}
function focusSetting(path,{explicit=false}={}) {
  const evaluatorField=evaluatorSettingName(path);
  if(evaluatorField){
    if(explicit){configureEvaluator();focusSetupWorkspace(`[name="${evaluatorField}"]`);}
    else{
      if(state.setupWorkspace)closeSetupWorkspace();
      revealQuestionEditor();$('[data-action="configure-evaluator"]')?.focus?.({preventScroll:true});
    }
    return;
  }
  if(state.setupWorkspace)closeSetupWorkspace();
  if(hasJsonChanges()&&currentSettingErrors().length){const input=$('#config-editor');input?.scrollIntoView?.({block:'center'});input?.focus?.();return;}
  assertAppliedConfig();const destination=settingDestination(path),{name,check}=destination;
  state.returnToReview ||= state.setupStep===3;
  if(['checks','request_pack','judging'].includes(path)){
    revealSetupStep(2);
    if(path==='request_pack')revealQuestionEditor();else{state.catalogueFilter='all';syncTestControls();}
    const input=path==='request_pack'?$('[data-action="manage-questions"]'):$('#check-search');input?.scrollIntoView?.({block:'center'});input?.focus?.({preventScroll:true});return;
  }
  const form=$('#new-run-form');let input=form?.elements?.[name]||$(`#field-${name}`);
  if(input?.disabled&&form?.elements?.[`${name}_enabled`])input=form.elements[`${name}_enabled`];
  if(destination.section){
    revealSetupStep(destination.step);revealCatalogueCheck(check);input=$(`#settings-${check} [data-editor-title]`)||$(`#settings-${check}`);input?.setAttribute?.('tabindex','-1');
  }else if(!input||name==='config_editor'){
    switchConfigView('json');input=$('#config-editor');
  }else{
    revealSetupStep(destination.step);if(check)revealCatalogueCheck(check);else if(state.openTest)toggleTestEditor(state.openTest,true);
    if(check==='load'){
      const type=String(path).split('.')[2];if(Object.hasOwn(loadTitles,type))setLoadPanel(type,true);
      if(name==='load_patterns_concurrent_levels'&&form?.elements?.load_workloads_interference_enabled?.checked)setLoadPanel('interference',true);
    }
    for(let parent=input.parentElement;parent;parent=parent.parentElement){if(parent.tagName==='DETAILS')parent.open=true;if(parent.hidden&&parent.closest?.('[data-load-settings]'))parent.hidden=false;}
  }
  for(const field of $$('[data-setting-highlight]'))field.removeAttribute('data-setting-highlight');
  input?.setAttribute?.('data-setting-highlight','true');
  const target=input?.closest?.('.form-field')||input,footerHeight=$('.setup-navigation')?.getBoundingClientRect?.().height||0;
  if(target?.style)target.style.scrollMarginBottom=`${Math.max(160,footerHeight+32)}px`;
  target?.scrollIntoView?.({block:'center'});input?.focus?.({preventScroll:true});
}
function focusFirstSettingError(error=null) {
  if(hasJsonChanges())return;
  const errors=error?.errors?.length?error.errors:currentSettingErrors();
  if(errors.length)focusSetting(errors[0].fields?.[0]||errors[0].field||'config');
}
function renderPlanTime(plan) {
  if(!plan)return '';
  const low=plan.estimated_low_seconds,high=plan.estimated_high_seconds;
  const complete=plan.has_complete_time_estimate===true&&Number.isFinite(low)&&Number.isFinite(high)&&low>=0&&high>=low;
  const duration=value=>value<60?`${new Intl.NumberFormat('en',{maximumSignificantDigits:2}).format(value)} s`:elapsed(value);
  const lower=low==null?null:duration(low),upper=high==null?null:duration(high);
  const estimate=`about ${lower}${lower===upper?'':`–${upper}`}`;
  const assumptions=[...(plan.confidence_details?.insufficient_observations||[]),...(plan.time_estimate_assumptions||[])];
  return `${complete?`<div class="plan-time"><p>Estimated duration: ${escape(estimate)} · test traffic only</p><p class="hint">Confidence: ${escape(plan.confidence||'low')}. Excludes ${(plan.estimate_exclusions||['setup/connection','AI evaluation','report generation']).map(escape).join(', ')}.</p>${assumptions.length?`<details class="estimate-assumptions"><summary>Estimate assumptions</summary><ul>${assumptions.map(reason=>`<li>${escape(reason)}</li>`).join('')}</ul></details>`:''}</div>`:''}${renderSettingIssues([...(plan.time_warnings||[]),...(plan.request_warnings||[]),...(plan.resource_warnings||[]),...(plan.concurrency_warnings||[])],'warning')}${renderSettingIssues((plan.resource_issues||[]).filter(issue=>issue.blocking))}`;
}
function renderField(name,label,control,{hint,help,helpKey=name,hintAlways=false,full=false,wrapperId='',controlId=`field-${name}`,hintId=`field-${name}-hint`,hiddenLabel=false,hideInfo=false,helpDetails='',includeLimitHelp=true,hintAction=''}={}) {
  const copy=fieldDescription(helpKey);hint ??= copy.hint || '';help ??= copy.help || '';
  if(includeLimitHelp)help=[help,state.bootstrap?.cap_explanations?.[settingPath(name)]?.help].filter(Boolean).join(' ');
  return `<div class="form-field ${full?'full':''}" ${wrapperId?`id="${escape(wrapperId)}"`:''}><div class="field-label"><label ${hiddenLabel?'class="sr-only" ':''}for="${escape(controlId)}">${escape(label)}</label>${hideInfo?'':infoHelp(name,label,help,helpDetails)}</div>${control}${hint||hintAlways?`<span class="hint" id="${escape(hintId)}">${escape(hint)}</span>`:''}${hintAction}<span class="field-error" id="field-${escape(name)}-error" hidden></span><div class="hint field-warning" id="field-${escape(name)}-warning" hidden></div></div>`;
}
function loadSettingPath(name) {
  const paths=['request_timeout_seconds','patterns.concurrent.enabled','patterns.concurrent.levels','patterns.constant.enabled','patterns.poisson.enabled','patterns.poisson.seed','patterns.rates','patterns.bursts.enabled','patterns.bursts.size','patterns.bursts.first_seconds','patterns.bursts.gap_seconds','schedule.duration_seconds'];
  for(const size of loadSizes)for(const key of ['input_tokens','output_tokens'])paths.push(`profile.${size}.${key}`);
  for(const type of Object.keys(loadTitles))paths.push(`workloads.${type}.enabled`);
  paths.push('workloads.mixed.share_mode','workloads.interference.trigger','workloads.interference.max_slowdown','workloads.stress.min_output_percent');
  for(const kind of ['combinations','mixed'])for(const shape of loadShapes)paths.push(`workloads.${kind}.selected.${shape}`);
  for(const shape of loadShapes)paths.push(`workloads.mixed.shares.${shape}`);
  for(const shape of ['long_short','short_long','long_long'])paths.push(`workloads.stress.cases.${shape}`);
  for(const key of Object.keys(loadCriteriaLabels))paths.push('pass_criteria.'+key);
  const path=paths.find(path=>loadFieldName(path)===name);return path?'load_test.'+path:name;
}
function settingPath(name) {
  if(name.startsWith('knee_'))return name.slice(5);
  if(name.startsWith('gateway_access_identities_'))return 'targets.'+name.slice(26)+'.test_identities';
  if(name.startsWith('gateway_access_'))return 'gateway_access.'+name.slice(15);
  if(name.startsWith('scale_down_'))return 'scale_down.'+name.slice(11);
  const check=state.bootstrap?.checks?.find(check=>name.startsWith(`test_${check.id}_`));
  if(check)return `test_options.${check.id}.${name.slice(check.id.length+6).replace(/^limit_/,'limits.')}`;
  if(name.startsWith('load_'))return loadSettingPath(name);
  if(name.startsWith('gateway_policy_'))return 'gateway_policy.'+name.slice(15);
  if(name.startsWith('multi_user_')){const field=name.slice(11);if(field.startsWith('scenario_'))return 'multi_user.scenarios';if(field.startsWith('noisy_neighbors_')){const key=field.slice(16);return 'multi_user.noisy_neighbors.'+(key.startsWith('profile_')?'heavy_profiles':key.startsWith('trigger_')?'triggers':key);}if(field.startsWith('arrivals_'))return 'multi_user.arrivals.'+field.slice(9);if(field.startsWith('recovery_'))return 'multi_user.recovery.'+field.slice(9);if(field.startsWith('cancellation_'))return 'multi_user.cancellation.'+field.slice(13);if(field.startsWith('conversation_')){const key=field.slice(13),base='multi_user.conversations.';if(key==='sampling_seed')return base+'sampling.seed';const turn=key.match(/^turn_(\d+)$/);if(turn)return base+'turns.'+turn[1];const sample=key.match(/^(sample|weights)_(.+)$/);if(sample)return base+'sampling.'+sample[2]+'.'+(sample[1]==='weights'?'weights':'values');const task=key.match(/^task_(\d+)_(name|weight|cap|turn_(\d+))$/);if(task)return base+'workloads.'+task[1]+'.'+(task[2]==='cap'?'max_tokens':task[3]!==undefined?'turns.'+task[3]:task[2]);return base+key;}if(field.startsWith('profile_'))return 'multi_user.profile.'+field.slice(8).replace(/^(short|medium|long)_/,'$1.');if(field.startsWith('criteria_'))return 'multi_user.pass_criteria.'+field.slice(9);if(field.startsWith('think_time_'))return 'multi_user.think_time_seconds.'+field.slice(11);if(field.startsWith('shape_'))return 'multi_user.shapes';return 'multi_user.'+field;}
  const profile=name.match(/^profile_(arrivals|prefix|prefill|sessions|consistency|tools)_(.+)$/);
  if(profile)return `${profile[1]==='tools'?'tool_checks':profile[1]}.${profile[2]}`;
  const aliases={sessions_count:'sessions.sessions',sessions_delay:'sessions.delay_seconds',sessions_max_tokens:'sessions.max_tokens',example_max_tokens:'request_pack.cases[].max_tokens',example_weight:'request_pack.cases[].weight'};
  if(aliases[name])return aliases[name];
  if(/^session_turn_/.test(name))return 'sessions.workloads[].turns[]';
  if(/^session_(name|weight|cap)_/.test(name))return 'sessions.workloads[].'+({name:'name',weight:'weight',cap:'max_tokens'})[name.split('_')[1]];
  if(name.startsWith('judging_'))return 'judging.'+name.slice(8);
  if(name.startsWith('limit_'))return 'limits.'+name.slice(6);
  return name;
}
function settingBounds(name) {
  const path=settingPath(name),bounds=state.bootstrap?.limits?.[path]||{};
  const scale=/^test_.*_limit_(min_correctness|max_error_rate)$/.test(name)?100:1;
  return {...bounds,minimum:bounds.minimum==null?undefined:bounds.minimum*scale,maximum:bounds.maximum==null?undefined:bounds.maximum*scale};
}
function field(name,label,value,{type='text',hint,help,helpKey=name,min,max,step,placeholder='',required=false,hintAlways=false,full=false,hiddenLabel=false,hideInfo=false,includeLimitHelp=true,hintAction=''}={}) {
  const bounds=settingBounds(name);
  min=bounds.minimum ?? (bounds.exclusiveMinimum==null?undefined:bounds.type==='integer'?Math.floor(bounds.exclusiveMinimum)+1:bounds.exclusiveMinimum+Math.max(Number.MIN_VALUE,Math.abs(bounds.exclusiveMinimum)*Number.EPSILON));max=bounds.maximum;

  const description=hint ?? fieldDescription(helpKey).hint;
  const control=`<input id="field-${escape(name)}" name="${escape(name)}" type="${type}" value="${escape(value ?? '')}" ${required?'required':''} ${min!==undefined?`min="${min}"`:''} ${max!==undefined?`max="${max}"`:''} ${step!==undefined?`step="${step}"`:''} placeholder="${escape(placeholder)}" autocomplete="off" ${description||hintAlways?`aria-describedby="field-${escape(name)}-hint"`:''}>`;
  return renderField(name,label,control,{hint,help,helpKey,hintAlways,full,hiddenLabel,hideInfo,includeLimitHelp,hintAction});
}
function selectField(name,label,options,{hint,help,helpKey=name,wrapperId='',controlId=`field-${name}`,helpDetails=''}={}) {
  const description=hint ?? fieldDescription(helpKey).hint;
  const control=`<select id="${escape(controlId)}" name="${escape(name)}" ${description?`aria-describedby="field-${escape(name)}-hint"`:''}>${options}</select>`;
  return renderField(name,label,control,{hint,help,helpKey,wrapperId,controlId,helpDetails});
}
// HTML drops one line break right after <textarea>, so text that starts with one needs another.
function textareaText(value){const text=String(value ?? '').replace(/\r\n?/g,'\n');return text.startsWith('\n')?'\n'+text:text;}
function textField(name,label,value,{rows=4,maxLength,readOnly=false,hint,help,helpKey=name,wrapperId='',hintId=`field-${name}-hint`}={}) {
  const description=hint ?? fieldDescription(helpKey).hint;
  const control=`<textarea id="field-${escape(name)}" name="${escape(name)}" rows="${rows}" ${maxLength?`maxlength="${maxLength}"`:''} ${description?`aria-describedby="${escape(hintId)}"`:''} spellcheck="false"${readOnly?' readonly':''}>${escape(textareaText(value))}</textarea>`;
  return renderField(name,label,control,{hint,help,helpKey,wrapperId,hintId});
}
function baselineOptions(selected='') {return `<option value="">No baseline · first or standalone run</option>${state.baselines.map(b=>`<option value="${escape(b.id)}" ${b.id===selected?'selected':''}>${escape(b.name)} · ${statusLabels[b.overall] || b.overall || 'saved'} · ${date(b.saved_at)}</option>`).join('')}`;}
function schemaField(name,value,schema,{label,hint,help,helpKey=name,placeholder='Use run setting',includeLimitHelp=true,hintAction=''}={}) {
  const nullable=schema.anyOf?.some(item=>item.type==='null');
  const valueSchema=schema.anyOf?.find(item=>item.type!=='null') || schema;
  label ||= schema.title || human(name);
  if(valueSchema.enum)return selectField(name,label,valueSchema.enum.map(item=>`<option value="${escape(item)}" ${item===value?'selected':''}>${escape(item==='poisson'?'Uneven (Poisson)':item==='steady'?'Even spacing':human(item))}</option>`).join(''),{hint,help,helpKey});
  if(valueSchema.type==='array')return field(name,label,(value || []).join(', '),{hint,help,helpKey,required:true,includeLimitHelp,hintAction});
  if(valueSchema.type==='string')return field(name,label,value,{hint,help,helpKey,required:!nullable,placeholder,includeLimitHelp,hintAction});
  return field(name,label,value,{type:'number',hint,help,helpKey,step:valueSchema.type==='integer'?1:'any',required:!nullable,placeholder:nullable?placeholder:'',includeLimitHelp,hintAction});
}
function profileDefaults(key,config=state.config) {return effectiveProfileDefaults(config,state.bootstrap.profile_defaults || {},key);}
function renderProfileEditor(check,config) {
  const key=check.id;
  if(key==='gateway_attribution'){
    const settings=config.gateway_attribution,configured=Boolean(settings?.identities?.length);
    return `<div data-profile-settings="gateway_attribution"><p>${configured?`${escape(settings.identities.join(', '))} · ${number(settings.samples ?? 2)} samples per identity`:'Not configured'}</p><p class="hint">${config.targets?.[0]?.gateway?'Evidence endpoint configured':'Evidence endpoint not configured'}. Edit gateway_attribution, targets[].test_identities and targets[].gateway in JSON. Credentials use environment-variable references; put no secret values in this configuration.</p><button type="button" class="text-button" data-action="edit-setting" data-setting-path="gateway_attribution">Edit identity and evidence configuration (JSON)</button></div>`;
  }
  if(key==='scale_down')return renderScaleDownEditor(config);
  if(key==='load')return renderLoadEditor(config);
  if(key==='knee')return renderKneeEditor(check,config);
  if(key==='multi_user')return renderMultiUserEditor(config);
  if(key==='gateway_access')return renderGatewayAccessEditor(config);
  if(key==='gateway_policy')return renderGatewayPolicyEditor(config);
  if(key==='sessions')return `<input type="hidden" name="profile_edits_sessions" value="[]">${renderSessionEditor(config)}<button type="button" class="text-button reset-profile" data-action="reset-profile" data-profile="sessions">Reset this profile</button>`;
  if(key==='tools'){
    const profile=config.tool_checks || {fixtures:[],modes:null},selected=profile.modes?.join(',') || '';
    const modes=[['','Run default'],['complete','Complete responses'],['stream','Streaming responses'],['complete,stream','Complete and streaming']];
    if(!modes.some(([value])=>value===selected))modes.push([selected,'Saved selection']);
    const fixtures=typeof profile.fixtures==='string'?profile.fixtures:JSON.stringify(profile.fixtures || [],null,2);
    const conversations=typeof profile.conversations==='string'?profile.conversations:JSON.stringify(profile.conversations || [],null,2);
    return `<input type="hidden" name="profile_edits_tools" value="[]"><div data-profile-settings="tools" class="fields">${selectField('profile_tools_modes','Response modes',modes.map(([value,label])=>`<option value="${escape(value)}" ${value===selected?'selected':''}>${label}</option>`).join(''),{hint:'',help:'Run default tests both modes when streaming is enabled, otherwise complete responses. Explicit streaming requires streaming on Connect.'})}${selectField('profile_tools_forced_tool_diagnostic','Force tool choice',`<option value="false" ${config.forced_tool_diagnostic?'':'selected'}>No · test normal tool selection</option><option value="true" ${config.forced_tool_diagnostic?'selected':''}>Yes · include forced choice diagnostic</option>`,{hint:'',help:'Applies to fixtures without an explicit choice rule. Giraffe never executes tools.'})}${textField('profile_tools_fixtures','Tool fixtures (JSON)',fixtures,{rows:10,maxLength:state.bootstrap.limits['tool_checks.bytes'].maximum,hint:'Use [] for the built-in weather check.',help:`Use [] for the built-in weather check, or up to ${state.bootstrap.limits['tool_checks.fixtures'].maxItems} fixture objects with fixture_id, messages, tools, expected_calls (task assertions) or choice (mode: none, auto, required, named; named also needs name), and optional expected_content. choice.support is required or discover; max_calls defaults to 16; parallel_tool_calls is optional. Exact content checks the combined assistant text. The server validates fixture schemas and the ${diskSize(state.bootstrap.limits['tool_checks.bytes'].maximum)} configuration limit.`})}${textField('profile_tools_conversations','Tool-result conversations (JSON)',conversations,{rows:10,maxLength:state.bootstrap.limits['tool_checks.bytes'].maximum,hint:'',help:`Optional bounded conversations: fixture_id, messages, tools, steps, final_content. Each step declares expected_calls with name, arguments, result and optional outcome (success or error). Put {{observation_id}} in a result and a final_content check. Up to ${state.bootstrap.limits['tool_checks.conversations[].steps'].maxItems} steps; all final checks must pass. Tools stay available to detect repeated operations. With conversations configured, an empty fixture list skips the built-in check.`})}</div>`;
  }
  const profiles={
    prefix:{schema:'Prefix',fields:['prefix_chars','repeats','history_turns']},
    prefill:{schema:'Prefill',fields:['input_tokens','cold_repeats','max_tokens']},
    consistency:{schema:'Consistency',fields:['repetitions','levels','shapes','equality','strict'],advanced:['temperature','seed','logprobs']},
  };
  const descriptor=profiles[key];if(!descriptor)return '';
  const values={...profileDefaults(key,config),...config[key]},schema=state.bootstrap.config_schema.$defs[descriptor.schema];
  const labels={seed:'Random seed',prefix_chars:'Shared prefix (characters)',repeats:'Repeated requests',history_turns:'Conversation history turns',modes:'Conversation history',sessions:'Conversations',concurrency:'Concurrent conversations',max_tokens:'Turn cap (tokens)',delay_seconds:'Turn pause (seconds)',turns:'Conversation questions',saved_answers:'Prepared answers',repetitions:'Repetitions per case',levels:'Concurrent requests',shapes:'Question sizes',equality:'Compare answers',temperature:'Temperature',strict:'Require unanimous answers'};
  const hints={seed:'Keep this number to repeat the same arrival pattern.',prefix_chars:'Repeated opening text length; characters are different from tokens.',repeats:'Repeat each shared-prefix case this many times.',history_turns:'Prepared conversation turns included in the history comparison.',modes:'Prepared uses saved replies; earlier model replies uses answers from this run.',sessions:'Conversations to run for each chosen history type.',concurrency:'Conversations allowed at once. An accepted value is not demonstrated delivery capacity.',max_tokens:'Answer cap for each turn; the suite output cap is a default, not a ceiling.',delay_seconds:'Wait this long before the next turn in a conversation.',repetitions:'Answers per question-size and load combination.',levels:'For example: 1, 2, 4. Each level is the check’s own parallelism. An accepted value is not demonstrated delivery capacity.',shapes:'Repeat the selected question sizes at every load.',equality:'Exact text compares characters; ignore extra whitespace normalizes spacing.',temperature:'Sampling temperature sent with repeated questions.',strict:'Require agreement fails if repeated answers differ. Wrong known answers can still fail either mode.'};
  if(key==='prefill'){
    Object.assign(labels,{input_tokens:'Prompt lengths (tokens)',cold_repeats:'Fresh prompts per length',max_tokens:'Output cap (tokens)'});
    Object.assign(hints,{input_tokens:'Enter increasing lengths separated by commas, such as 2048, 8192.',cold_repeats:'Each length also sends one exact repeat of the last prompt.',max_tokens:'Answer cap for each request.'});
  }
  const render=name=>{
    const fieldName=`profile_${key}_${name}`,value=values[name];
    if(key==='consistency'&&name==='logprobs')return textField(fieldName,'Token logprob comparison (JSON)',typeof value==='string'?value:JSON.stringify(value ?? null,null,2),{rows:6,hint:'null turns this off.',help:`null disables it. {} enables streamed probability comparisons. response_mode: complete retains complete-response diagnostics (concurrent levels cannot qualify). Options: top_logprobs (${state.bootstrap.limits['consistency.logprobs.top_logprobs'].minimum}–${state.bootstrap.limits['consistency.logprobs.top_logprobs'].maximum}), strict, tolerance (logprob units; required for strict), support (discover/required), priming_rounds (${state.bootstrap.limits['consistency.logprobs.priming_rounds'].minimum}–${state.bootstrap.limits['consistency.logprobs.priming_rounds'].maximum}), compare_levels. Repetitions become corpus rounds using the existing load levels; see the request estimate. This measures token probabilities, not tokens per second.`});
    const helpNames=['concurrency','strict','equality','modes'];
    const copy={hint:name==='levels'?'For example: 1, 2, 4.':helpNames.includes(name)?'':hints[name],help:helpNames.includes(name)?hints[name]:name==='levels'?hints.levels.slice('For example: 1, 2, 4. '.length):undefined};
    if(key==='sessions'&&name==='modes')copy.help+=' Uses the saved fixed/live exact-repeat conversations. Their prompts, modes and concurrency can be changed below.';
    const choices=name==='modes'?[['fixed','Prepared history'],['live','Earlier model replies'],['fixed,live','Both history types']]:name==='shapes'?[['short','Short questions'],['long','Long questions'],['short,long','Short and long questions']]:name==='strict'?[['false','Report consistency'],['true','Require agreement']]:name==='equality'?[['bytes','Exact text'],['whitespace','Ignore extra whitespace']]:null;
    if(choices){const selected=Array.isArray(value)?value.join(','):String(value);if(!choices.some(([item])=>item===selected))choices.push([selected,'Saved selection']);return selectField(fieldName,labels[name],choices.map(([item,label])=>`<option value="${escape(item)}" ${item===selected?'selected':''}>${label}</option>`).join(''),copy);}
    if(['turns','saved_answers'].includes(name))return textField(fieldName,labels[name],(value || []).join('\n'),{hint:'',help:'Editing replaces this list. Keep prepared answers aligned with the saved conversation questions.'});
    return schemaField(fieldName,value,schema.properties[name],{label:labels[name] || human(name),...copy});
  };
  return `<input type="hidden" name="profile_edits_${key}" value="[]"><button type="button" class="text-button reset-profile" data-action="reset-profile" data-profile="${key}">Reset this profile</button><div data-profile-settings="${key}"><fieldset class="fields">${descriptor.fields.map(render).join('')}</fieldset>${descriptor.advanced?`<details class="check-advanced"><summary>More ${escape(checkGuide[key].name.toLowerCase())} settings</summary><fieldset class="fields">${descriptor.advanced.map(render).join('')}</fieldset></details>`:''}</div>`;
}
function checkCoverageWarning(check,config) {
  if(check.id==='load')return '';
  const minimum=limitValue(config,check,'min_samples') ?? config.limits.min_samples;
  const planned=check.id==='consistency'?(config.consistency || profileDefaults('consistency',config)).repetitions:null;
  return planned!=null&&planned<minimum?`Too few planned samples for coverage: ${planned} in a group; ${minimum} required.`:'';
}
function checkOverrideWarning() {return '';}
function correctnessPlan(config) {
  if(hasJsonChanges())return null;
  return currentRequestPlan() || (!state.requestPreview&&sameConfig(config,state.bootstrap.config)?state.bootstrap.request_plan:null);
}
function correctnessSource(path) {
  if(!path)return 'run default';
  if(path==='load_test'||path.startsWith('test_options.load.')||path.startsWith('load_test.'))return 'Load test settings';
  if(path.startsWith('test_options.correctness.'))return 'Answer correctness settings';
  if(path.startsWith('request_pack.cases.'))return 'saved question';
  return 'run default';
}
function renderCorrectnessExecution(config) {
  if(config.request_source!=='request_pack')return '';
  if(!config.request_pack?.cases?.length)return '';
  if(!config.checks.includes('correctness'))return '<p class="hint">Select Answer correctness to include the individual-question pass.</p>';
  const execution=correctnessPlan(config)?.request_settings?.correctness?.execution;
  if(!execution)return `<p class="hint" role="status">${state.requestPreview?.status==='error'?'Question execution plan unavailable. Correct the settings and refresh the preview.':hasJsonChanges()?'Apply JSON changes to update the question execution plan.':'Updating the question execution plan…'}</p>`;
  if(!execution.active)return '<p class="hint">Select Answer correctness to include the individual-question pass.</p>';
  const shared=execution.shared_with,concurrency=execution.concurrency,timeout=execution.request_timeout_seconds;
  const phases=[];
  if(execution.quiet_requests)phases.push(`${counted(execution.quiet_requests,'request')} in an individual-question pass, one at a time`);
  if(shared)phases.push(`the selected ${catalogTitle(shared)} traffic`);
  else if(execution.repeated_requests)phases.push(`${counted(execution.repeated_requests,'request')} in a repeated pass, up to ${number(concurrency.value)} in progress`);
  return `<p>${escape(phases.join(', followed by '))}.</p><p class="hint">Timeout per request: ${number(timeout.value)} seconds · ${escape(correctnessSource(timeout.source))}.</p><p class="hint">${shared?`Repeated requests in progress: uses ${escape(correctnessSource(concurrency.source))}.`:`Maximum requests in progress: ${number(concurrency.value)} · ${escape(correctnessSource(concurrency.source))}${concurrency.limited_by?' · limited by Run limits':''}.`}</p>`;
}
function updateCorrectnessExecution(config) {
  const execution=$('[data-correctness-execution]');if(execution){const markup=renderCorrectnessExecution(config);execution.innerHTML=markup;execution.hidden=!markup&&execution.getAttribute?.('aria-invalid')!=='true';}
  const card=$('[data-test-card="correctness"]'),check=state.bootstrap.checks.find(check=>check.id==='correctness');
  if(card&&check)updateCheckRow(check,config,card);
}
// Only untouched browser limits follow selection. Imported, rerun and edited
// values stay explicit even when they happen to equal the browser defaults.
const kneeLimits=['concurrency','max_duration_seconds','max_requests'];
function kneeLimit(config,name) {
  return state.browserLimits?.includes(name)?null:config[name];
}
function markLimitEdited(name) {
  state.browserLimits=state.browserLimits?.filter(key=>key!==name);
}
function applyBrowserLimits(config) {
  for(const name of state.browserLimits||[])config[name]=config.checks.includes('knee')?null:state.bootstrap.config[name];
}
function kneeDefaultCap() {
  return state.bootstrap.checks.find(check=>check.id==='knee').defaults.concurrency;
}
function kneeSummary(config) {
  const limit=kneeLimit(config,'concurrency');
  const cap=limit ?? kneeDefaultCap();
  const targets=config.overlap_models?config.targets.length:1;
  return `${limit==null?'Default':'Custom'} maximum: ${number(cap)} concurrent request${cap===1?'':'s'}${targets>1?` · ${number(Math.max(1,Math.floor(cap/targets)))} per endpoint`:''}`;
}
function renderKneeEditor(check,config) {
  const labels=['Maximum concurrent requests','Total time limit (seconds)','Total request limit'];
  const inputs=kneeLimits.map((name,index)=>field('knee_'+name,labels[index],kneeLimit(config,name)??check.defaults[name],{
    type:'number',step:name==='max_duration_seconds'?'any':1,helpKey:name,hint:'',
    placeholder:name==='concurrency'?`Default (${check.defaults.concurrency})`:'Not set',
  }));
  return `<p>Giraffe repeats the same requests and uses the measured throughput to choose each new concurrency level.</p>
  <p class="hint">Edits here change Run limits for all selected checks. With no shared limit, Knee discovery defaults to ${check.defaults.concurrency} concurrent requests.</p>
  <fieldset class="fields">${inputs.join('')}</fieldset><button type="button" class="text-button reset-test" data-action="reset-knee">Reset to default</button>`;
}
// The shared inputs remain the single source for validation and serialization.
function setKneeLimit(form,name,value) {
  const enabled=value!=='';
  markLimitEdited(name);
  if(name==='max_duration_seconds')form.elements.max_duration_unit.value=state.timeUnit='s';
  form.elements[name+'_enabled'].checked=enabled;
  toggleRunLimit(name,enabled);
  form.elements[name].value=state.limitValues[name]=value;
}
function effectiveCheckSummary(check,config) {
  if(check.id==='knee')return kneeSummary(config);
  if(check.id==='gateway_policy'){if(!config.gateway_policy)return 'Not configured · declare identities, policy and offered work';const s=gatewayPolicySettings(config);return `${s.capability} · ${s.users.length} identities · ${s.users.reduce((n,u)=>n+u.requests,0)} request cap · ${s.duration_seconds}s`;}
  if(check.id==='gateway_attribution'){const s=config.gateway_attribution;return s?.identities?.length?`${s.identities.length} identities · ${s.samples ?? 2} samples each · bounded read-only evidence`:'Not configured · select identities and an evidence endpoint in JSON';}
  if(check.id==='multi_user'){const s=multiUserSettings(config,state.bootstrap.multi_user.defaults);return `${s.levels.join(' → ')} users · ${config.concurrency==null?'No shared request ceiling':`${config.concurrency} shared request slots`} · ${s.duration_seconds}s per window · ${(s.scenarios||['repeated_requests']).map(human).join(', ')}`; }
  if(check.id==='scale_down'){const s=scaleDownSettings(config);return `${s.target} · ${s.long_cohort_size} long stream${s.long_cohort_size===1?'':'s'} · ${s.requests_per_second} follow-up requests/s · ${s.grace_seconds}s grace from ${human(s.grace_anchor)}`;}
  const parts=[];
  const timeout=check.id==='load'?loadSettings(config).request_timeout_seconds:check.id==='gpu'?null:optionValue(config,check,'request_timeout_seconds') ?? config.request_timeout_seconds;
  if(timeout!=null&&check.id!=='correctness')parts.push(`Request timeout ${elapsed(timeout)}`);
  if(check.id==='access')parts.push('1 short request');
  else if(check.id==='load'){const settings=loadSettings(config);parts.push(`${counted(Object.keys(loadTitles).filter(type=>settings.workloads[type].enabled).length,'workload')}`,validLoadLevels(settings.patterns.concurrent.levels)?`${settings.patterns.concurrent.levels.join(', ')} concurrent`:'Enter valid concurrency levels');}
  else if(check.id==='gpu')parts.push(config.targets[0].metrics_url?'Metrics URL configured':'Automatic metrics discovery');
  else if(check.id==='tools'){
    const fixtures=config.tool_checks?.fixtures,conversations=config.tool_checks?.conversations;
    parts.push(typeof fixtures==='string'?'Invalid tool fixture draft':Array.isArray(fixtures)&&fixtures.length?`${fixtures.length} tool ${fixtures.length===1?'fixture':'fixtures'}`:conversations?.length?'No single-response fixtures':'Built-in weather check');
    if(conversations?.length)parts.push(typeof conversations==='string'?'Invalid conversation draft':`${conversations.length} tool-result conversations`);
    if(Array.isArray(fixtures)){const choices=[...new Set(fixtures.map(f=>f.choice?.mode).filter(Boolean))];if(choices.length)parts.push(`Choice: ${choices.join(', ')}`);}
    parts.push((config.tool_checks?.modes || (config.stream?['complete','stream']:['complete'])).map(mode=>mode==='stream'?'Streaming':'Complete').join(' + '));
    const attempts=optionValue(config,check,'samples');parts.push(`${attempts} ${Number(attempts)===1?'attempt':'attempts'} per case`);
    if(Array.isArray(fixtures)&&fixtures.some(item=>item.expected_content))parts.push('Assistant text and calls checked');
    if((!fixtures?.length&&!conversations?.length)||(Array.isArray(fixtures)&&fixtures.some(item=>!item.choice)))parts.push(config.forced_tool_diagnostic?'Includes forced tool diagnostic':'Normal tool choice');
  }
  else if(check.id==='correctness'&&config.request_source==='request_pack'){
    const count=config.request_pack?.cases?.length;
    parts.push(count==null?'My questions':`${count} saved ${count===1?'question':'questions'}`);
    parts.push(config.checks.includes('load')?'Individual pass, then Load test traffic':'Individual pass, then repeated pass');
  }
  else if(check.id==='correctness'){
    const row=correctnessPlan(config)?.rows?.find(row=>row.id==='correctness');
    parts.push(row?.requests_per_target!=null?`${number(row.requests_per_target)} requests`:`At least ${optionValue(config,check,'samples')} requests`);
    parts.push(`Up to ${optionValue(config,check,'concurrency')} in progress`);
  }
  else if(['prefix','prefill','sessions','consistency'].includes(check.id)){
    const profile={...profileDefaults(check.id,config),...config[check.id]};
    if(check.id==='prefix')parts.push(`${profile.repeats} repeats`,`${profile.prefix_chars} shared characters`);
    if(check.id==='prefill')parts.push(`${(profile.input_tokens || []).map(value=>number(value)).join(', ')} tokens`,`${number((profile.input_tokens || []).length*(profile.cold_repeats+1))} requests`);
    if(check.id==='sessions')parts.push(`${profile.sessions} conversations`,`${profile.concurrency} at a time`);
    if(check.id==='consistency'){parts.push(`${profile.repetitions} ${profile.logprobs?'corpus rounds':'repeats'}`,`${(profile.levels || []).join(', ')} requests at a time`);if(profile.logprobs)parts.push(`Logprobs · ${profile.logprobs.response_mode || 'stream'} responses · ${profile.logprobs.strict?'strict':'diagnostic'}`);}
  }else{
    if(check.option_fields.includes('samples')){
      const samples=optionValue(config,check,'samples');
      parts.push(['correctness','json'].includes(check.id)?`At least ${samples} questions`:check.id==='context'?`At least ${samples} requests`:`${samples} sample requests`);
    }
    if(check.option_fields.includes('concurrency'))parts.push(`${optionValue(config,check,'concurrency')} at a time`);
  }
  if(check.id==='serving')parts.push(`${number(limitValue(config,check,'max_error_rate')*100,1)}% errors allowed`);
  if(check.limit_fields.includes('min_correctness'))parts.push(`${number(limitValue(config,check,'min_correctness')*100,1)}% correct required`);
  if(check.limit_fields.includes('latency_ms')){const value=limitValue(config,check,'latency_ms');parts.push(value==null?'No response-time target':`Answer within ${ms(value)}`);}
  if(!parts.length&&check.id==='first_output'){const value=limitValue(config,check,'first_output_ms');parts.push(value==null?'Measure without a first-answer target':`First answer ${ms(value)}`);}
  return parts.join(' · ') || 'Uses this check’s defaults';
}
function renderCheckInfo(check,config) {
  const guide=checkGuide[check.id];
  if(guide.help)return infoHelp(`check_${check.id}`,guide.name,guide.help);
  const details=`<dl class="check-info-details"><div><dt>Sends</dt><dd>${escape(guide.sends)}</dd></div><div><dt>Shows</dt><dd>${escape(guide.shows)}</dd></div><div><dt>Settings</dt><dd data-effective-settings>${escape(effectiveCheckSummary(check,config))}</dd></div></dl>`;
  return infoHelp(`check_${check.id}`,guide.name,guide.purpose,details);
}
function updateCheckRow(check,config,card) {
  const badge=$('[data-setting-state]',card);if(badge)badge.textContent=testSettingsLabel(check,config);
  const effective=$('[data-effective-settings]',card);if(effective)effective.textContent=effectiveCheckSummary(check,config);
  const summary=$('[data-load-card-summary]',card);if(summary)summary.textContent=effectiveCheckSummary(check,config);
}
function sharedLimitsSummary(config) {
  const seconds=config.max_duration_seconds;
  const duration=seconds==null?'Duration not set':config.checks?.includes('knee')?kneeTimeLimit(seconds):
    seconds>=3600?`${Math.floor(seconds/3600)}h ${Math.floor(seconds%3600/60)}m`:elapsed(seconds);
  return [config.max_requests!=null?`${number(config.max_requests)} requests`:'Requests not set',duration,config.concurrency!=null?`${number(config.concurrency)} at once`:config.checks?.includes('knee')?`Knee discovery · ${kneeSummary(config)}`:'Simultaneous not set'].join(' · ');
}
function updateSharedSettingsSummaries(config) {
  const form=$('#new-run-form'),knee=state.bootstrap.checks.find(check=>check.id==='knee');
  if(knee)for(const name of kneeLimits){
    const input=form?.elements?.['knee_'+name];
    if(input&&input!==document.activeElement)input.value=kneeLimit(config,name)??knee.defaults[name]??'';
  }
  const hint=$('#field-concurrency-hint');
  if(hint&&config.concurrency==null)hint.textContent=config.checks.includes('knee')?`Knee discovery · ${kneeSummary(config)}`:'Not set';
  const summary=$('#run-ceilings-summary');if(summary)summary.textContent=sharedLimitsSummary(config);
}
function renderSharedRunSettings(config) {
  const rows=[
    ['max_duration_seconds','Maximum duration','When this time limit is reached, Giraffe stops sending new requests and cancels all requests still in progress. Tests can finish earlier. Completed results are kept; AI evaluation and report saving happen afterward. Server-side work may continue if the server does not honor cancellation.'],
    ['max_requests','Maximum requests','Maximum inference requests charged across all targets. Not charged: the connection preflight and the readiness probe after a cold-start restart; the report lists them as exempt. Shared by all selected checks and split into per-endpoint quotas. Scheduled requests may use budget without being sent to the endpoint. AI evaluator calls have separate limits.'],
    ['concurrency','Simultaneous limit','Ceiling on unfinished target requests across all endpoints. Each check keeps its own parallelism. An accepted value is not demonstrated delivery capacity.'],
  ];
  const row=(name,label,help)=>{
    const enabled=config[name]!=null;
    const unit=state.timeUnit||'s',factor=name==='max_duration_seconds'?({s:1,min:60,h:3600}[unit]):1;
    const value=enabled?config[name]/factor:null;
    const input=field(name,name==='max_duration_seconds'?'Duration':name==='max_requests'?'Request count':name==='concurrency'?'Simultaneous request count':label,value,{type:'number',step:name==='max_duration_seconds'?'any':1,required:enabled,hiddenLabel:true,hideInfo:true,help,hintAlways:true,hint:enabled?'':'Not set'}).replace('autocomplete="off"',`autocomplete="off" ${enabled?'':'disabled'}`);
    const fullHelp=[help,state.bootstrap?.cap_explanations?.[settingPath(name)]?.help].filter(Boolean).join(' ');
    return `<div class="optional-run-limit" data-run-limit="${name}"><div class="test-selection-line"><label class="run-limit-selection"><input type="checkbox" name="${name}_enabled" data-limit-toggle="${name}" aria-controls="field-${name}" aria-describedby="field-${name}-hint" ${enabled?'checked':''}><span>${label}</span></label>${infoHelp(name,label,fullHelp)}</div>${input}${name==='max_duration_seconds'?selectField('max_duration_unit','Time unit',['s','min','h'].map(value=>`<option value="${value}" ${value===unit?'selected':''}>${value}</option>`).join('')):''}</div>`;
  };
  return `<section class="setup-section shared-run-settings" aria-labelledby="shared-settings-title"><details class="shared-settings-editor" id="shared-settings"><summary class="shared-settings-summary"><h2 id="shared-settings-title">Run limits</h2><span class="run-ceilings-values" id="run-ceilings-summary">${escape(sharedLimitsSummary(config))}</span><span class="shared-settings-edit" aria-hidden="true"><span class="when-closed">Edit limits</span><span class="when-open">Close limits</span></span></summary><div class="setup-body"><div class="fields three run-limit-fields">${rows.map(args=>row(...args)).join('')}</div><div class="fields">${field('request_timeout_seconds','Default request timeout (seconds)',config.request_timeout_seconds,{type:'number',step:'any',required:true,hint:''})}${field('max_memory_mb','Max memory growth (MiB)',config.max_memory_mb,{type:'number',required:true,hint:'0 turns off the memory limit.',help:fieldDescription('max_memory_mb').hint})}</div></div></details><p class="checks-plan-summary sr-only" id="checks-plan-summary">Preparing request estimate…</p></section>`;
}
function toggleRunLimit(name,enabled) {
  const form=$('#new-run-form'),input=form?.elements[name];if(!input)return;
  state.limitValues ||= {};
  if(enabled){input.value=state.limitValues[name] ?? '';input.disabled=false;input.required=true;}
  else {if(input.value!=='')state.limitValues[name]=input.value;input.value='';input.disabled=true;input.required=false;input.removeAttribute?.('aria-invalid');}
  const hint=$(`#field-${name}-hint`);if(hint)hint.textContent=enabled?'':'Not set';
}
function renderCheckSelection(config) {
  return `<section class="setup-section check-selection" id="test-selection"><h2 tabindex="-1">Choose your checks</h2><div class="setup-body">

  <div class="catalogue-toolbar"><div class="filter-group" aria-label="Show checks"><button type="button" class="text-button" data-action="catalogue-filter" data-catalogue-filter="selected" aria-pressed="${state.catalogueFilter==='selected'}">Selected (<span id="catalogue-selected-count">${config.checks.length}</span>)</button><button type="button" class="text-button" data-action="catalogue-filter" data-catalogue-filter="all" aria-pressed="${state.catalogueFilter!=='selected'}">All checks</button></div><div class="catalogue-bulk"><button type="button" class="text-button" data-action="select-tests">Select all</button><button type="button" class="text-button" data-action="clear-tests">Clear</button></div></div>
  <p class="sr-only" id="selection-summary" >${config.checks.length} checks selected</p>
  <div id="catalogue-browse-tools" ${state.catalogueFilter==='selected'?'hidden':''}><div class="catalogue-browse-header"><label class="catalogue-search"><span class="sr-only">Find a check</span><input type="search" id="check-search" placeholder="Find a check" value="${escape(state.catalogueSearch || '')}" autocomplete="off"></label><button type="button" class="text-button" data-action="quick-checks">Reset to defaults</button></div><div class="catalogue-categories" aria-label="Check categories"><button type="button" class="catalogue-filter" data-action="catalogue-category" data-category="all" aria-pressed="${!state.catalogueCategory||state.catalogueCategory==='all'}">All categories</button>${checkGroups.map(group=>`<button type="button" class="catalogue-filter" data-action="catalogue-category" data-category="${group.id}" aria-pressed="${state.catalogueCategory===group.id}">${group.title}</button>`).join('')}</div></div>
  <div id="test-catalogue"><div class="test-cards check-catalogue" id="test-cards">${checkGroups.map(group=>{const chosen=group.checks.filter(id=>config.checks.includes(id)).length;return `<section class="catalogue-group${chosen?' has-selection':''}" data-catalogue-group="${group.id}" aria-labelledby="group-${group.id}-title"><div class="catalogue-group-heading"><div class="group-title"><h3 id="group-${group.id}-title">${group.title}</h3><p class="group-blurb">${group.blurb}</p></div><span class="group-count" data-group-count>${chosen} of ${group.checks.length}</span><button type="button" class="text-button group-toggle" data-action="select-group" data-category="${group.id}" data-group-toggle>${chosen===group.checks.length?'Clear':'Select all'}</button></div><div class="catalogue-group-cards">${group.checks.map(id=>renderTestCard(state.bootstrap.checks.find(check=>check.id===id),config)).join('')}</div></section>`;}).join('')}</div><p class="hint catalogue-empty" id="catalogue-empty" role="status" hidden></p></div>
  <p class="hint" id="no-tests-selected" ${config.checks.length?'hidden':''}>Choose at least one check before reviewing the run.</p>
  </div></section>`;
}
function testSettingsLabel(check,config) {
  if(check.id==='scale_down')return config.scale_down?(config.checks.includes('scale_down')?'Configured':'Saved draft'):'';
  const custom=Object.keys(config.test_options?.[check.id] || {}).length>0||
    (check.id==='load'&&!sameConfig(loadSettings(config),loadSettings({...config,load_test:null})))||
    (check.id==='multi_user'&&config.multi_user!=null&&!sameConfig(multiUserSettings(config,state.bootstrap.multi_user.defaults),state.bootstrap.multi_user.defaults));
  return custom?(config.checks.includes(check.id)?'Overrides':'Saved overrides'):'';
}
function checkSettingValue(name,value) {
  if(value==null)return ['first_output_ms','latency_ms','stream_gap_ms','min_output_tokens_per_second'].includes(name)?'measure only':'not set';
  if(['min_correctness','max_error_rate'].includes(name))return `${number(value*100,1)}%`;
  const unit={samples:'requests',concurrency:'at a time',context_limit:'tokens',max_output_tokens:'tokens',request_timeout_seconds:'seconds',sustained_seconds:'seconds',metrics_max_age_seconds:'seconds',cancel_after_ms:'ms',deadline_probe_ms:'ms',cancel_after_chunks:'chunks',cleanup_seconds:'seconds',trace_wait_seconds:'seconds',first_output_ms:'ms',latency_ms:'ms',stream_gap_ms:'ms',min_output_tokens_per_second:'tokens/second',min_samples:'usable answers'}[name];
  return `${value}${unit?' '+unit:''}`;
}
function checkFieldHelp(check,name,kind='option') {
  if(check.id==='correctness')return {
    samples:'Repeat the built-in questions until at least this many requests have run. All three questions are covered.',
    concurrency:'Start another request whenever one finishes.',
    request_timeout_seconds:'Time allowed for each request, starting when it is sent.',
    max_output_tokens:'Maximum generated tokens per request.',
    min_correctness:'Minimum percentage of scored answers that must pass. Missing scores can make the result inconclusive.',
  }[name];
  if(check.id==='serving')return {
    samples:'Number of additional short requests, sent one at a time. Excludes the initial request.',
    max_output_tokens:'Maximum generated tokens per request.',
    request_timeout_seconds:'Time allowed for each repeated request.',
    max_error_rate:'Percentage of failed, timed-out or invalid responses allowed. 0 allows none. Intentional cancellations are excluded.',
  }[name];
  if(check.id==='tools'&&name==='samples')return 'Send every tool fixture and conversation this many times in each response mode. One wrong attempt fails the check. A case whose first attempt ends in a request error is not repeated, and the forced diagnostic runs once. Leave blank to use the run setting.';
  const descriptions={
    samples:({generation:'Repeat the generated long-answer request.',context:'Minimum requests across the generated context cases. Calibration and retries can add requests.',correctness:'Minimum generated questions; every built-in case is covered.',json:'Minimum generated JSON questions; every built-in case is covered.',cancellation:'Requests for normal controls and again for follow-up health checks.',recovery:'Short health requests after the load period.'})[check.id] || 'Requests used by this check.',
    context_limit:'Declared server context length, used to size generated questions. This does not change the server.',
    sustained_seconds:'Send load for this long, then check recovery. The run budget can stop load earlier.',
    metrics_max_age_seconds:'Older server measurements are reported as stale.',
    server_log:'Path on the Giraffe machine to supported server logs.',trace_file:'Path on the Giraffe machine to supported request traces.',
    cancel_after_ms:'Cancel the streaming probe after this delay.',deadline_probe_ms:'Intentionally time out a probe after this delay.',
    cancel_after_chunks:'For server verification, wait for this many answer chunks before cancelling.',
    cleanup_seconds:'Wait for cancelled server work to finish cleaning up.',trace_wait_seconds:'Wait for cancellation evidence to appear in logs or traces.',
    min_correctness:'Required share of scored answers that match the expected answer.',max_error_rate:'Largest allowed share of failed requests.',
    first_output_ms:'Longest acceptable wait for useful answer text.',latency_ms:'Longest acceptable wait for a complete answer.',
    stream_gap_ms:'Longest acceptable pause between answer chunks.',min_output_tokens_per_second:'Minimum answer generation speed when token usage is available.',
    min_samples:'Fewer usable answers make the measurement inconclusive.',
  };
  const help=fieldDescription(`${kind==='limit'?'limit':'test'}_${name}`).help;
  return [descriptions[name],help,kind==='limit'&&state.bootstrap.limits_schema.properties[name]?.anyOf?'Blank means measure only.':''].filter(Boolean).join(' ');
}
function checkFieldHint(check,config,name,kind='option',showValue=false) {
  const saved=config.test_options?.[check.id] || {},overrides=kind==='limit'?(saved.limits || {}):saved;
  if(kind==='option'&&check.id==='first_output'&&config.checks.includes('serving')&&config.test_options?.serving?.[name]!=null)return `${catalogTitle('serving')} owns this shared request setting: ${checkSettingValue(name,optionValue(config,check,name))}. Change it in ${catalogTitle('serving')}; the saved First answer override stays a draft.`;
  const overridden=Object.hasOwn(overrides,name)&&(kind==='limit'||overrides[name]!=null);
  const defaultValue=kind==='limit'?(Object.hasOwn(config.limits || {},name)?config.limits[name]:check.defaults.limits[name]):optionDefault(config,check,name);
  const value=kind==='limit'?limitValue(config,check,name):optionValue(config,check,name);
  const origin=(kind==='limit'&&Object.hasOwn(config.limits || {},name))||config[name]!=null?'run default':'check default';
  if(check.id==='correctness')return `${overridden?'Custom':`Using ${name==='concurrency'&&config.default_concurrency!=null?'run default':origin}`}: ${checkSettingValue(name,value)}`;
  const optionalTarget=kind==='limit'&&state.bootstrap.limits_schema.properties[name]?.anyOf?.some(item=>item.type==='null');
  if(value==null&&optionalTarget)return overridden&&defaultValue!=null?`Measure only · ${origin}: ${checkSettingValue(name,defaultValue)}`:'Measure only';
  const shown=value=>check.id==='tools'&&name==='samples'?`${value} per case`:checkSettingValue(name,value);
  if(overridden)return `Custom · ${origin}: ${shown(defaultValue)}`;
  return `${human(origin)}${showValue?`: ${shown(value)}`:''}`;
}
function runLimitHint(name,config) {
  const explanation='An accepted value is not demonstrated delivery capacity.';
  if(name==='load_patterns_concurrent_levels')return config.load_test?.workloads?.interference?.mode==='short_during_long'?'Used by maintained-concurrency traffic and the short-request / long-answer test.':'Used by maintained-concurrency traffic and the long-input / short-answer test.';
}
function effectiveParallelism(config) {return Math.min(config.default_concurrency ?? state.bootstrap.config_schema.properties.default_concurrency.default,config.concurrency==null?Infinity:Math.max(1,Math.floor(config.concurrency/(config.overlap_models?config.targets.length:1))));}
function updateRunLimitHints(config) {
  for(const name of ['load_patterns_concurrent_levels']){const hint=$(`#field-${name}-hint`);if(hint)hint.textContent=runLimitHint(name,config);}
}
function updateCheckFieldHints(config) {
  updateRunLimitHints(config);
  const shared=$('[data-serving-shared-settings]');if(shared)shared.hidden=!config.checks.includes('first_output');
  const form=$('#new-run-form');
  if(form)for(const id of ['serving','first_output']){const check=state.bootstrap.checks.find(check=>check.id===id);for(const name of ['samples','max_output_tokens','request_timeout_seconds']){const input=form.elements[`test_${id}_${name}`];if(!input)continue;const owned=id==='first_output'&&config.checks.includes('serving')&&config.test_options?.serving?.[name]!=null;input.readOnly=owned;if(input.dataset?.inherited==='true'||owned)input.value=optionValue(config,check,name)??'';}}
  if(form)for(const [name,input] of Object.entries(form.elements)){
    if(!input||input.type&&input.type!=='number')continue;
    const bounds=settingBounds(input.name||name);
    if(bounds.maximum!=null)input.max=String(bounds.maximum);
    else input.removeAttribute?.('max');
  }
  for(const warning of $$('[data-check-override-warning]')){
    const check=state.bootstrap.checks.find(item=>item.id===warning.dataset.checkOverrideWarning);
    const message=check?checkOverrideWarning(check,config,true):'';
    warning.textContent=message;warning.hidden=!message||!(config.checks.includes(check.id)||state.openTest===check.id);
  }
  for(const warning of $$('[data-check-coverage]')){
    const check=state.bootstrap.checks.find(item=>item.id===warning.dataset.checkCoverage);
    const message=check?checkCoverageWarning(check,config):'';
    warning.textContent=message;warning.hidden=!message||!(config.checks.includes(check.id)||state.openTest===check.id);
  }
  for(const hint of $$('[data-check-field-hint]')){
    const check=state.bootstrap.checks.find(item=>item.id===hint.dataset.checkId);
    if(check){
      const name=hint.dataset.settingName,kind=hint.dataset.settingKind;
      const input=form?.elements[`test_${check.id}_${kind==='limit'?'limit_':''}${name}`];
      hint.textContent=checkFieldHint(check,config,name,kind,input?.value==='');
    }
  }
  for(const reset of $$('[data-reset-test]'))reset.hidden=reset.dataset.resetTest!=='load'&&!Object.keys(config.test_options?.[reset.dataset.resetTest] || {}).length;
  for(const reset of $$('[data-reset-check-setting]')){
    const options=config.test_options?.[reset.dataset.resetCheckId] || {},saved=reset.dataset.resetCheckKind==='limit'?(options.limits || {}):options;
    reset.hidden=!Object.hasOwn(saved,reset.dataset.resetCheckSetting);
  }
}
function checkSettingReset(check,config,name,kind='option') {
  if(check.id!=='correctness')return '';
  const options=config.test_options?.[check.id] || {},saved=kind==='limit'?(options.limits || {}):options;
  return `<button type="button" class="text-button small" data-reset-check-setting="${name}" data-reset-check-id="${check.id}" data-reset-check-kind="${kind}" aria-label="Reset ${escape(human(name))} to default" ${Object.hasOwn(saved,name)?'':'hidden'}>Reset to default</button>`;
}
function resetCheckSetting(button) {
  assertAppliedConfig();captureFormDraft();
  const id=button.dataset.resetCheckId,name=button.dataset.resetCheckSetting,kind=button.dataset.resetCheckKind,check=state.bootstrap.checks.find(check=>check.id===id);
  const options=state.config.test_options?.[id],saved=kind==='limit'?options?.limits:options;
  if(saved)delete saved[name];
  if(options?.limits&&!Object.keys(options.limits).length)delete options.limits;
  if(options&&!Object.keys(options).length)delete state.config.test_options[id];
  const form=$('#new-run-form'),input=form.elements[`test_${id}_${kind==='limit'?'limit_':''}${name}`];
  input.value=kind==='limit'?limitValue(state.config,check,name)*(['min_correctness','max_error_rate'].includes(name)?100:1):optionDefault(state.config,check,name);
  input.dataset.inherited='true';
  form.elements[`test_mode_${id}`].value=Object.keys(state.config.test_options?.[id] || {}).length?'custom':'default';
  configChanged();syncTestControls();updateBounds();scheduleRequestPlan();
}
function markCheckHint(markup,check,name,kind) {
  return markup.replace('class="hint" id=',`class="hint" data-check-field-hint data-check-id="${check.id}" data-setting-name="${name}" data-setting-kind="${kind}" id=`);
}
function renderTestCard(check,config) {
  if(!check)return '';
  const guide=checkGuide[check.id],selected=config.checks?.includes(check.id),custom=Object.keys(config.test_options?.[check.id] || {}).length>0;
  const warningsVisible=selected||state.openTest===check.id;
  const ownQuestions=check.id==='correctness'&&config.request_source==='request_pack';
  const optionLabels={samples:'Sample requests',concurrency:'Concurrent requests',context_limit:'Context length (tokens)',max_output_tokens:'Output cap (tokens)',request_timeout_seconds:'Request timeout (seconds)',sustained_seconds:'Load duration (seconds)',metrics_max_age_seconds:'Metric freshness (seconds)',server_log:'Server log path',trace_file:'Trace file path',cancel_after_ms:'Cancel after (ms)',deadline_probe_ms:'Probe deadline (ms)',cancel_after_chunks:'Chunks before cancellation',cleanup_seconds:'Cleanup wait (seconds)',trace_wait_seconds:'Trace wait (seconds)'};
  const advancedOptions=new Set(['server_log','trace_file','cancel_after_chunks','cleanup_seconds','trace_wait_seconds']);
  const runOptions=new Set();
  const correctnessLabels={samples:'Minimum requests',concurrency:'Maximum requests in progress',request_timeout_seconds:'Timeout per request (seconds)',max_output_tokens:'Output token limit'};
  const option=name=>{let markup=schemaField(`test_${check.id}_${name}`,optionValue(config,check,name),state.bootstrap.option_schema.properties[name],{label:check.id==='correctness'?correctnessLabels[name]:check.id==='tools'&&name==='samples'?'Attempts per case':optionLabels[name] || human(name),helpKey:`test_${name}`,help:checkFieldHelp(check,name),hint:checkFieldHint(check,config,name),placeholder:'Use default',includeLimitHelp:!['serving','correctness'].includes(check.id),hintAction:checkSettingReset(check,config,name)});if(check.id==='first_output'&&config.checks.includes('serving')&&config.test_options?.serving?.[name]!=null)markup=markup.replace('autocomplete="off"','autocomplete="off" readonly');return markCheckHint(markup,check,name,'option');};
  const limitLabels={first_output_ms:'First answer (ms)',latency_ms:'Completion limit (ms)',stream_gap_ms:'Stream pause (ms)',min_output_tokens_per_second:'Minimum rate (tok/s)',max_error_rate:'Errors allowed (%)',min_correctness:'Correct answers (%)',min_samples:'Minimum usable answers'};
  const primaryLimits=new Set(['first_output_ms','latency_ms','min_correctness','max_error_rate','min_samples']);
  const limit=name=>markCheckHint(['min_correctness','max_error_rate'].includes(name)?field(`test_${check.id}_limit_${name}`,check.id==='correctness'?'Required correct answers (%)':limitLabels[name],limitValue(config,check,name)*100,{type:'number',step:'any',required:true,helpKey:`limit_${name}`,help:checkFieldHelp(check,name,'limit'),hint:checkFieldHint(check,config,name,'limit'),includeLimitHelp:!['serving','correctness'].includes(check.id),hintAction:checkSettingReset(check,config,name,'limit')}):schemaField(`test_${check.id}_limit_${name}`,limitValue(config,check,name),state.bootstrap.limits_schema.properties[name],{label:limitLabels[name] || human(name),helpKey:`limit_${name}`,help:checkFieldHelp(check,name,'limit'),placeholder:'Measure only',hint:checkFieldHint(check,config,name,'limit')}),check,name,'limit');
  const requestFields=check.option_fields.filter(name=>!advancedOptions.has(name)&&!runOptions.has(name));
  const timeout=requestFields.includes('request_timeout_seconds')?option('request_timeout_seconds'):'';
  const requests=requestFields.filter(name=>name!=='request_timeout_seconds').map(option).join('');
  const inherited=check.option_fields.filter(name=>runOptions.has(name)).map(option).join('');
  const diagnostics=check.option_fields.filter(name=>advancedOptions.has(name)).map(option).join('');
  const criteriaFields=check.limit_fields.filter(name=>primaryLimits.has(name));
  const criteria=criteriaFields.map(limit).join('');
  const moreCriteria=check.limit_fields.filter(name=>!primaryLimits.has(name)).map(limit).join('');
  const hostsQuestions=check.id===questionSourceOwner(config)&&
    (check.id!=='knee'||config.request_source==='request_pack'||config.request_pack);
  const questionSource=hostsQuestions?`<div class="catalogue-question-source"><div data-question-sharing>${renderQuestionSharing(config)}</div>${renderRequestSource(config)}</div>`:'';
  const questionExecution=check.id==='correctness'?renderCorrectnessExecution(config):'';
  const inactiveControls=check.id==='correctness'?`<div id="field-request_pack_correctness" tabindex="-1" data-pack-request-settings data-correctness-execution ${questionExecution?'':'hidden'}>${questionExecution}</div><span class="field-error" id="field-request_pack_correctness-error" hidden></span><span class="hint field-warning" id="field-request_pack_correctness-warning" hidden></span>`:'';
  return `<section class="test-card catalogue-row" data-test-card="${check.id}" data-category="${checkGroups.find(group=>group.checks.includes(check.id))?.id || ''}" data-search="${escape(`${guide.name} ${guide.purpose} ${check.title} ${check.id}`.toLowerCase())}">
  <div class="test-card-heading"><div class="test-row-copy"><div class="test-selection-line"><label class="test-selection"><input type="checkbox" name="check" value="${check.id}" ${selected?'checked':''}><span>${escape(guide.name)}</span></label>${renderCheckInfo(check,config)}</div><p class="test-description">${escape(guide.purpose)}</p><p class="hint" data-load-card-summary>${escape(effectiveCheckSummary(check,config))}</p></div><div class="test-row-actions"><button type="button" class="button small configure-test" data-configure-test="${check.id}" aria-label="Settings for ${escape(guide.name)}" aria-expanded="false" aria-controls="settings-${check.id}"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 6h7M15 6h1M4 14h1M9 14h7"/><circle cx="13" cy="6" r="2"/><circle cx="7" cy="14" r="2"/></svg>Settings</button></div></div>
  <p class="hint check-row-warning" data-check-override-warning="${check.id}" ${warningsVisible&&checkOverrideWarning(check,config)?'':'hidden'}>${escape(checkOverrideWarning(check,config,true))}</p>
  <div data-check-runtime-warning="${check.id}" hidden></div><p class="hint check-row-warning" data-check-coverage="${check.id}" ${warningsVisible&&checkCoverageWarning(check,config)?'':'hidden'}>${escape(checkCoverageWarning(check,config))}</p>
  <input type="hidden" name="test_mode_${check.id}" value="${custom?'custom':'default'}">
  <div class="test-editor" id="settings-${check.id}" data-test-editor="${check.id}" hidden>
  <div class="test-editor-head"><span class="eyebrow">${escape(checkGroups.find(group=>group.checks.includes(check.id))?.title || 'Check')}</span><h3 tabindex="-1" data-editor-title>${escape(guide.name)}</h3><button type="button" class="button ghost icon-button" data-close-test="${check.id}" aria-label="Close ${escape(guide.name)} settings"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="m5 5 10 10M15 5 5 15"/></svg></button></div>
  <p class="hint draft-notice" ${selected?'hidden':''}>Saved draft · select this check to run it.</p>
  ${guide.needs?`<p class="check-prerequisite"><strong>Needs:</strong> ${escape(guide.needs)}.</p>`:''}${check.id==='gpu'?'<p class="hint">Metrics are collected automatically. Add exporter addresses in Connection settings.</p>':''}
  ${check.id==='serving'?`<p class="hint">Leave request timeout, sample count or output cap blank to use the shown defaults.</p><p class="hint" data-serving-shared-settings ${config.checks.includes('first_output')?'':'hidden'}>These requests and their settings are also used by First answer.</p>`:''}
  ${check.id==='correctness'?`<p class="hint" data-correctness-builtin-settings ${ownQuestions?'hidden':''}>Leave timeout, request count, concurrency or output limit blank to use the shown defaults.</p>`:''}
  ${timeout?`<fieldset class="fields check-request-fields" data-test-settings="${check.id}" ${check.id==='correctness'?`data-correctness-builtin-settings ${ownQuestions?'hidden':''}`:''}>${timeout}</fieldset>`:''}
  ${check.id==='load'?'':questionSource}
  <div class="test-settings${requestFields.length===1&&criteriaFields.length===1?' simple-primary-settings':''}" data-test-settings="${check.id}">
  ${check.option_fields.length||check.limit_fields.length||['load','multi_user'].includes(check.id)?`<button type="button" class="text-button reset-test" data-reset-test="${check.id}" aria-label="${check.id==='load'?'Reset workload settings':'Reset to default'} for ${escape(guide.name)}" ${custom||['load','multi_user'].includes(check.id)?'':'hidden'}>${check.id==='load'?'Reset workload settings':'Reset to default'}</button>`:''}${inactiveControls}
  ${requests?`${requestFields.length>1?`<h4${check.id==='correctness'?` data-correctness-builtin-settings ${ownQuestions?'hidden':''}`:''}>Requests</h4>`:''}<fieldset class="fields check-request-fields" ${check.id==='correctness'?`data-correctness-builtin-settings ${ownQuestions?'hidden':''}`:''}>${requests}</fieldset>`:''}
  ${inherited?`<details class="check-advanced check-run-overrides"><summary>Override run defaults</summary><fieldset class="fields">${inherited}</fieldset></details>`:''}
  ${diagnostics?`<details class="check-advanced"><summary>Server verification & cleanup</summary><fieldset class="fields">${diagnostics}</fieldset></details>`:''}
  ${renderProfileEditor(check,config)}
  ${criteria?`${criteriaFields.length>1?'<h4>Pass criteria</h4>':''}<fieldset class="fields check-criteria-fields">${criteria}</fieldset>`:''}
  ${moreCriteria?`<details class="check-advanced"><summary>More pass criteria</summary><fieldset class="fields">${moreCriteria}</fieldset></details>`:''}</div>
  <div class="test-editor-footer"><button type="button" class="button small" data-done-test="${check.id}">Done</button></div></div></section>`;
}

function scaleDownSettings(config) {
  const schema=state.bootstrap.config_schema.$defs.ScaleDownConfig;
  return {...Object.fromEntries(Object.entries(schema.properties).filter(([,v])=>Object.hasOwn(v,'default')).map(([key,v])=>[key,v.default])),target:config.targets?.[0]?.name||'',...config.scale_down};
}
function configureScaleDown(config,data) {
  const defaults=scaleDownSettings({...config,scale_down:null}),settings=scaleDownSettings(config),schema=state.bootstrap.config_schema.$defs.ScaleDownConfig;
  for(const [key,property] of Object.entries(schema.properties))if(data.has(`scale_down_${key}`)){
    const value=data.get(`scale_down_${key}`);
    settings[key]=['integer','number'].includes(property.type)?(value===''?null:Number(value)):String(value).trim();
  }
  return config.scale_down||config.checks.includes('scale_down')||!sameConfig(settings,defaults)?{...config,scale_down:settings}:config;
}
function renderScaleDownEditor(config) {
  const settings=scaleDownSettings(config),schema=state.bootstrap.config_schema.$defs.ScaleDownConfig;
  const labels={target:'Endpoint',long_fixture:'Long-answer fixture ID',followup_fixture:'Follow-up fixture ID',requests_per_second:'Follow-up requests per second',concurrency:'Concurrent requests',long_cohort_size:'Long streams held open',min_baseline_samples:'Minimum baseline answers',min_overlap_samples:'Minimum overlapping answers',min_post_samples:'Minimum answers in each drain / post-exit window',baseline_timeout_seconds:'Baseline / arming timeout (seconds)',event_timeout_seconds:'Wait for removal (seconds)',grace_seconds:'Expected grace (seconds)',grace_anchor:'Grace starts at',post_seconds:'Post-removal traffic (seconds)',completion_seconds:'Final completion allowance (seconds)'};
  const primary=['target','long_fixture','followup_fixture','requests_per_second','concurrency','long_cohort_size','grace_seconds','grace_anchor'];
  const render=key=>key==='target'?selectField('scale_down_target',labels.target,(config.targets||[]).map(target=>`<option value="${escape(target.name)}" ${target.name===settings.target?'selected':''}>${escape(target.name)}</option>`).join('')):schemaField(`scale_down_${key}`,settings[key],schema.properties[key],{label:labels[key],hint:''});
  return `<p>You remove a replica externally. Giraffe only observes traffic and records your marker. Only real answer streams can arm the scenario; a marker is not backend confirmation.</p><fieldset class="fields">${primary.map(render).join('')}</fieldset><details class="check-advanced"><summary>Sample requirements and observation windows</summary><fieldset class="fields">${Object.keys(schema.properties).filter(key=>!primary.includes(key)).map(render).join('')}</fieldset></details><p class="hint">The run's response-time, stream-pause and correctness limits apply. Global request, duration and concurrency limits can leave coverage inconclusive. Fixture IDs must exist in the configured fixture pack.</p>`;
}
function renderScaleDownControl(detail) {
  const control=detail.scale_down_control;if(!control)return '';
  const local=state.scaleDownSubmission?.id===detail.id?state.scaleDownSubmission:null,ack=control.acknowledgment?.accepted===true?control.acknowledgment:local?.ack||control.acknowledgment;
  const standalone=detail.stoppable===false&&activeState(detail);
  const active=detail.stoppable!==false&&detail.state===RUN.RUNNING&&control.phase==='armed'&&!ack?.accepted;
  const message=control.phase==='finished'?'Finished. See the results below.':ack?.accepted?'Marker accepted. Remove the replica if you have not already; Giraffe is waiting for backend lifecycle evidence.':control.phase==='finalizing'?'Collecting final evidence.':control.phase==='armed'?'Armed: mark the removal, then remove the replica externally.':'Waiting for an active answer stream before arming.';
  return `<section class="panel" id="scale-down-control" data-live-key="scale-down-control"><h2>Scale-down continuity · ${escape(human(control.phase))}</h2><div class="field-label"><p>${escape(message)}</p>${infoHelp('scale_down_control_help','About scale-down marking','Only real answer streams arm this scenario. Remove the replica externally. A marker is not backend confirmation; final results require lifecycle evidence and sufficient overlap.')}</div>${standalone?'<p class="hint">This run is owned by a standalone CLI process. Mark the removal with <code>giraffe mark-scale-down &lt;run-directory&gt; --event-id &lt;unique-event-id&gt;</code>, using the active run directory and a unique event ID.</p>':''}${active?`<div class="fields">${field('scale_down_replica_marker','Intended replica incarnation (optional)',local?.marker?.replica_id||'',{})}${field('scale_down_marker_source','Operator source',local?.marker?.source||'browser',{})}</div><button type="button" class="button" data-action="mark-scale-down" ${local?.pending?'disabled':''}>${local?.pending?'Submitting…':'Mark removal'}</button>`:''}<p role="status" aria-live="polite">${ack?`${ack.accepted===true?'Accepted':'Rejected'}: ${escape(ack.reason||(ack.accepted===true?'Removal marker recorded.':'Marker was not accepted.'))}`:local?.error?escape(local.error):'No marker accepted.'}</p></section>`;
}
async function markScaleDown() {
  const detail=state.detail,control=detail?.scale_down_control,version=state.routeVersion;
  if(detail?.stoppable===false||detail?.state!==RUN.RUNNING||control?.phase!=='armed'||(state.scaleDownSubmission?.id===detail.id&&state.scaleDownSubmission.pending))return;
  const previous=state.scaleDownSubmission?.id===detail.id?state.scaleDownSubmission:null;
  const marker=previous?.retrySameMarker&&previous.marker?.nonce===control.nonce?previous.marker:{event_id:globalThis.crypto?.randomUUID?.()||`browser-${Date.now()}-${Math.random().toString(16).slice(2)}`,nonce:control.nonce,target:control.target,replica_id:$('#field-scale_down_replica_marker')?.value?.trim()||null,source:$('#field-scale_down_marker_source')?.value?.trim()||'browser',operator_at:new Date().toISOString()};
  state.scaleDownSubmission={id:detail.id,pending:true,marker};renderLive();
  try{
    const ack=await api(`/api/runs/${encodeURIComponent(detail.id)}/scale-down/event`,{method:'POST',body:JSON.stringify(marker)});
    if(state.scaleDownSubmission?.id===detail.id)state.scaleDownSubmission={id:detail.id,marker,ack};
  }catch(error){
    const retrySameMarker=error.status==null||error.status>=500||error.status===408;
    const message=retrySameMarker?`Acknowledgment unavailable: ${error.message}. Retry to check the same marker.`:`Marker rejected: ${error.message}${error.status===422?'. Correct the fields and submit again.':''}`;
    if(state.scaleDownSubmission?.id===detail.id)state.scaleDownSubmission={id:detail.id,marker,retrySameMarker,error:message};
  }
  if(state.reportRouteActive&&version===state.routeVersion&&reportRoute()?.id===detail.id&&state.detail?.id===detail.id&&state.detail.state===RUN.RUNNING)renderLive();
}

function loadFormDefaults() {return clone(state.bootstrap.load_test.defaults);}
function loadSettings(config) {return loadTestSettings(config,loadFormDefaults());}
function loadCheckbox(name,label,checked,{controls='',extra=''}={}) {
  return `<div class="form-field load-checkbox"><label for="field-${name}"><input type="checkbox" id="field-${name}" name="${name}" ${checked?'checked':''} ${controls?`aria-controls="${controls}"`:''} ${extra}>${label}</label><span class="field-error" id="field-${name}-error" hidden></span><span class="hint field-warning" id="field-${name}-warning" hidden></span></div>`;
}
function validLoadLevels(levels) {
  return Array.isArray(levels)&&levels.length>0&&levels.every((n,i)=>Number.isInteger(n)&&n>0&&(!i||n>levels[i-1]));
}
function loadDisplay(settings) {
  const {profile,schedule,workloads:w,patterns:p}=settings,mix=w.mixed.selected;
  const shortDuringLong=w.interference.mode==='short_during_long';
  const finite=n=>typeof n==='number'&&Number.isFinite(n),fmt=n=>finite(n)?String(Number(n.toFixed(2))):'—';
  const total=mix.reduce((sum,shape)=>sum+Number(w.mixed.shares[shape]),0);
  const levels=p.concurrent.levels,eligible=levels.filter(n=>Number.isInteger(n)&&n>=2),duration=schedule.duration_seconds;
  return {
    shares:w.mixed.share_mode==='equal'?`${mix.length?(100/mix.length).toFixed(1):0}% expected per selected combination; actual counts vary.`:finite(total)?`${fmt(total)}% total · must equal 100%.`:'Give each selected mix type a positive share, totaling 100%.',
    slowdown:`${fmt(w.interference.max_slowdown)}× means up to ${fmt((w.interference.max_slowdown-1)*100)}% longer. Example: if a short answer normally finishes in 2 seconds, it may take at most ${fmt(2*w.interference.max_slowdown)} seconds ${shortDuringLong?'while long answers are already streaming':'when the long request is added'}.`,
    allocation:!validLoadLevels(levels)?'Enter positive, increasing whole-number levels separated by commas.':`Uses the shared concurrency levels (${eligible.join(', ')||'none eligible'}) and ${fmt(duration)}-second duration below. ${eligible.map(n=>`At ${n} concurrent requests: ${n-1} ${shortDuringLong?'long answers, with room for one added short request':'short streams, with room for one added long request'}.`).join(' ')} Each run sends for the full duration; already sent requests keep their own request timeout. ${levels.includes(1)?'Level 1 is not applicable: two requests cannot overlap at that level. ':''}Constant, Poisson and bursts belong to the other selected workloads.`,
    coverage:finite(profile.long.output_tokens)&&finite(w.stress.min_output_percent)?`At least ${Math.ceil(profile.long.output_tokens*w.stress.min_output_percent/100)} generated tokens per long-output stress response (${fmt(w.stress.min_output_percent)}% of the ${profile.long.output_tokens}-token cap). Length coverage alone is not a pass.`:'Enter a valid long-output cap and output percentage.'
  };
}
const loadCriteriaLabels={max_first_answer_ms:'Maximum time to first answer per response (ms)',max_completion_ms:'Maximum completion time per response (ms)',max_error_percent:'Errors allowed (%)',min_correct_percent:'Correct answers required (%)',max_stream_pause_ms:'Maximum pause between streamed chunks (ms)',min_generation_tokens_per_second:'Minimum generation speed per response (tokens/sec)',min_valid_responses:'Minimum valid responses per result group'};
function loadFieldLabel(path) {
  let match;
  if(match=/^profile\.(short|medium|long)\.(input_tokens|output_tokens)$/.exec(path))return `${human(match[1])} ${match[2]==='input_tokens'?'input tokens':'output cap'}`;
  if(match=/^workloads\.(combinations|mixed)\.selected\.([a-z]+)_([a-z]+)$/.exec(path))return `${human(match[2])} → ${human(match[3])}`;
  if(match=/^workloads\.mixed\.shares\.([a-z]+)_([a-z]+)$/.exec(path))return `${human(match[1])} → ${human(match[2])} (%)`;
  if(match=/^workloads\.stress\.cases\.(.+)$/.exec(path))return loadShapeLabel(match[1]);
  if(match=/^workloads\.(.+)\.enabled$/.exec(path))return match[1]==='interference'?loadInterferenceTitle(state.config?.load_test?.workloads?.interference?.mode):loadTitles[match[1]];
  if(path.startsWith('pass_criteria.'))return loadCriteriaLabels[path.slice(14)];
  return {'workloads.mixed.share_mode':'Share of requests','workloads.interference.trigger':state.config?.load_test?.workloads?.interference?.mode==='short_during_long'?'When to send the short request':'When to send the long-input request','workloads.interference.max_slowdown':'Maximum allowed slowdown of short answers (×)','workloads.stress.min_output_percent':'Minimum generated output (% of long-output cap)',
    'patterns.concurrent.enabled':'Maintain concurrent requests','patterns.constant.enabled':'Constant arrivals','patterns.poisson.enabled':'Poisson arrivals','patterns.bursts.enabled':'Bursts','patterns.concurrent.levels':'Concurrency levels','patterns.rates':'Rates (requests/second)','patterns.poisson.seed':'Random seed','patterns.bursts.size':'Requests per burst','patterns.bursts.first_seconds':'First burst after (seconds)','patterns.bursts.gap_seconds':'Time between burst starts (seconds)','schedule.duration_seconds':'Send new requests for (seconds)','request_timeout_seconds':'Request timeout (seconds)'}[path]||human(path);
}
function selectedStandardWorkloads(workloads) {
  return (workloads.combinations.enabled?workloads.combinations.selected.length:0)+(workloads.mixed.enabled?1:0)+(workloads.stress.enabled?workloads.stress.cases.length:0);
}
function renderLoadContextNotice(config,warning) {
  const unknown=warning.kind==='context_window_unknown',fields=warning.fields||[];
  const prefix=unknown&&config.targets.length>1&&warning.target?`${escape(warning.target)} · `:'';
  return `<div class="notice${unknown?'':' warning'} setting-issue" role="status"><p>${prefix}${escape(warning.msg)}</p>${fields.length?`<div class="actions">${settingActions(fields)}</div>`:''}</div>`;
}
function renderLoadContextWarning(config,plan=currentRequestPlan()) {
  if(!config.checks.includes('load'))return '';
  const warnings=(plan?.load_warnings||[]).filter(warning=>['context_window_unknown','context_window_exceeded','context_window_conflict'].includes(warning.kind)&&!warning.blocking);
  return warnings.map(warning=>renderLoadContextNotice(config,warning)).join('')+
    config.targets.filter(target=>plan?.context_windows?.[target.name]&&!warnings.some(warning=>warning.target===target.name)).map(target=>{
      const {value,source}=plan.context_windows[target.name];
      return `<p class="hint">${config.targets.length>1?`${escape(target.name)} · `:''}Context window: ${value.toLocaleString()} tokens (${source==='configuration'?'configured':'reported by server'})</p>`;
    }).join('');
}
function loadSourceNote(config) {
  return config.request_source==='request_pack'?'':config.custom_fixtures?'Uses the configured fixture file; its answer limits and checks are preserved.':'';
}
function renderLoadEditor(config) {
  const s=loadSettings(config),w=s.workloads,p=s.patterns,live=loadDisplay(s),standard=selectedStandardWorkloads(w);
  const shortDuringLong=w.interference.mode==='short_during_long',titles={...loadTitles,interference:loadInterferenceTitle(w.interference.mode)};
  const sourceNote=loadSourceNote(config);
  const numberField=(path,label,value,options={})=>field(loadFieldName(path),label,value,{type:'number',step:'any',...options});
  const checkbox=(path,label,value,options={})=>loadCheckbox(loadFieldName(path),label,value,options);
  const gridHelp={combinations:'Each selected combination runs under every selected traffic pattern and level.',mixed:'Bursts use this same mix. Shares describe request counts, not tokens or time.'};
  const grid=kind=>`<div class="load-grid-actions"><div class="field-label"><h3>${kind==='mixed'?'Include these input → output combinations':'Input → output'}</h3>${infoHelp(`load_${kind}_grid`,kind==='mixed'?'Include these input → output combinations':'Input → output',gridHelp[kind])}</div><button type="button" class="text-button" data-action="load-select-grid" data-load-grid="${kind}">Select all / clear</button></div><div class="load-shape-grid">${loadShapes.map(shape=>{const [input,output]=shape.split('_');return checkbox(`workloads.${kind}.selected.${shape}`,`<span>${human(input)} → ${human(output)}<small data-load-tokens="${shape}">${s.profile[input].input_tokens} → ${s.profile[output].output_tokens} tokens</small></span>`,w[kind].selected.includes(shape));}).join('')}</div>`;
  const cards={
    combinations:`${grid('combinations')}`,
    mixed:`${grid('mixed')}${selectField('load_workloads_mixed_share_mode','Share of requests',`<option value="equal" ${w.mixed.share_mode==='equal'?'selected':''}>Equal shares</option><option value="custom" ${w.mixed.share_mode==='custom'?'selected':''}>Custom percentages</option>`)}<div id="load-shares" class="fields load-share-grid" ${w.mixed.share_mode==='custom'?'':'hidden'}>${loadShapes.map(shape=>`<div data-load-share-row="${shape}" ${w.mixed.selected.includes(shape)?'':'hidden'}>${numberField(`workloads.mixed.shares.${shape}`,`${human(shape.split('_')[0])} → ${human(shape.split('_')[1])} (%)`,w.mixed.shares[shape]??'')}</div>`).join('')}</div><p class="hint" id="load-share-note">${escape(live.shares)}</p>`,
    interference:`${selectField('load_workloads_interference_trigger',shortDuringLong?'When to send the short request':'When to send the long-input request',`<option value="streaming_started" ${w.interference.trigger==='streaming_started'?'selected':''}>${shortDuringLong?'After the long answers start streaming':'After the short answers start streaming'}</option><option value="after_five_chunks" ${w.interference.trigger==='after_five_chunks'?'selected':''}>${shortDuringLong?'After five streamed chunks from each long answer':'After five streamed chunks from each short answer'}</option>`,{hint:'',help:[shortDuringLong?'Background requests use Short input → Long output. Send the Short input → Short output request while those long answers are still streaming. Compare its first-answer and completion times with the same short workload alone. A short answer queued by the server until the long answer finishes still counts. Long output must exceed the Short output cap using reported token usage.':'Short requests use Short input → Short output. The added request uses Long input → Short output from the data profile. The long request is sent only while the short answers are still active. If they finish before that point, the test is inconclusive. A short answer taking longer than this relative limit fails this check. Shared response-time, error and correctness criteria still apply.',fieldDescription('load_workloads_interference_max_slowdown').help,state.bootstrap?.cap_explanations?.[settingPath('load_workloads_interference_max_slowdown')]?.help].filter(Boolean).join(' '),helpDetails:`<ol class="load-interference-steps"><li>First, measure short answers with no long request running alongside them.</li><li>${shortDuringLong?'Start long answers, wait for streaming progress, then send a short request while the long answers are still active.':'Repeat the same short workload. While the short answers are still streaming, send one long-input request.'}</li><li>Compare how long the short answers take to finish. Report any extra pauses in their output.</li></ol><p class="hint" id="load-slowdown-help" aria-live="polite">${escape(live.slowdown)}</p><p class="hint" id="load-interference-schedule">${escape(live.allocation)}</p>`})}<p class="hint">${shortDuringLong?'Inconclusive if the long answers finish before the short request is sent or long-output coverage is missing.':'Inconclusive if short answers finish before the long request is sent.'}</p><div id="load-interference-pass" ${w.interference.enabled?'':'hidden'}>${numberField('workloads.interference.max_slowdown','Maximum allowed slowdown of short answers (×)',w.interference.max_slowdown,{hideInfo:true})}</div><button type="button" class="text-button" data-action="edit-setting" data-setting-path="load_test.patterns.concurrent.levels">Edit concurrency levels and duration</button>`,
    stress:`${['long_short','short_long','long_long'].map(shape=>checkbox(`workloads.stress.cases.${shape}`,loadShapeLabel(shape),w.stress.cases.includes(shape))).join('')}<div id="load-stress-pass" ${w.stress.enabled&&w.stress.cases.some(shape=>shape.endsWith('_long'))?'':'hidden'}><span class="eyebrow">For token stress</span>${numberField('workloads.stress.min_output_percent','Minimum generated output (% of long-output cap)',w.stress.min_output_percent)}<p class="hint" id="load-output-threshold" aria-live="polite">${escape(live.coverage)}</p></div>`
  };
  const descriptions={combinations:'Test each selected size combination separately.',mixed:'Randomly mix selected sizes in the same test.',interference:shortDuringLong?'Check whether an ongoing long answer delays a new short request.':'Check whether a long question makes an ongoing short answer slower.',stress:'Check whether long inputs and generated answers were actually exercised.'};
  return `<div class="load-editor" data-load-settings><input type="hidden" name="load_rendered" value="1"><p>Choose what to send, how it arrives, and what a good response looks like.</p>
  <section class="load-section"><div class="field-label"><h3>Request timing &amp; delivery</h3>${infoHelp('load_request_timing','Request timing & delivery','For arrivals and bursts, a full client slot limit means the scheduled request is not sent. Show this as incomplete delivery; do not queue it silently or count it as an endpoint failure. Actual dispatch timing and burst spread are reported. Server queue time needs server telemetry.')}</div>${numberField('request_timeout_seconds','Request timeout (seconds)',s.request_timeout_seconds)}<p>Concurrency ceiling · Run limits <strong id="load-ceiling-label">${config.concurrency??'Not set'}</strong> <button type="button" class="text-button" data-action="edit-setting" data-setting-path="concurrency">Edit limit</button></p></section>
  <section class="load-section"><div class="field-label"><h3>Data profile</h3>${infoHelp('load_data_profile','Data profile','Load test only. Built-in examples are generated to these input token targets. Used by every selected workload below. Answers may finish before their cap; actual token lengths are reported.')}</div><table class="load-profile"><thead><tr><th></th><th>Input tokens · target</th><th>Output tokens · cap</th></tr></thead><tbody>${loadSizes.map(size=>`<tr><th scope="row">${human(size)}</th>${['input_tokens','output_tokens'].map(kind=>`<td>${numberField(`profile.${size}.${kind}`,`${human(size)} ${kind==='input_tokens'?'input tokens':'output cap'}`,s.profile[size][kind],{step:1})}</td>`).join('')}</tr>`).join('')}</tbody></table><p class="hint" data-load-source-note ${sourceNote?'':'hidden'}>${sourceNote}</p><div data-load-context-warning>${renderLoadContextWarning(config)}</div>${config.checks.includes('load')&&!config.checks.includes('correctness')?renderRequestSource(config):''}</section>
  <section class="load-section"><div class="field-label"><h3>Workloads</h3>${infoHelp('load_workloads','Workloads','Select a workload to open its settings. Selected workloads run separately; mixed traffic combines request sizes within its own test.')}</div><div class="load-types">${Object.entries(titles).map(([kind,title])=>{const open=state.loadPanels[kind]??w[kind].enabled;return `<section class="load-type${w[kind].enabled?' is-selected':''}" data-load-type="${kind}"><div class="load-type-heading">${checkbox(`workloads.${kind}.enabled`,`<span><strong>${title}</strong><small>${descriptions[kind]}</small></span>`,w[kind].enabled,{controls:`load-panel-${kind}`,extra:`data-load-enable="${kind}"`})}${kind==='stress'?infoHelp('load_stress_cases',title,'Each selection is a separate test using the traffic patterns below. Stress prompts ask for extended output; set minimum length coverage below.'):''}<button type="button" class="button ghost load-collapse" data-load-collapse="${kind}" aria-expanded="${open}" aria-controls="load-panel-${kind}" aria-label="${open?'Collapse':'Expand'} ${title} settings">${open?'⌃':'⌄'}</button></div><div class="load-type-panel" id="load-panel-${kind}" ${open?'':'hidden'}>${cards[kind]}</div></section>`;}).join('')}</div></section>
  <section class="load-section" id="load-traffic" ${standard||w.interference.enabled?'':'hidden'}><div class="field-label"><h3>Traffic patterns</h3>${infoHelp('load_traffic_patterns','Traffic patterns','Each selected pattern runs separately for combinations, mixed traffic and token stress.')}</div><span class="eyebrow">Choose one or more</span>${[['concurrent','Maintain concurrent requests','Replace each finished request to maintain the chosen level.'],['constant','Constant arrivals','New requests at evenly spaced intervals.'],['poisson','Poisson arrivals','Random intervals around the chosen average rate.']].map(([kind,title,description])=>checkbox(`patterns.${kind}.enabled`,`<span><strong>${title}</strong><small>${description}</small></span>`,p[kind].enabled)).join('')}<div id="load-arrival-fields" ${standard&&(p.constant.enabled||p.poisson.enabled)?'':'hidden'}>${field('load_patterns_rates','Rates (requests/second)',p.rates.join(', '))}<div id="load-seed-field" ${p.poisson.enabled?'':'hidden'}>${numberField('patterns.poisson.seed','Random seed',p.poisson.seed,{step:1})}</div></div>${checkbox('patterns.bursts.enabled','<span><strong>Bursts</strong><small>Send groups of requests on their own or alongside Constant / Poisson arrivals.</small></span>',p.bursts.enabled)}<div id="load-burst-fields" ${standard&&p.bursts.enabled?'':'hidden'}><div class="field-label"><h3>Burst schedule</h3>${infoHelp('load_burst_schedule','Burst schedule','Runs alone when neither Constant nor Poisson is selected. Otherwise, adds bursts to each selected arrival pattern. New bursts do not wait for earlier requests to finish. The concurrency ceiling still applies.')}</div><div class="fields">${numberField('patterns.bursts.size','Requests per burst',p.bursts.size,{step:1})}${numberField('patterns.bursts.first_seconds','First burst after (seconds)',p.bursts.first_seconds)}${numberField('patterns.bursts.gap_seconds','Time between burst starts (seconds)',p.bursts.gap_seconds)}</div><p id="load-burst-preview" class="hint">${escape(currentRequestPlan()?.load_test?.burst_previews?.[0]?.text||'Updating burst preview…')}</p></div><div id="load-concurrent-fields" ${p.concurrent.enabled||w.interference.enabled?'':'hidden'}>${field('load_patterns_concurrent_levels','Concurrency levels',p.concurrent.levels.join(', '),{hint:runLimitHint('load_patterns_concurrent_levels',config)})}</div><div class="fields">${numberField('schedule.duration_seconds','Send new requests for (seconds)',s.schedule.duration_seconds,{step:1,hint:'',help:'Send new requests for this duration per workload, pattern and level. Requests already sent may finish within their request timeout. A run limit can stop traffic sooner. Minimum valid responses is an evidence requirement, not a stopping count. If fewer than the required valid responses can start in this time, Giraffe keeps sending until they have started, within Maximum duration. Mixed traffic isn’t extended.'})}</div></section>
  <details class="load-section load-pass-criteria"><summary>Pass criteria <span class="dim">Shared across this check</span></summary><div class="field-label"><h3>Pass criteria</h3>${infoHelp('load_pass_criteria','Pass criteria','Applied per response where measurable. Leave timing or speed limits blank to measure without that threshold. A result group is a request type at one traffic pattern and level. Mixed traffic reports each selected combination separately too. Too few valid responses means inconclusive. For scheduled arrivals, timing starts at planned arrival, including dispatch delay. Maintained-concurrency timing starts at dispatch. Correctness requires scorable answers; missing judgments stay unknown. Incomplete traffic delivery, missing timing evidence or missing required length coverage cannot establish a capacity pass.')}</div><p class="hint">Leave timing or speed limits blank to measure only.</p><div class="fields">${Object.entries(loadCriteriaLabels).map(([key,label])=>numberField('pass_criteria.'+key,label,s.pass_criteria[key],{step:key==='min_valid_responses'?1:'any',placeholder:['max_error_percent','min_correct_percent','min_valid_responses'].includes(key)?'':'Measure only'})).join('')}</div></details></div>`;
}
function setLoadPanel(type,open) {
  state.loadPanels ||= {};state.loadPanels[type]=open;
  const panel=$(`#load-panel-${type}`),button=$(`[data-load-collapse="${type}"]`);
  if(panel)panel.hidden=!open;
  if(button){const title=type==='interference'?loadInterferenceTitle(state.config?.load_test?.workloads?.interference?.mode):loadTitles[type];button.setAttribute('aria-expanded',String(open));button.setAttribute('aria-label',`${open?'Collapse':'Expand'} ${title} settings`);button.textContent=open?'⌃':'⌄';}
}
function selectLoadShapes(kind) {
  const form=$('#new-run-form'),on=loadShapes.some(shape=>!form?.elements[`load_workloads_${kind}_selected_${shape}`]?.checked);
  for(const shape of loadShapes){const input=form?.elements[`load_workloads_${kind}_selected_${shape}`];if(input)input.checked=on;}
  configChanged();updateBounds();
}
function syncLoadDisplay(config) {
  const settings=loadSettings(config),w=settings.workloads,p=settings.patterns,live=loadDisplay(settings);
  const levels=$('#new-run-form')?.elements?.load_patterns_concurrent_levels;if(levels?.dataset.inherited==='true')levels.value=p.concurrent.levels.join(', ');
  for(const [id,text] of Object.entries({'load-share-note':live.shares,'load-output-threshold':live.coverage,'load-slowdown-help':live.slowdown,'load-interference-schedule':live.allocation,'load-ceiling-label':config.concurrency??'Not set','load-burst-preview':currentRequestPlan()?.load_test?.burst_previews?.[0]?.text||'Updating burst preview…'})){
    const node=$(`#${id}`);if(node&&node.textContent!==String(text))node.textContent=text;
  }
  const show=(id,on)=>{const node=$('#'+id);if(node)node.hidden=!on;};
  const standard=selectedStandardWorkloads(w);show('load-traffic',standard||w.interference.enabled);
  show('load-interference-pass',w.interference.enabled);show('load-shares',w.mixed.share_mode==='custom');show('load-arrival-fields',standard&&(p.constant.enabled||p.poisson.enabled));show('load-seed-field',p.poisson.enabled);show('load-burst-fields',standard&&p.bursts.enabled);show('load-concurrent-fields',p.concurrent.enabled||w.interference.enabled);show('load-stress-pass',w.stress.enabled&&w.stress.cases.some(shape=>shape.endsWith('_long')));
  for(const node of $$('[data-load-share-row]'))node.hidden=!w.mixed.selected.includes(node.dataset.loadShareRow);
  for(const type of Object.keys(loadTitles))$(`[data-load-type="${type}"]`)?.classList?.toggle('is-selected',w[type].enabled);
  for(const node of $$('[data-load-tokens]')){const [input,output]=node.dataset.loadTokens.split('_');node.textContent=`${settings.profile[input].input_tokens} → ${settings.profile[output].output_tokens} tokens`;}
  const source=$('[data-load-source-note]');if(source){const note=loadSourceNote(config);source.textContent=note;source.hidden=!note;}
  const context=$('[data-load-context-warning]');if(context){const html=renderLoadContextWarning(config);if(context.innerHTML!==html)patchHTML(context,html);}
}
function renderLoadPlan(config,plan=null) {
  if(!config?.checks?.includes('load'))return '';
  const s=loadSettings(config),value=plan?.load_test;
  const allowanceEstimate=value?.upper_allowance_kind==='estimate';
  const allowanceHelp=infoHelp('load_upper_allowance',allowanceEstimate?'Estimated duration':'Upper allowance',allowanceEstimate
    ?'Configured sending time, extra sending time predicted from recent response times, and request deadlines. If responses are slower than recent runs, sending continues longer, up to one request timeout per remaining round and within Maximum duration.'
    :'Configured sending time plus request deadlines. If fewer than the required valid responses start in a window, sending continues until they have, up to one request timeout per remaining round and within Maximum duration.');
  const settings=(settings=>{
    const p=settings.patterns,profile=settings.profile,interference=settings.workloads.interference;
    const interferenceTitle=interference.enabled&&interference.mode==='short_during_long'?loadInterferenceTitle(interference.mode):'';
    return `<div class="load-plan-profile">${interferenceTitle?`<p><strong>${escape(interferenceTitle)}</strong></p>`:''}<p><strong>Input target → output cap:</strong> ${loadSizes.map(size=>`${human(size)} ${number(profile[size].input_tokens)} → ${number(profile[size].output_tokens)} tokens`).map(escape).join(' · ')}</p><p>${[p.concurrent.enabled?`Maintained concurrency: ${p.concurrent.levels.join(', ')} requests`:null,p.constant.enabled||p.poisson.enabled?`${[p.constant.enabled?'Constant':null,p.poisson.enabled?'Poisson':null].filter(Boolean).join(' / ')} rates: ${p.rates.join(', ')} requests/second`:null,p.bursts.enabled?`${p.bursts.size} requests per burst`:null,`${settings.schedule.duration_seconds} seconds sending per test`].filter(Boolean).map(escape).join(' · ')}</p></div>`;
  })(s);
  return `<section class="configured-load-plan" aria-label="Load test details">${settings}${value?`<dl class="load-plan-numbers"><div><dt>Scheduled load tests</dt><dd>${number(value.scheduled_tests)}${value.comparison_checks?' + '+number(value.comparison_checks)+' short-answer checks':''}</dd></div><div><dt>Sending / maintained-load time</dt><dd>${loadElapsed(value.configured_load_seconds)}</dd></div><div><dt>${escape(value.upper_allowance_label||'Upper allowance including request deadlines')}${allowanceHelp}</dt><dd>${loadElapsed(value.time_with_allowances_seconds)}</dd></div><div><dt>Scheduled requests per endpoint</dt><dd>${escape(loadPlanRequestCount(value))}</dd></div></dl>${value.unknown_requests?'<p class="hint">Additional requests start as earlier requests finish; their count is unknown.</p>':''}<h4>Execution order</h4><ol class="load-plan-breakdown">${(value.execution_summary||value.execution_order).map(text=>`<li>${escape(text)}</li>`).join('')}</ol>${(value.execution_order_notes||[]).map(note=>`<p class="hint load-execution-note">${escape(note)}</p>`).join('')}<details data-plan-check="load-order"><summary>Each scheduled load test</summary><ol>${value.execution_order.map(text=>`<li>${escape(text)}</li>`).join('')}</ol></details><p class="hint">${escape(value.note)}</p>`:'<p class="hint">Waiting for the current load plan…</p>'}</section>`;
}

function renderLiveLoadResults(detail) {
  const live=activeState(detail),interferenceMode=detail.config?.load_test?.workloads?.interference?.mode;
  const targets=new Map();
  for(const row of detail.live_conditions || []){
    if(row.condition?.check && row.condition.check!=='load')continue;
    const point=row.load_point_result?.id?row.load_point_result:null;
    const summary=row.load_workload_summary;
    const planned=live?loadPointIdentity(row.condition?.id||row.condition_id||''):null;
    const type=point?.type||summary?.id||planned?.type;
    if(!type)continue;

    if(!targets.has(row.target))targets.set(row.target,{points:new Map(),workloads:new Map(),plans:new Map()});
    const result=targets.get(row.target);
    if(point)result.points.set(point.id,point);
    if(summary)result.workloads.set(summary.id,summary);
    if(live){
      const started=point||row.started||row.status==='running'||row.lifecycle_status==='running';
      if(started||!result.plans.has(type)){
        result.plans.set(type,{id:type,interference_mode:interferenceMode,status:started?'running':'waiting'});
      }
    }
  }
  return [...targets].map(([target,{points,workloads,plans}])=>{
    const metrics={points:[...points.values()],workloads:[...workloads.values()]};
    const results=renderLoadTestResults(metrics,{plans:[...plans.values()],target});
    return `<section class="panel" data-live-key="load:${escape(target)}"><h2>Load test results · ${escape(target)}</h2>${results}</section>`;
  }).join('');
}

function gatewayAccessCaseLines(cases) {
  return typeof cases==='string'?cases:(cases||[]).map(row=>`${row.name} ${row.identity} ${row.expected}`).join('\n');
}
function omitInactiveGatewayAccess(config,draft) {
  if(config.checks?.includes('gateway_access')||config.gateway_access==null)return config;
  draft.settings ??= {...config.gateway_access,cases:gatewayAccessCaseLines(config.gateway_access.cases)};
  return {...config,gateway_access:null};
}
function renderGatewayAccessEditor(config) {
  const draft=state.gatewayAccessDraft || {};
  const s={profile:'unknown',cases:[],request_timeout_seconds:10,max_output_tokens:16,...config.gateway_access,...draft.settings};
  const cases=gatewayAccessCaseLines(s.cases);
  const identityText=(target,index)=>draft.identities?.[index] ?? (typeof target.test_identities==='string'?target.test_identities:JSON.stringify(target.test_identities||{},null,2));
  return `<div data-gateway-access-settings><input type="hidden" name="gateway_access_rendered" value="1"><p>Uses each configured endpoint and model. Supply both an allowed and a denied case; only these declared cases are verified.</p><div class="fields">${field('gateway_access_request_timeout_seconds','Timeout per case (seconds)',s.request_timeout_seconds,{type:'number',step:'any',required:true})}${field('gateway_access_max_output_tokens','Output cap per case (tokens)',s.max_output_tokens,{type:'number',step:1,required:true})}</div>${selectField('gateway_access_profile','Gateway profile',[...new Set(['unknown','litellm',s.profile])].map(value=>`<option value="${escape(value)}" ${s.profile===value?'selected':''}>${escape(value==='litellm'?'LiteLLM':value==='unknown'?'Not configured':value+' (unsupported)')}</option>`).join(''))}${field('gateway_access_auth_header','LiteLLM custom key header (optional)',s.auth_header??'',{hint:'Use the header name configured on LiteLLM. Leave blank for the default key headers.'})}${textField('gateway_access_cases','Declared cases',cases,{hint:'One line: case name, identity alias, allow or deny. Example: valid allowed allow. Maximum 16 cases.'})}${config.targets.map((target,index)=>textField('gateway_access_identities_'+index,'Environment references · '+target.name,identityText(target,index),{hint:'Existing test identities only. Example: {"allowed":{"api_key_env":"ALLOW_KEY"},"denied":{"api_key_env":"DENY_KEY"}}. Optional headers_env maps header names to environment variable names. Never paste key values. An empty identity object explicitly sends no authentication.'})).join('')}<p class="hint">No keys or permissions are changed. Network failures and unsupported gateway responses cannot confirm a denial. These fixtures do not certify tenant isolation.</p></div>`;
}
function renderGatewayPolicyEditor(config) {
  const s=gatewayPolicySettings(config),numberField=(name,label,required=true)=>field('gateway_policy_'+name,label,s[name],{type:'number',step:'any',required});
  const modes=[['key_rpm','Per-key RPM quota'],['priority_rpm','Dynamic RPM priority reservation']];
  if(!modes.some(([value])=>value===s.capability))modes.push([s.capability,'Saved unsupported capability']);
  return `<div data-gateway-policy-settings><input type="hidden" name="gateway_policy_rendered" value="1"><h4>Declared gateway policy</h4><p class="hint">Use existing test identities configured on the endpoint. <button type="button" class="text-button" data-config-tab="json">Edit identity environment references in configuration JSON</button>. Environment references stay local. Giraffe never changes keys, quotas or priorities.</p><div class="fields">${field('gateway_policy_gateway','Gateway',s.gateway,{required:true})}${field('gateway_policy_auth_header','Gateway authentication header',s.auth_header,{required:true,hint:'Must match the gateway header that carries the test key; credential values remain in environment references.'})}${selectField('gateway_policy_capability','Capability',modes.map(([value,label])=>`<option value="${escape(value)}" ${s.capability===value?'selected':''}>${label}</option>`).join(''))}${field('gateway_policy_gateway_version','Gateway version',s.gateway_version||'')}${field('gateway_policy_affected_identity','Affected identity',s.affected_identity,{required:true})}</div><label class="field"><span>Identity, request cap, declared RPM, priority tier</span><textarea name="gateway_policy_users" rows="4">${escape(s.users.map(u=>[u.identity,u.requests,u.rpm,u.priority||''].join(', ')).join('\n'))}</textarea><small class="hint">One identity per line. RPM means the key quota or reserved priority share. Use 2–8 identities; tiers are needed for priority checks.</small></label><div class="fields">${numberField('duration_seconds','Traffic duration (seconds)')}${numberField('interval_seconds','Pause after each request (seconds)')}${numberField('max_output_tokens','Output token cap')}${selectField('gateway_policy_window_state','Policy window',`<option value="unknown" ${s.window_state==='unknown'?'selected':''}>Unknown — report observations only</option><option value="isolated_fresh" ${s.window_state==='isolated_fresh'?'selected':''}>Operator confirms isolated fresh window</option><option value="isolated_fresh_single_counter" ${s.window_state==='isolated_fresh_single_counter'?'selected':''}>Operator confirms fresh window and one authoritative counter</option>`)}</div><p class="hint">A policy verdict requires one authoritative limiter counter throughout the fresh window. Confirm this only when probes reach one worker or all serving workers use the same verified backing store without local fallback or reset.</p><h4>Dynamic priority reservation</h4><p class="hint">Requires LiteLLM Enterprise dynamic rate limiter v3. A nonzero saturation cache leaves enforcement unverified. Priority is assessed from admission evidence and comparable actual work, never response speed.</p><div class="fields">${numberField('model_rpm','Model RPM',false)}${numberField('saturation_threshold','Saturation threshold (0–1)',false)}${numberField('saturation_cache_seconds','Saturation cache (seconds)',false)}${selectField('gateway_policy_named_reservations_confirmed','Named reservations',`<option value="false" ${s.named_reservations_confirmed?'':'selected'}>Unconfirmed</option><option value="true" ${s.named_reservations_confirmed?'selected':''}>Operator confirms distinct configured named reservations</option>`)}</div></div>`;
}


function renderMultiUserEditor(config) {
  const s=multiUserSettings(config,state.bootstrap.multi_user.defaults);
  const numeric=(name,label,value,extra={})=>field('multi_user_'+name,label,value,{type:'number',step:'any',required:true,...extra});
  const criteria=[['max_first_answer_ms','First answer limit per request (ms)'],['max_completion_ms','Completion limit per request (ms)'],['max_error_percent','Errors allowed per user (%)'],['min_output_tokens_per_second','Minimum shared-window output per user (tokens/s)']];
  return `<div data-multi-user-settings><input type="hidden" name="multi_user_rendered" value="1"><h4>Persistent users</h4><p class="hint">Repeated work runs sequentially for each user, with pauses. Scheduled arrivals and bursts may overlap independent requests from the same user. User count is separate from the shared request limit. All users use the configured endpoint credentials.</p><div class="fields">${field('multi_user_levels','User population levels',s.levels.join(', '),{required:true,hint:'Distinct whole numbers from 1 to 32, separated by commas. Each level runs separately.'})}${numeric('duration_seconds','Measurement duration per window (seconds)',s.duration_seconds)}${numeric('warmup_seconds','Warmup per window (seconds)',s.warmup_seconds)}${numeric('seed','Assignment seed',s.seed,{step:1})}</div><p class="hint">${escape(config.concurrency==null?'Shared request ceiling is not set.':`${config.concurrency} shared request slots across the run.`)} Users waiting or pausing hold no request slot. <button type="button" class="text-button" data-action="edit-setting" data-setting-path="concurrency">Edit shared request limit</button></p>${renderMultiUserScenarioEditor(s)}${renderMultiUserConversationEditor(s)}<h4>Independent request profiles</h4><p class="hint">Used when independent requests are selected. Each user keeps one seeded profile across levels. Output sizes are caps; actual token counts and early completion are reported.</p><fieldset class="fields"><legend>Assign users to these input → output sizes</legend>${loadShapes.map(shape=>`<label class="test-selection"><input type="checkbox" name="multi_user_shape_${shape}" ${s.shapes.includes(shape)?'checked':''}><span>${escape(loadShapeLabel(shape))}</span></label>`).join('')}</fieldset><div class="fields">${loadSizes.map(size=>numeric(`profile_${size}_input_tokens`,`${human(size)} input tokens`,s.profile[size].input_tokens,{step:1})+numeric(`profile_${size}_output_tokens`,`${human(size)} output cap`,s.profile[size].output_tokens,{step:1})).join('')}</div><h4>Pause between requests or conversations</h4><div class="fields">${field('multi_user_think_time_values','Pause values (seconds)',s.think_time_seconds.values.join(', '),{required:true,hint:'Use one value for a fixed pause, or several values from 0 to 60 for seeded sampling.'})}${field('multi_user_think_time_weights','Pause weights (optional)',s.think_time_seconds.weights?.join(', ')||'',{hint:'One positive weight per value; blank gives each value equal weight.'})}</div><h4>Per-user pass criteria</h4><p class="hint">Blank limits measure only. Every user must meet each selected criterion. Response limits include local slot waiting; errors and drain-time failures stay visible.</p><div class="fields">${criteria.map(([name,label])=>numeric('criteria_'+name,label,s.pass_criteria[name],{required:false,placeholder:'Measure only'})).join('')}${numeric('criteria_min_samples','Minimum valid responses per user',s.pass_criteria.min_samples,{step:1})}</div><p class="hint">Throughput counts completed valid output inside the common measurement window. Warmup, late output and interrupted coverage are reported separately. Fairness measures observed delivery, not the cause of a server scheduling difference.</p><h4>Observed delivery fairness</h4><div class="fields">${numeric('criteria_max_throughput_ratio','Maximum median / worst throughput ratio',s.pass_criteria.max_throughput_ratio,{required:false,placeholder:'Measure only'})}${numeric('fairness_tolerance_percent','Comparable token length and exposure tolerance (%)',s.fairness_tolerance_percent)}</div><p class="hint">Fairness requires comparable work, pauses and active exposure, enough samples and qualified streaming overlap for every user. Missing usage, early EOS, unequal plans and unserved users cannot pass.</p></div>`;
}

function renderMultiUserScenarioChoices(settings) {
  const neighbors=settings.noisy_neighbors,cancellation=settings.cancellation;
  const input=(name,label,value,options={})=>field('multi_user_'+name,label,value,options);
  const options=(prefix,items,selected)=>items.map(([value,label])=>`<label class="test-selection"><input type="checkbox" name="multi_user_${prefix}_${value}" ${selected.includes(value)?'checked':''}><span>${escape(label)}</span></label>`).join('');
  return `<h4>Scenarios</h4><input type="hidden" name="multi_user_scenarios_rendered" value="1"><fieldset class="fields"><legend>Choose user scenarios</legend>${options('scenario',[['repeated_requests','Repeated user work'],['noisy_neighbors','Noisy neighbors'],['cancellation','Cancel one user while peers continue'],['arrivals','Newcomers and user bursts'],['recovery','Sustained traffic and recovery']],settings.scenarios)}</fieldset><p class="hint">Noisy neighbors and cancellation use independent requests and require at least two users at every level. Each selected comparison runs its own common window.</p><details class="setup-disclosure"><summary>Noisy-neighbor settings</summary><p class="hint">Short users replay their own logical work in short-only control and heavy-user windows. Actual work and overlap must qualify before a comparison can pass.</p><div class="fields">${input('noisy_neighbors_heavy_user_ids','Heavy user IDs (optional)',neighbors.heavy_user_ids?.join(', ')||'',{hint:'Comma-separated IDs such as user-01, user-02. Blank selects the count below.'})}${input('noisy_neighbors_heavy_user_count','Heavy user count',neighbors.heavy_user_count,{type:'number',step:1})}${input('noisy_neighbors_max_slowdown','Maximum short-user slowdown (optional)',neighbors.max_slowdown,{type:'number',step:'any',placeholder:'Measure only'})}</div><input type="hidden" name="multi_user_noisy_neighbors_profiles_rendered" value="1"><fieldset class="fields"><legend>Heavy profiles (each runs separately)</legend>${options('noisy_neighbors_profile',[['long_short','Long input → short output'],['short_long','Short input → long output'],['long_long','Long input → long output']],neighbors.heavy_profiles)}</fieldset><input type="hidden" name="multi_user_noisy_neighbors_triggers_rendered" value="1"><fieldset class="fields"><legend>Heavy-request timing (each runs separately)</legend>${options('noisy_neighbors_trigger',[['before_output','Before short-user output'],['during_stream','During short-user streaming']],neighbors.triggers)}</fieldset></details><details class="setup-disclosure"><summary>Selected cancellation settings</summary><div class="fields">${input('cancellation_user_id','User to cancel',cancellation.user_id,{required:true})}${input('cancellation_cancel_after_chunks','Cancel after output chunks',cancellation.cancel_after_chunks,{type:'number',step:1})}</div><p class="hint">Cancel one long response, keep peers running, then send another request for that same user. Cancellation, continued peer output and follow-up are qualified separately. Follow-up does not establish backend compute or memory release.</p></details>`;
}

function renderMultiUserScenarioEditor(settings) {
  const arrivals=settings.arrivals,recovery=settings.recovery;
  const input=(name,label,value,options={})=>field('multi_user_'+name,label,value,options);
  return renderMultiUserScenarioChoices(settings)+`<details class="setup-disclosure"><summary>Newcomers and burst settings</summary><p class="hint">Independent requests follow a finite schedule. Each user keeps its identity. Busy client slots drop offers immediately; this is not measured server queue time.</p><div class="fields">${input('arrivals_requests_per_second','Scheduled requests per second per user',arrivals.requests_per_second,{type:'number',step:'any'})}${input('arrivals_activations','Newcomer activation times',Object.entries(arrivals.activations||{}).map(([id,at])=>id+'@'+at).join(', '),{hint:'Comma-separated user@seconds, for example user-02@5. Other users start at zero.'})}${input('arrivals_bursts','Selected-user bursts',(arrivals.bursts||[]).map(b=>[b.user_id,b.at_seconds,b.requests,b.spacing_seconds].join('@')).join(', '),{hint:'Comma-separated user@seconds@requests@spacing, for example user-01@8@5@0. Zero spacing permits overlapping requests.'})}</div></details><details class="setup-disclosure"><summary>Sustained traffic and recovery settings</summary><p class="hint">The same users and profiles run at the lighter rate for control, the sustained rate, then the lighter rate again. Actual work, samples, timing and peer overlap must qualify each user’s comparison.</p><div class="fields">${[['control_seconds','Control duration (seconds)'],['sustained_seconds','Sustained duration (seconds)'],['lighter_seconds','Lighter duration (seconds)'],['sustained_requests_per_second','Sustained requests per second per user'],['lighter_requests_per_second','Lighter requests per second per user'],['max_slowdown','Maximum recovery slowdown (optional)']].map(([key,label])=>input('recovery_'+key,label,recovery[key],{type:'number',step:'any',required:key!=='max_slowdown',placeholder:key==='max_slowdown'?'Measure only':''})).join('')}</div></details>`;
}


function renderUserRecallTurns(prefix,turns) {
  const bounds=state.bootstrap.limits['multi_user.conversations.turns'];
  return `<h5>Recall prompts</h5>
  <input type="hidden" name="${prefix}original_turns" value="${escape(JSON.stringify(turns))}">
  <input type="hidden" name="${prefix}turn_count" value="${turns.length}">
  ${turns.map((turn,index)=>textField(prefix+'turn_'+index,`Turn ${index+1}`,turn,{rows:3,maxLength:bounds.items.maxLength})).join('')}
  <div class="actions"><button type="button" class="text-button" data-action="user-add-recall-turn" ${turns.length>=bounds.maxItems?'disabled':''}>Add turn</button>
  <button type="button" class="text-button" data-action="user-remove-recall-turn" ${turns.length<=bounds.minItems?'disabled':''}>Remove last turn</button></div>`;
}

function renderMultiUserConversationEditor(settings) {
  const defaults=state.bootstrap.session_workloads,conversation={...defaults.defaults,...settings.conversations};
  const profile=settings.conversations?.profile||'requests',saved=conversation.workloads||[];
  const tasks=[...saved,...defaults.presets.filter(item=>!saved.some(row=>row.name===item.name))];
  const prefix='multi_user_conversation_';
  const input=(name,label,value,options={})=>field(prefix+name,label,value,options);
  return `<h4>User work</h4>${selectField(prefix+'profile','What each user repeats',[['requests','Independent requests'],['correctness','Name-recall conversations'],['performance','Live task conversations']].map(([value,label])=>`<option value="${value}" ${profile===value?'selected':''}>${label}</option>`).join(''))}<div data-user-conversations ${profile==='requests'?'hidden':''}><p class="hint">A completed or failed conversation ends its own history. The same user starts a fresh conversation after the pause below. Global run limits still apply.</p><div data-user-recall ${profile==='performance'?'hidden':''}>${selectField(prefix+'modes','Conversation history',[['fixed','Prewritten replies'],['live','Replies from this run'],['fixed,live','Alternate (fixed first)'],['live,fixed','Alternate (live first)']].map(([value,label])=>`<option value="${value}" ${conversation.modes.join(',')===value?'selected':''}>${label}</option>`).join(''))}${renderUserRecallTurns(prefix,conversation.turns)}</div><div class="fields">${input('max_tokens','Output cap per turn',conversation.max_tokens,{type:'number',step:1})}${input('delay_seconds','Pause between turns (seconds)',conversation.delay_seconds,{type:'number',step:'any'})}</div><div data-user-tasks ${profile==='performance'?'':'hidden'}><h5>Conversation tasks</h5><p class="hint">Weights assign each persistent user a task. Responses are unscored; this measures performance.</p><input type="hidden" name="${prefix}task_count" value="${tasks.length}">${tasks.map((task,index)=>`<details class="setup-disclosure"><summary>${escape(task.name)}</summary><label><input type="checkbox" name="${prefix}task_${index}_enabled" ${saved.some(row=>row.name===task.name)||(profile!=='performance'&&!saved.length)?'checked':''}> Include task</label><div class="fields">${input(`task_${index}_name`,'Task name',task.name)}${input(`task_${index}_weight`,'Task assignment weight',task.weight,{type:'number',step:'any'})}${input(`task_${index}_cap`,'Task output cap (optional)',task.max_tokens,{type:'number',step:1})}</div><input type="hidden" name="${prefix}task_${index}_original_turns" value="${escape(JSON.stringify(task.turns))}"><input type="hidden" name="${prefix}task_${index}_turn_count" value="${task.turns.length}">${task.turns.map((turn,j)=>textField(prefix+`task_${index}_turn_${j}`,`Turn ${j+1}`,turn)).join('')}<div class="actions"><button type="button" class="text-button" data-action="user-add-turn" data-task-index="${index}">Add turn</button><button type="button" class="text-button" data-action="user-remove-turn" data-task-index="${index}">Remove last turn</button><button type="button" class="text-button" data-action="user-remove-task" data-task-index="${index}">Remove task</button></div></details>`).join('')}<button type="button" class="text-button" data-action="user-add-task">Add custom task</button></div><details class="setup-disclosure"><summary>Sample pauses, lengths and turn counts</summary><p class="hint">Comma-separated values and optional matching weights. Length and turn-count sampling applies to live tasks. Inputs are prepared before traffic. Unequal sampled work cannot pass fairness.</p>${input('sampling_seed','Conversation sampling seed',conversation.sampling?.seed??settings.seed,{type:'number',step:1})}${[['think_time_seconds','Pause values (seconds)'],['input_tokens','New user message lengths (tokens)'],['output_tokens','Output cap values (tokens)'],['turn_count','Turns per conversation']].map(([key,label])=>`<div class="fields">${input('sample_'+key,label,conversation.sampling?.[key]?.values?.join(', ')||'')}${input('weights_'+key,'Weights (optional)',conversation.sampling?.[key]?.weights?.join(', ')||'')}</div>`).join('')}</details></div>`;
}

function editUserRecall(action) {
  captureFormDraft();
  const conversation=state.config.multi_user?.conversations;
  if(conversation?.profile!=='correctness')return;
  const turns=conversation.turns,bounds=state.bootstrap.limits['multi_user.conversations.turns'];
  if(action==='user-add-recall-turn'&&turns.length<bounds.maxItems){
    turns.push(state.bootstrap.session_workloads.defaults.turns.at(-1));
  }
  else if(action==='user-remove-recall-turn'&&turns.length>bounds.minItems)turns.pop();
  else return;
  configChanged();resetJsonDraft();renderNew();
  $(`#field-multi_user_conversation_turn_${turns.length-1}`)?.focus({preventScroll:true});
}

function editUserConversation(action,index) {
  const form=$('#new-run-form');
  captureFormDraft();
  const tasks=state.config.multi_user?.conversations?.workloads;
  if(!tasks)return;
  const defaults=state.bootstrap.editor_defaults.multi_user;
  if(action==='user-add-task'){
    let suffix=1;while(tasks.some(item=>item.name===`custom-${suffix}`))suffix++;
    tasks.push({name:`custom-${suffix}`,weight:1,max_tokens:null,turns:[defaults.first_turn,defaults.follow_up]});
  }else{
    // The draft contains only checked rows, in form order.
    const checked=row=>form.elements[`multi_user_conversation_task_${row}_enabled`]?.checked;
    let position=0;
    for(let row=0;row<index;row++)if(checked(row))position++;
    const task=checked(index)?tasks[position]:null;
    if(!task){toast('Select this task before editing it.');return;}
    if(action==='user-add-turn'&&task.turns.length<state.bootstrap.limits['sessions.workloads[].turns'].maxItems)task.turns.push(defaults.follow_up);
    if(action==='user-remove-turn'&&task.turns.length>2)task.turns.pop();
    if(action==='user-remove-task')tasks.splice(position,1);
  }
  configChanged();resetJsonDraft();renderNew();
}



function sessionProfileDescription(profile) {
  return profile==='performance'
    ? 'Measure conversation performance using the model’s actual replies as history, without scoring answer quality.'
    : 'Giraffe assigns a unique name, adds it to the first message, and checks that every reply repeats it exactly.';
}
function sessionHistoryDescription(modes) {
  if(modes.includes(','))return 'Test each conversation twice: once with prewritten replies and once with the model’s actual replies.';
  return modes==='live'
    ? 'Keep the model’s actual replies in the conversation to test it like a normal chat.'
    : 'Use prewritten earlier replies to test each answer against a controlled conversation.';
}
function renderSessionEditor(config) {
  const defaults=state.bootstrap.session_workloads,settings={...defaults.defaults,...profileDefaults('sessions',config),...config.sessions};
  const mixed=settings.profile==='performance',saved=settings.workloads || [],dynamic=Boolean(settings.sampling?.think_time_seconds);
  const workloads=[...saved,...defaults.presets.filter(item=>!saved.some(row=>row.name===item.name))];
  const history=settings.modes.join(','),historyOptions=[['fixed','Prewritten replies'],['live','Replies from this run'],['fixed,live','Test both']];
  if(!historyOptions.some(([value])=>value===history))historyOptions.push([history,'Saved selection']);
  const schema=state.bootstrap.config_schema.$defs.Sessions;
  return `<div data-session-settings><h4>Conversation</h4>${selectField('sessions_profile','Conversation test',`<option value="correctness" ${mixed?'':'selected'}>Exact-repeat correctness</option><option value="performance" ${mixed?'selected':''}>Mixed workload performance</option>`,{hint:'',help:'Mixed performance runs use actual replies as conversation history. Concurrent users share Simultaneous limit with other target requests. Answer quality is not scored.'})}
  <p class="hint" data-session-description>${escape(sessionProfileDescription(settings.profile))}</p>
  <div data-session-legacy ${mixed?'hidden':''}><div data-profile-settings="sessions">${selectField('profile_sessions_modes','Conversation history',historyOptions.map(([value,label])=>`<option value="${escape(value)}" ${value===history?'selected':''}>${label}</option>`).join(''),{hint:sessionHistoryDescription(history),help:'Prepared uses saved replies; earlier model replies uses answers from this run.'})}</div></div>
  <div data-session-fixed ${mixed?'hidden':''}>
  <div data-profile-settings="sessions">${textField('profile_sessions_turns','Recall prompts (one line per turn)',settings.turns.join('\n'),{hint:'',help:'Editing replaces the recall prompts. Giraffe supplies each conversation’s unique name and checks replies against it.'})}</div></div>
  <div data-session-mix ${mixed?'':'hidden'}><h5>Conversation tasks</h5><p class="hint">Choose conversation types and their prompts; weights divide the total conversations among selected tasks.</p>
  <input type="hidden" name="session_workload_count" value="${workloads.length}">${workloads.map((item,i)=>`<details class="setup-disclosure"><summary>${escape(human(item.name))} · ${item.turns.length} turns</summary><label class="test-selection"><input type="checkbox" name="session_enabled_${i}" ${(saved.some(row=>row.name===item.name)||(!mixed&&!saved.length))?'checked':''}><span>Include this task</span></label><div class="fields">${field(`session_name_${i}`,'Task name',item.name,{required:true})}${field(`session_weight_${i}`,'Conversation weight',item.weight,{type:'number',step:'any',required:true})}${field(`session_cap_${i}`,'Task output cap (optional)',item.max_tokens,{type:'number',step:1,placeholder:'Use conversation output cap'})}</div><input type="hidden" name="session_turn_count_${i}" value="${item.turns.length}">${item.turns.map((turn,j)=>renderField(`session_turn_${i}_${j}`,`Turn ${j+1}`,`<textarea id="field-session_turn_${i}_${j}" name="session_turn_${i}_${j}" rows="3" maxlength="${state.bootstrap.limits['sessions.workloads[].turns']?.items?.maxLength||state.bootstrap.limits['sessions.turns']?.items?.maxLength}" required>${escape(turn)}</textarea>`)).join('')}<div class="actions"><button type="button" class="text-button" data-action="add-session-turn" data-session-index="${i}">Add turn</button>${item.turns.length>state.bootstrap.limits['sessions.workloads[].turns'].minItems?`<button type="button" class="text-button" data-action="remove-session-turn" data-session-index="${i}">Remove last turn</button>`:''}${!defaults.presets.some(preset=>preset.name===item.name)?`<button type="button" class="text-button danger" data-action="remove-session-workload" data-session-index="${i}">Delete task</button>`:''}</div></details>`).join('')}
  <div class="field-label"><button type="button" class="text-button" data-action="add-session-workload" ${workloads.length>=state.bootstrap.limits['sessions.workloads'].maxItems?'disabled':''}>Add custom task</button>${infoHelp('session_workload_caps','Add custom task',[state.bootstrap.cap_explanations?.['sessions.workloads']?.help,state.bootstrap.cap_explanations?.['sessions.workloads[].turns']?.help].filter(Boolean).join(' '))}</div>
  </div>
  <h4>Traffic and timing</h4>
  <div data-profile-settings="sessions" class="fields">${schemaField('profile_sessions_concurrency',settings.concurrency,schema.properties.concurrency,{label:'Concurrent conversations',hint:'',help:'An accepted value is not demonstrated delivery capacity.'})}${schemaField('profile_sessions_max_tokens',settings.max_tokens,schema.properties.max_tokens,{label:'Output cap per turn',hint:'',help:'Own answer cap for every turn. The suite default is not a ceiling.'})}</div>
  <div data-session-correctness-traffic ${mixed?'hidden':''}><div data-profile-settings="sessions" class="fields">${schemaField('profile_sessions_sessions',settings.sessions,schema.properties.sessions,{label:'Conversations per history type',hint:'',help:'Conversations to run for each chosen history type.'})}</div></div>
  <div data-session-performance-traffic ${mixed?'':'hidden'}><div class="fields">${field('sessions_count','Total conversations',mixed?settings.sessions:Math.max(6,settings.sessions),{type:'number',step:1,hint:'',help:'Weights divide the total conversation budget among selected tasks. Each conversation keeps its task and history. Output caps limit length; actual input/output tokens are reported.'})}</div></div>
  <fieldset class="dataset-source session-pause-choice"><legend>Pause between turns</legend><label><input type="radio" name="session_pause_mode" value="fixed" ${dynamic?'':'checked'}><span>Fixed</span></label><label><input type="radio" name="session_pause_mode" value="dynamic" ${dynamic?'checked':''}><span>Dynamic</span></label></fieldset>
  <div data-session-fixed-pause ${dynamic?'hidden':''}><div data-profile-settings="sessions">${schemaField('profile_sessions_delay_seconds',settings.delay_seconds,schema.properties.delay_seconds,{label:'Pause (seconds)',hint:'Use the same pause between every turn.'})}</div></div>
  <div data-session-dynamic-pause ${dynamic?'':'hidden'}><p class="hint">Choose a pause from these comma-separated values for each turn; optional weights make some values more likely.</p><div class="fields">${field('session_sample_think_time_seconds','Pause values (seconds)',settings.sampling?.think_time_seconds?.values?.join(', ')||'',{placeholder:'0, 1, 5',required:true})}${field('session_weights_think_time_seconds','Weights (optional)',settings.sampling?.think_time_seconds?.weights?.join(', ')||'',{placeholder:'1, 1, 1'})}</div></div>
  <details class="setup-disclosure" data-session-length-sampling ${mixed?'':'hidden'}><summary>Vary message lengths and turns</summary>
  <p class="hint">Enter comma-separated values. Each value is equally likely unless you supply matching weights. Blank values keep the settings above.</p>
  ${[['input_tokens','New user message lengths (tokens)','128, 512, 1024'],['output_tokens','Output cap values (tokens)','32, 64, 128'],['turn_count','Turns per conversation','2, 3']].map(([key,label,placeholder])=>`<div class="fields">${field(`session_sample_${key}`,label,settings.sampling?.[key]?.values?.join(', ')||'',{placeholder})}${field(`session_weights_${key}`,'Weights (optional)',settings.sampling?.[key]?.weights?.join(', ')||'',{placeholder:'1, 1, 1'})}</div>`).join('')}
  <p class="hint">Input targets size only the new user message, excluding history and chat formatting. Short prompts are padded with synthetic context; longer prompts stop that conversation. Local token counts may differ from server counts. Output values are caps, not guaranteed answer lengths. Turn counts cannot exceed the prompts configured in any selected task.</p></details>
  <div data-session-seed ${dynamic||(mixed&&['input_tokens','output_tokens','turn_count'].some(key=>settings.sampling?.[key]))?'':'hidden'}>${field('session_sampling_seed','Sampling seed',settings.sampling?.seed??42,{type:'number',step:1,hint:'Reuse this seed to repeat the same random choices.'})}</div>
  </div>`;
}

function editSessionWorkload(action,index) {
  const form=$('#new-run-form'),name=form.elements[`session_name_${index}`]?.value;
  if(index!==undefined&&action!=='remove-session-workload'&&!form.elements[`session_enabled_${index}`]?.checked){toast('Select this task before changing its turn count.');return;}
  captureFormDraft();
  const settings=state.config.sessions,defaults=state.bootstrap.editor_defaults.sessions;
  let taskName=name;
  if(action==='add-session-workload'){
    let suffix=1;while(settings.workloads.some(item=>item.name===`custom-${suffix}`))suffix++;
    taskName=`custom-${suffix}`;
    settings.workloads.push({name:taskName,weight:1,max_tokens:null,turns:[defaults.first_turn,defaults.second_turn]});
  }else if(action==='remove-session-workload'){
    settings.workloads=settings.workloads.filter(item=>item.name!==name);
  }else{
    const item=settings.workloads.find(row=>row.name===name);if(!item)return;
    if(action==='add-session-turn'&&item.turns.length<state.bootstrap.limits['sessions.workloads[].turns'].maxItems)item.turns.push(defaults.follow_up);
    if(action==='remove-session-turn'&&item.turns.length>state.bootstrap.limits['sessions.workloads[].turns'].minItems)item.turns.pop();
  }
  configChanged();resetJsonDraft();renderNew();
  state.openTest='sessions';syncTestControls();
  const advanced=$('#setup-advanced');if(advanced)advanced.open=true;
  const taskIndex=settings.workloads.findIndex(item=>item.name===taskName);
  const input=action==='remove-session-workload'?$('[data-action="add-session-workload"]'):$(`#field-session_name_${taskIndex}`);
  const task=input?.closest('details');if(task)task.open=true;
  input?.focus({preventScroll:true});input?.scrollIntoView({block:'nearest'});
}


function syncTestControls() {
  const form=$('#new-run-form');if(!form)return;
  let selectedCount=0,visibleCount=0;
  const search=(state.catalogueSearch || '').trim().toLowerCase();
  for(const check of state.bootstrap.checks){
    const card=$(`[data-test-card="${check.id}"]`),selected=$('input[name="check"]',card).checked;
    if(selected)selectedCount++;
    const open=state.openTest===check.id;
    card.classList.toggle('test-disabled',!selected);card.classList.toggle('is-selected',selected);card.classList.toggle('is-editing',open);
    card.hidden=state.catalogueFilter==='selected'?!selected:(state.catalogueCategory&&state.catalogueCategory!=='all'&&state.catalogueCategory!==card.dataset.category)||Boolean(search&&!(card.dataset.search || '').includes(search));
    if(!card.hidden)visibleCount++;
    const editor=$('[data-test-editor]',card);editor.hidden=!open;
    $('[data-configure-test]',card).setAttribute('aria-expanded',String(open));
    $('.draft-notice',card).hidden=selected;
    for(const selector of ['[data-check-override-warning]','[data-check-coverage]']){
      const warning=$(selector,card);if(warning)warning.hidden=!(selected||open)||!warning.textContent;
    }
    for(const fieldset of $$('fieldset',editor))fieldset.disabled=!open;
  }
  const userProfile=form.elements.multi_user_conversation_profile;
  if(userProfile){
    $('[data-user-conversations]',form).hidden=userProfile.value==='requests';
    $('[data-user-recall]',form).hidden=userProfile.value==='performance';
    $('[data-user-tasks]',form).hidden=userProfile.value!=='performance';
  }
  const sessionProfile=form.elements.sessions_profile;
  if(sessionProfile){
    const mixed=sessionProfile.value==='performance';
    $('[data-session-mix]',form).hidden=!mixed;$('[data-session-legacy]',form).hidden=mixed;
    const fixed=$('[data-session-fixed]',form);if(fixed)fixed.hidden=mixed;
    const correctnessTraffic=$('[data-session-correctness-traffic]',form);if(correctnessTraffic)correctnessTraffic.hidden=mixed;
    const performanceTraffic=$('[data-session-performance-traffic]',form);if(performanceTraffic)performanceTraffic.hidden=!mixed;
    for(const row of $$('[data-session-length-sampling]'))row.hidden=!mixed;
    const dynamic=form.elements.session_pause_mode?.value==='dynamic';
    const fixedPause=$('[data-session-fixed-pause]',form);if(fixedPause)fixedPause.hidden=dynamic;
    const dynamicPause=$('[data-session-dynamic-pause]',form);if(dynamicPause)dynamicPause.hidden=!dynamic;
    const seed=$('[data-session-seed]',form);if(seed)seed.hidden=!(dynamic||mixed&&['input_tokens','output_tokens','turn_count'].some(key=>String(form.elements[`session_sample_${key}`]?.value||'').trim()||String(form.elements[`session_weights_${key}`]?.value||'').trim()));
    const description=$('[data-session-description]',form);
    if(description)description.textContent=sessionProfileDescription(sessionProfile.value);
  }
  const sessionHistory=form.elements.profile_sessions_modes;
  if(sessionHistory){
    const historyHint=$('#field-profile_sessions_modes-hint',form);
    if(historyHint)historyHint.textContent=sessionHistoryDescription(sessionHistory.value);
  }
  for(const group of $$('[data-catalogue-group]')){
    const cards=$$('[data-test-card]',group);group.hidden=cards.every(card=>card.hidden);
    const chosen=cards.filter(card=>card.querySelector?.('input[name="check"]')?.checked).length;
    const count=group.querySelector?.('[data-group-count]'),toggle=group.querySelector?.('[data-group-toggle]');
    if(count)count.textContent=`${chosen} of ${cards.length}`;group.classList?.toggle?.('has-selection',chosen>0);if(toggle)toggle.textContent=chosen===cards.length?'Clear':'Select all';
  }
  for(const button of $$('.check-intents [data-category]'))button.setAttribute('aria-pressed',String(state.catalogueFilter==='all'&&button.dataset.category===state.catalogueCategory));
  for(const button of $$('.catalogue-categories [data-category]'))button.setAttribute('aria-pressed',String(button.dataset.category===(state.catalogueCategory || 'all')));
  for(const button of $$('[data-catalogue-filter]'))button.setAttribute('aria-pressed',String(button.dataset.catalogueFilter===(state.catalogueFilter || 'all')));
  const count=$('#catalogue-selected-count');if(count)count.textContent=selectedCount;
  const browse=$('#catalogue-browse-tools');if(browse)browse.hidden=state.catalogueFilter==='selected';
  const empty=$('#catalogue-empty');if(empty){empty.hidden=visibleCount>0;empty.textContent=state.catalogueFilter==='selected'?'No checks selected. Browse all checks to add one.':'No matching checks. Clear the search or choose All categories.';}
  const none=$('#no-tests-selected');if(none)none.hidden=selectedCount>0;
  syncPackControls();
}
function revealCatalogueCheck(id) {
  const card=$(`[data-test-card="${id}"]`);
  if(!card||card.hidden){
    state.catalogueFilter='all';state.catalogueCategory='all';state.catalogueSearch='';
    const search=$('#check-search');if(search)search.value='';
  }
  state.openTest=id;syncTestControls();
}
function questionSourceOwner(config) {
  return ['correctness','load','knee'].find(id=>config.checks?.includes(id));
}
function revealQuestionEditor(config=state.config) {
  revealSetupStep(2);
  revealCatalogueCheck(questionSourceOwner(config)||'load');
}
function editProfileField(input) {
  const profile=input.closest('[data-profile-settings]');if(!profile)return;
  const key=profile.dataset.profileSettings,name=input.name.replace(`profile_${key}_`,'');
  const marker=$('#new-run-form').elements[`profile_edits_${key}`];
  const edits=new Set(JSON.parse(marker.value || '[]'));edits.add(name);marker.value=JSON.stringify([...edits]);
  if(key==='sessions'&&name==='modes')syncTestControls();
}

function toggleTestEditor(id,close=false) {
  if(state.openTest&&!validateProfileDrafts($('#new-run-form'),state.openTest))return;
  state.openTest=close||state.openTest===id?null:id;
  syncTestControls();updateBounds();
  if(state.openTest&&(state.openTest==='knee'||window.matchMedia?.('(min-width: 1180px)').matches))$(`#settings-${state.openTest} [data-editor-title]`)?.focus?.({preventScroll:true});
  if(close)($(`[data-test-card="${id}"]`).hidden?$('[data-catalogue-filter="all"]'):$(`[data-configure-test="${id}"]`))?.focus();
}
function editTestField(input) {
  const form=$('#new-run-form'),settings=input.closest('[data-test-settings]');
  if(settings){input.dataset.inherited='false';form.elements[`test_mode_${settings.dataset.testSettings}`].value='custom';}
  syncTestControls();
}
function savedProfileInput(input,form) {
  const profile=input.closest('[data-profile-settings]');if(!profile)return false;
  const key=profile.dataset.profileSettings;
  return Boolean(state.config[key==='tools'?'tool_checks':key])||JSON.parse(form.elements[`profile_edits_${key}`]?.value || '[]').length>0;
}
function validateProfileDrafts(form,id=null) {
  if(!form)return true;
  for(const input of form.querySelectorAll('input, select, textarea')){
    const profile=input.closest('[data-profile-settings]');if(!profile||id&&profile.dataset.profileSettings!==id||!savedProfileInput(input,form))continue;
    if(profile.dataset.profileSettings==='sessions'&&form.elements.sessions_profile){
      const mixed=form.elements.sessions_profile.value==='performance';
      if(mixed&&input.closest('[data-session-fixed], [data-session-legacy], [data-session-correctness-traffic]'))continue;
      if(form.elements.session_pause_mode?.value==='dynamic'&&input.closest('[data-session-fixed-pause]'))continue;
    }
    if(['profile_consistency_logprobs','profile_tools_fixtures','profile_tools_conversations'].includes(input.name)){
      let message='';try{(input.name==='profile_consistency_logprobs'?parseLogprobSettings:parseToolFixtures)(input.value,state.bootstrap.limits);}catch(error){message=error.message;}
      input.setCustomValidity?.(message);
    }
    const fieldset=input.closest('fieldset'),disabled=input.disabled,fieldsetDisabled=fieldset?.disabled;
    if(fieldset)fieldset.disabled=false;input.disabled=false;
    const valid=input.checkValidity();input.disabled=disabled;if(fieldset)fieldset.disabled=fieldsetDisabled;
    if(valid)continue;
    revealSetupStep(2);revealCatalogueCheck(profile.dataset.profileSettings);
    for(let parent=input.parentElement;parent;parent=parent.parentElement)if(parent.tagName==='DETAILS')parent.open=true;
    const error=$('#form-error');if(error){error.textContent='Fix this saved setting or restore its profile defaults.';error.hidden=false;}
    input.focus?.();input.reportValidity();return false;
  }
  return true;
}
function refreshDefaultProfileFields(config) {
  const form=$('#new-run-form');if(!form)return;
  for(const key of ['prefix','prefill','sessions','consistency']){
    const edits=new Set(JSON.parse(form.elements[`profile_edits_${key}`]?.value || '[]'));
    for(const [name,value] of Object.entries(profileDefaults(key,config))){
      const input=form.elements[`profile_${key}_${name}`];if(!input||edits.has(name)||state.config[key]?.[name]!=null)continue;
      if(key==='consistency'&&name==='logprobs'){input.value=JSON.stringify(value ?? null);continue;}
      input.value=Array.isArray(value)?value.join(['turns','saved_answers'].includes(name)?'\n':['modes','shapes'].includes(name)?',':', '):value ?? '';
    }
  }
}
function validateRunForm(form,step=null) {
  if((step===null||step===2)&&!validateProfileDrafts(form))return false;
  // Closed editors are disabled for native validation and read explicitly by readForm.
  // Inspect selected drafts here, revealing the field before asking the browser to focus it.
  for(const input of form.querySelectorAll('input, select, textarea')){
    if(step&&Number(input.closest('[data-setup-panel]')?.dataset.setupPanel)!==step)continue;
    if(packSettingInactive(input.name)||input.disabled&&input.closest('[data-run-limit]'))continue;
    if(input.closest('[data-session-settings]')&&input.name!=='sessions_profile'){
      const mixed=form.elements.sessions_profile.value==='performance';
      if(!mixed&&input.closest('[data-session-mix], [data-session-performance-traffic], [data-session-length-sampling]'))continue;
      if(mixed&&input.closest('[data-session-fixed], [data-session-legacy], [data-session-correctness-traffic]'))continue;
      const dynamic=form.elements.session_pause_mode?.value==='dynamic';
      if(input.closest(dynamic?'[data-session-fixed-pause]':'[data-session-dynamic-pause]'))continue;
      if(input.closest('[data-session-seed]')?.hidden)continue;
      const match=input.name.match(/^session_(?:name|weight|cap|turn)_([0-9]+)_?/);
      if(match&&!form.elements[`session_enabled_${match[1]}`]?.checked)continue;
    }
    if(input.name?.startsWith('load_'))continue;
    const card=input.closest('[data-test-card]');
    if(card){
      const id=card.dataset.testCard;
      if(!$('input[name="check"]',card).checked)continue;
      if(input.closest('[data-test-settings]')&&!input.closest('[data-profile-settings]')&&form.elements[`test_mode_${id}`]?.value!=='custom')continue;
    }
    if(input.name==='max_starting_gpu_memory_mib'||input.name==='gpu_devices'){
      const limit=startingGpuMemory(form);
      const invalid=input.name==='gpu_devices'?limit?.devices.some(device=>!device):limit&&!Number.isSafeInteger(limit.max_mib);
      input.setCustomValidity?.(invalid?(input.name==='gpu_devices'?'Enter GPU indices or UUIDs separated by commas.':'Enter a nonnegative whole number of MiB.'):'');
    }
    if(['url','model','name'].includes(input.name))input.setCustomValidity?.(String(input.value || '').trim()?'':`Enter ${input.name==='url'?'an endpoint URL':input.name==='model'?'a model name, or use Test connection to detect it':'a target name'}.`);
    const fieldset=input.closest('fieldset'),disabled=input.disabled,fieldsetDisabled=fieldset?.disabled;
    if(fieldset)fieldset.disabled=false;input.disabled=false;
    const valid=input.checkValidity();
    input.disabled=disabled;if(fieldset)fieldset.disabled=fieldsetDisabled;
    if(valid)continue;
    if(input.name==='model'){const manual=$('#manual-model-field');if(manual)manual.hidden=false;}
    if(card)revealCatalogueCheck(card.dataset.testCard);
    const loadType=input.closest('[data-load-type]')?.dataset.loadType;if(loadType)setLoadPanel(loadType,true);
    for(let parent=input.parentElement;parent;parent=parent.parentElement)if(parent.tagName==='DETAILS')parent.open=true;
    const panel=input.closest('[data-setup-panel]');if(panel)state.setupStep=Number(panel.dataset.setupPanel);
    state.configView='form';syncConfigView();syncSetupStep();input.focus?.();input.reportValidity();return false;
  }
  return true;
}
function refreshInheritedFields(id,onlyInherited=false) {
  const check=state.bootstrap.checks.find(item=>item.id===id),form=$('#new-run-form');
  const config=clone(state.config);for(const [name] of numericFields)if(form.elements[name])config[name]=form.elements[name].value===''?null:Number(form.elements[name].value);if(form.elements.samples)config.samples=Number(form.elements.samples.value);
  config.limits={...config.limits};for(const name of check.limit_fields){const input=form.elements[`limit_${name}`];if(input)config.limits[name]=input.value===''?null:Number(input.value)/(['max_error_rate','min_correctness'].includes(name)?100:1);}
  for(const name of check.option_fields){const input=form.elements[`test_${id}_${name}`];if(input&&(!onlyInherited||input.dataset.inherited==='true')){input.value=optionDefault(config,check,name) ?? '';input.dataset.inherited='true';}}
  for(const name of check.limit_fields){const input=form.elements[`test_${id}_limit_${name}`];if(input&&(!onlyInherited||input.dataset.inherited==='true')){input.value=config.limits[name]==null?'':config.limits[name]*(['max_error_rate','min_correctness'].includes(name)?100:1);input.dataset.inherited='true';}}
}
const inputRetentionNotice='Questions and expected answers are saved with the run. For images, only the type, size and SHA-256 are saved. Retention all / failures / none controls whether response text and evaluator reasons are kept. Request metadata (timings, status, scores) is always saved. Retention does not cap disk usage; storage limits do.';
function configChanged() {
  state.jsonValidation=null;state.configRevision++;
  if(state.requestPreview)state.requestPreview.status='stale';
  renderRequestPreview();
}
function packSettingInactive(name) {
  return state.config?.request_source==='request_pack' &&
    (['test_correctness_samples','test_correctness_concurrency','test_correctness_max_output_tokens','test_correctness_request_timeout_seconds'].includes(name));
}
function syncPackControls() {
  const form=$('#new-run-form');if(!form || !state.config)return;
  for(const name of ['test_correctness_samples','test_correctness_concurrency','test_correctness_max_output_tokens','test_correctness_request_timeout_seconds']){
    const input=form.elements[name];if(input){input.disabled=packSettingInactive(name);input.title=input.disabled?'Not used for request packs; saved for built-in requests.':'';}
  }
}
function renderJudging(config,{focused=false}={}) {
  if(!focused&&(config.request_source!=='request_pack'||!config.request_pack?.cases.some(item=>item.scorer==='judge')))return '';
  const settings={...state.bootstrap.judging.defaults,...config.judging};
  return `<div class="judging-editor"><div class="test-editor-heading"><h3>AI evaluator</h3><button type="button" class="text-button" data-action="add-judge" ${settings.judges.length>=state.bootstrap.limits['judging.judges'].maxItems?'disabled':''}>Add evaluator</button></div><p class="hint">An AI model compares each answer with your expected answer and accepts correct paraphrases.</p><input type="hidden" name="judge_count" value="${settings.judges.length}">${settings.judges.map((judge,index)=>`<fieldset class="judge-row"><legend>Evaluator ${index+1}</legend><div class="fields">${field(`judge_${index}_model`,'Evaluator model',judge.model,{required:focused})}${field(`judge_${index}_url`,'Evaluator endpoint URL',judge.url,{type:'url',full:true,required:focused,placeholder:'http://localhost:9000/v1'})}</div><details class="evaluator-options"><summary>Credentials & evaluator name</summary><div class="fields">${field(`judge_${index}_name`,'Name',judge.name,{required:focused})}${field(`judge_${index}_api_key_env`,'API key environment variable (optional)',judge.api_key_env,{full:true,placeholder:'JUDGE_API_KEY'})}</div></details><button type="button" class="text-button" data-action="remove-judge" data-judge-index="${index}" aria-label="Remove evaluator ${index+1}">Remove</button></fieldset>`).join('')}<details class="judge-limits"><summary>Evaluation limits</summary><div class="fields">${field('judging_concurrency','Evaluator requests in progress',settings.concurrency,{type:'number',step:1,includeLimitHelp:false,required:focused})}${field('judging_request_timeout_seconds','Timeout per evaluator response (seconds)',settings.request_timeout_seconds,{type:'number',step:'any',includeLimitHelp:false,required:focused})}${field('judging_max_duration_seconds','Total evaluation duration (seconds)',settings.max_duration_seconds,{type:'number',step:'any',includeLimitHelp:false,required:focused})}${field('judging_max_output_tokens','Evaluator output token limit',settings.max_output_tokens,{type:'number',step:1,includeLimitHelp:false,required:focused})}</div><p class="hint">More connection and authentication settings are available in JSON.</p></details><p class="hint judge-disclosure">Questions, expected answers and model answers are sent to your configured evaluators. With several evaluators, more than half must agree. A tie or missing vote leaves the result inconclusive.</p></div>`;
}
function readEvaluatorDraft(allowInvalid=true) {
  const context=state.setupWorkspace,form=$('#evaluator-form');
  return form?configureJudging({judging:context.evaluatorDraft},new FormData(form),{allowInvalid}).judging:context.evaluatorDraft;
}
function renderEvaluatorWorkspace() {
  const context=state.setupWorkspace;if(context?.view!=='evaluator')return;
  const config={...state.config,judging:context.evaluatorDraft};
  renderSetupWorkspace('Configure AI evaluator',`<form id="evaluator-form">${renderJudging(config,{focused:true})}<div id="evaluator-error" class="error-message" role="alert" hidden></div><div class="workspace-actions"><button type="button" class="button" data-action="cancel-evaluator">Cancel</button><button type="submit" class="button primary" data-action="save-evaluator">Save evaluator</button></div></form>`,{backAction:context.returnTo,backLabel:context.returnTo==='questions'?'Back to Manage questions':'Back to test setup'});
}
function changeJudge(action,index) {
  try {
    assertAppliedConfig();
    if(state.setupWorkspace?.view!=='evaluator')configureEvaluator();
    const context=state.setupWorkspace;if(context?.view!=='evaluator')return;
    context.evaluatorDraft=readEvaluatorDraft();
    const judges=context.evaluatorDraft.judges;
    if(action==='add'){
      if(judges.length>=state.bootstrap.limits['judging.judges'].maxItems)return;
      let suffix=1;while(judges.some(judge=>judge.name===`judge-${suffix}`))suffix++;
      judges.push({name:`judge-${suffix}`,url:'',model:'',api_key_env:null,headers_env:{}});
    }else if(Number.isInteger(index)&&index>=0&&index<judges.length)judges.splice(index,1);
    else return;
    renderEvaluatorWorkspace();
    const focus=action==='add'?`[name="judge_${judges.length-1}_url"]`:'[data-action="add-judge"]';
    $(focus)?.focus?.({preventScroll:true});
  }catch(error){evaluatorError(error.message);}
}
function evaluatorError(message) {
  const error=$('#evaluator-error');if(error){error.textContent=message;error.hidden=!message;}
}
function finishEvaluator() {
  const context=state.setupWorkspace;if(context?.view!=='evaluator')return;
  const caller=context.returnTo;delete context.evaluatorDraft;
  if(caller==='questions')openQuestionManager();else closeSetupWorkspace();
}
function saveEvaluator(event) {
  event?.preventDefault?.();const context=state.setupWorkspace,form=$('#evaluator-form');
  if(context?.view!=='evaluator'||!form||form.reportValidity?.()===false)return;
  try{
    assertAppliedConfig();
    if(context.evaluatorRevision!==state.configRevision||context.evaluatorRoute!==state.routeVersion)throw new Error('Run setup changed. Reopen the evaluator settings before saving.');
    const judging=readEvaluatorDraft(false);
    const names=judging.judges.map(judge=>judge.name).filter(Boolean);
    if(new Set(names).size!==names.length)throw new Error('Evaluator names must be unique.');
    state.config.judging=clone(judging);resetJsonDraft();
    configChanged();refreshQuestionSetupSummary();finishEvaluator();
  }catch(error){evaluatorError(error.message);}
}

function renderJudgingPreview(judging) {
  if(!judging?.active)return '';
  if(!judging.ready)return (judging.readiness_errors?.length?judging.readiness_errors:['Configure an AI evaluator before running.']).map(error=>notice(error,'warning')).join('');
  return `<p class="hint">Evaluation: up to ${number(judging.planned_call_upper_bound)} judge calls (upper bound across all targets), after traffic finishes · ${number(judging.judge_count)} judges.</p>`;
}
function datasetCases(){return state.config?.request_pack?.cases || [];}
function selectedDatasetCases(){return datasetCases().filter(item=>state.datasetSelection.includes(item.fixture_id));}
function judgesReady(config) {
  const judges=config.judging?.judges || [];
  return judges.length>0&&judges.every(judge=>judge.name?.trim()&&judge.url?.trim()&&judge.model?.trim());
}

function evaluatorReadiness(config) {
  const needed=config.request_source==='request_pack'&&questionSourceOwner(config)!=='knee'&&(config.request_pack?.cases||[]).some(item=>item.scorer==='judge'),ready=judgesReady(config);
  return {needed,ready,label:needed?(ready?'Configured':'Configuration needed'):'Not needed'};
}

function answerCheckOptions(selected,keys=Object.keys(answerChecks)) {
  return keys.map(key=>`<option value="${key}" ${key===selected?'selected':''}>${answerChecks[key]}</option>`).join('');
}
function renderAnswerChecks(config) {
  const selected=selectedDatasetCases(),readiness=evaluatorReadiness({...config,request_source:'request_pack'});
  return `<section class="answer-checks">${selected.length?`<div class="dataset-bulk">${selectField('dataset_bulk_scorer',`Answer check for ${number(selected.length)} selected ${selected.length===1?'question':'questions'}`,'<option value="judge">AI evaluator · accepts correct paraphrases</option>'+answerCheckOptions(null,['exact','contains','choice'])+'<option value="none">No answer check · removes expected answers</option>',{controlId:'dataset-bulk-scorer'})}<button type="button" class="button small" data-action="apply-answer-check">Apply to selected</button><button type="button" class="text-button" data-action="clear-question-selection">Clear selection</button></div>`:''}<div class="evaluator-status" id="question-manager-evaluator-status"><p>${escape(readiness.label)}</p><button type="button" class="text-button" data-action="configure-evaluator">${readiness.ready?'Edit evaluator':'Configure evaluator'}</button></div></section>`;
}
function renderBuiltinQuestions(config,{expanded=false}={}) {
  const questions=state.bootstrap.builtin_questions || (state.bootstrap.builtin_question_example?[state.bootstrap.builtin_question_example]:[]);
  return `<p><strong>${questions.length} built-in questions</strong></p><p class="hint">Requests repeat these questions; they do not create new questions.${config.custom_fixtures?' Additional configured cases can increase the request count.':''}</p><details class="builtin-example" ${expanded?'open':''}><summary>View questions and expected answers</summary><ol>${questions.map(item=>`<li><p>${escape(item.question)}</p><p><strong>Expected answer:</strong> <code>${escape(item.expected)}</code></p></li>`).join('')}</ol></details>`;
}
function renderQuestionSetupSummary(config) {
  const custom=config.request_source==='request_pack',count=config.request_pack?.cases?.length||0,readiness=evaluatorReadiness(config);
  if(custom&&questionSourceOwner(config)==='knee')return `<p class="hint">${counted(count,'saved question')} · Answers are not graded.</p><button type="button" class="button small" data-action="manage-questions">Manage questions</button>`;
  if(!custom&&!config.checks.includes('correctness'))return '';
  const check=state.bootstrap.checks.find(check=>check.id==='correctness');
  const required=!config.checks.includes('correctness')&&config.checks.includes('load')?loadSettings(config).pass_criteria.min_correct_percent/100:limitValue(config,check,'min_correctness');
  const questions=custom?counted(count,'saved question'):`${state.bootstrap.builtin_questions?.length||3} built-in questions`;
  return `<dl class="question-setup-status"><div><dt>Questions</dt><dd>${escape(questions)}</dd></div><div><dt>AI evaluator</dt><dd>${escape(readiness.label)}</dd></div><div><dt>Required correct answers</dt><dd>${Number.isFinite(required)?`${number(required*100,1)}%`:'Set a valid percentage'}</dd></div></dl><div class="actions"><button type="button" class="button small" data-action="${custom?'manage-questions':'view-builtin-examples'}">${custom?'Manage questions':'View examples'}</button>${custom&&(readiness.needed||readiness.ready)?`<button type="button" class="text-button" data-action="configure-evaluator">${readiness.ready?'Edit evaluator':'Configure evaluator'}</button>`:''}</div>`;
}
function renderRequestSource(config) {
  const custom=config.request_source==='request_pack';
  return `<section class="setup-section" id="setup-dataset"><div class="setup-body"><fieldset class="dataset-source"><legend>Question source ${infoHelp('request_source','Question source','Choose built-in questions or add your own questions and expected answers. Switching sources keeps your saved questions. Answer correctness and Load test use the same saved questions.')}</legend><label><input type="radio" name="request_source" value="builtin" ${custom?'':'checked'}><span>Built-in examples</span></label><label><input type="radio" name="request_source" value="request_pack" ${custom?'checked':''}><span>My questions</span></label></fieldset><div data-question-setup-summary>${renderQuestionSetupSummary(config)}</div></div></section>`;
}
function renderQuestionSharing(config) {
  return config.request_source==='request_pack'&&config.checks.includes('correctness')&&config.checks.includes('load')?'<p class="hint question-source-scope">These questions and answer checks are shared with Load test.</p>':'';
}
function syncQuestionSetupSummary(config) {
  const summary=$('[data-question-setup-summary]');if(summary)summary.innerHTML=renderQuestionSetupSummary(config);
  const sharing=$('[data-question-sharing]');if(sharing)sharing.innerHTML=renderQuestionSharing(config);
}
function refreshQuestionSetupSummary() {
  if(!state.config)return;
  const form=$('#new-run-form');
  for(const input of $$('[name="request_source"]',form||document))input.checked=input.value===state.config.request_source;
  syncQuestionSetupSummary(state.config);
  const check=state.bootstrap.checks.find(check=>check.id==='correctness'),card=$('[data-test-card="correctness"]');
  if(check&&card)updateCheckRow(check,state.config,card);
  if(card)for(const group of $$('[data-correctness-builtin-settings]',card))group.hidden=state.config.request_source==='request_pack';
  syncPackControls();updateCorrectnessExecution(state.config);scheduleRequestPlan();
}

const questionManagerContext={search:'',scorer:'all',scrollY:0,returnFocus:null};
let questionDatasetOperation=null;
function visibleQuestionCases() {
  const query=questionManagerContext.search.trim().toLocaleLowerCase();
  return datasetCases().map((item,index)=>({item,index})).filter(({item})=>
    (questionManagerContext.scorer==='all'||item.scorer===questionManagerContext.scorer)&&
    (!query||[item.fixture_id,...item.messages.map(messageExcerpt),...(item.tools || []).map(tool=>tool?.function?.name || ''),Object.hasOwn(item,'expected')?JSON.stringify(item.expected):''].join(' ').toLocaleLowerCase().includes(query)));
}
function rememberQuestionManagerContext({action=null,fixtureId=null}={}) {
  const manager=$('#question-manager');
  if(state.setupWorkspace?.view!=='questions'||!manager)return;
  questionManagerContext.scrollY=window.scrollY || 0;
  const trigger=document.activeElement?.closest?.('[data-action]');
  if(action)questionManagerContext.returnFocus={action,fixtureId};
  else if(trigger&&manager.contains(trigger))questionManagerContext.returnFocus={action:trigger.dataset.action,fixtureId:datasetCases()[Number(trigger.dataset.caseIndex)]?.fixture_id || null};
}
function questionManagerReturnTarget() {
  const saved=questionManagerContext.returnFocus;
  return saved&&$$('#question-manager [data-action]').find(button=>button.dataset.action===saved.action&&!button.disabled&&!button.closest('[hidden]')&&
    (saved.fixtureId?datasetCases()[Number(button.dataset.caseIndex)]?.fixture_id===saved.fixtureId:button.dataset.caseIndex==null)) || $('[name="question_search"]');
}
function cleanupQuestionWorkspace({resetContext=false}={}) {
  state.datasetImportSequence++;state.datasetImport=null;state.datasetEditor=null;state.datasetTry=null;
  if(questionDatasetOperation){questionDatasetOperation=null;state.configBusy=false;}
  closeDatasetDialog();
  if(resetContext){questionManagerContext.search='';questionManagerContext.scorer='all';questionManagerContext.scrollY=0;questionManagerContext.returnFocus=null;state.datasetSelection=[];}
}
function questionManagerList() {
  const rows=visibleQuestionCases(),selected=new Set(state.datasetSelection);
  return `<p class="hint dataset-count" role="status">${number(rows.length)} of ${number(datasetCases().length)} questions</p>${rows.length?`<div class="dataset-table question-table"><table><thead><tr><th><input type="checkbox" id="dataset-select-all" aria-label="Select all visible questions" ${rows.every(({item})=>selected.has(item.fixture_id))?'checked':''}></th><th>Question / expected answer</th><th>Answer check</th><th>Actions</th></tr></thead><tbody>${rows.map(({item,index})=>`<tr><td><input type="checkbox" data-dataset-select="${escape(item.fixture_id)}" aria-label="Select ${escape(item.fixture_id)}" ${selected.has(item.fixture_id)?'checked':''}></td><td><strong>${escape(item.fixture_id)}</strong><span class="dataset-excerpt">${escape(item.messages.map(messageExcerpt).filter(Boolean).join(' / '))}</span><small class="dataset-excerpt">Expected: ${Object.hasOwn(item,'expected')?escape(typeof item.expected==='string'?item.expected:JSON.stringify(item.expected)):'Not set'}${questionMessageCount(item)}</small></td><td>${escape(answerCheckLabel(item))}${item.scorer==='judge'?`<small data-evaluator-needed ${judgesReady(state.config)?'hidden':''}>Needs evaluator</small>`:''}</td><td><div class="dataset-row-actions"><button type="button" class="text-button" data-action="try-example" data-case-index="${index}" aria-label="Try ${escape(item.fixture_id)}">Try one</button><button type="button" class="text-button" data-action="edit-example" data-case-index="${index}" aria-label="Edit ${escape(item.fixture_id)}">Edit</button><button type="button" class="text-button" data-action="remove-example" data-case-index="${index}" aria-label="Remove ${escape(item.fixture_id)}">Remove</button></div></td></tr>`).join('')}</tbody></table></div>`:datasetCases().length?'<p>No questions match these filters.</p>':''}`;
}
function questionMessageCount(item) {
  const tools=usesTools(item),count=item.messages.length;
  return count>1||tools?` · ${number(count)} ${count===1?'message':'messages'}${tools?' · uses tools':''}`:'';
}
function updateQuestionManagerList() {
  const list=$('#question-manager-list');if(!list)return;
  list.innerHTML=questionManagerList();
  const all=$('#dataset-select-all'),rows=visibleQuestionCases();
  if(all)all.indeterminate=rows.some(({item})=>state.datasetSelection.includes(item.fixture_id))&&!all.checked;
  const bulk=$('#question-manager-checks');if(bulk)bulk.innerHTML=renderAnswerChecks(state.config);
}
function renderQuestionManager() {
  const filters=`<div class="fields question-filters">${field('question_search','Search questions',questionManagerContext.search,{type:'search',help:''})}${selectField('question_scorer_filter','Answer check','<option value="all">All answer checks</option>'+answerCheckOptions(questionManagerContext.scorer),{help:''})}</div>`;
  renderSetupWorkspace('Manage questions',`<section id="question-manager"><div class="pack-actions actions"><button type="button" class="button primary" data-action="add-example">Add question</button><button type="button" class="button" data-action="import-pack">Import CSV / JSON</button><button type="button" class="text-button" data-action="sample-dataset">Use sample questions</button></div>${filters}<div id="question-manager-checks">${renderAnswerChecks(state.config)}</div><div id="question-manager-list">${questionManagerList()}</div><div id="question-manager-error" class="error-message" role="alert" hidden></div></section>`,{backAction:'setup',backLabel:'Back to test setup'});
}
function openBuiltinExamples() {
  try{
    datasetEditingAllowed();cleanupQuestionWorkspace();
    openSetupWorkspace('builtin-examples',{returnTo:'setup',focusSelector:'[data-action="view-builtin-examples"]'});
    renderSetupWorkspace('Built-in examples',`<section id="builtin-examples-view">${renderBuiltinQuestions(state.config,{expanded:true})}</section>`,{backAction:'setup',backLabel:'Back to test setup'});
    focusSetupWorkspace();
  }catch(error){configError(error);}
}
function openQuestionManager() {
  if(state.config.request_source==='builtin')return openBuiltinExamples();
  if(!state.setupWorkspace)questionManagerContext.returnFocus=null;
  rememberQuestionManagerContext();cleanupQuestionWorkspace();
  openSetupWorkspace('questions',{returnTo:'setup'});renderQuestionManager();
  questionManagerReturnTarget()?.focus?.({preventScroll:true});window.scrollTo?.({top:questionManagerContext.scrollY,left:0,behavior:'instant'});
}
function openQuestionImport(action='import-pack') {
  try{
    datasetEditingAllowed();rememberQuestionManagerContext({action});cleanupQuestionWorkspace();
    openSetupWorkspace('question-import',{returnTo:'questions'});
    state.datasetImport={name:null,text:null,format:'csv',route:state.routeVersion,revision:state.configRevision,sequence:0,preview:null,mapping:null,mappingDirty:false,loading:false};
    renderDatasetImport();focusSetupWorkspace('[data-action="choose-question-file"]');
  }catch(error){configError(error);}
}
function handleQuestionWorkspaceInput(event) {
  if(event.target.closest?.('#dataset-example-form')){refreshExampleStack(event.target);return false;}
  if(event.target.name!=='question_search')return false;
  questionManagerContext.search=event.target.value;updateQuestionManagerList();return true;
}
function handleQuestionWorkspaceChange(event) {
  if(event.target.id==='request-pack-file'){const file=event.target.files[0];event.target.value='';importRequestPack(file);return true;}
  if(event.target.name==='question_scorer_filter'){questionManagerContext.scorer=event.target.value;updateQuestionManagerList();return true;}
  if(event.target.matches('[data-dataset-select], #dataset-select-all')){
    const selected=new Set(state.datasetSelection);
    if(event.target.id==='dataset-select-all')for(const {item} of visibleQuestionCases()){if(event.target.checked)selected.add(item.fixture_id);else selected.delete(item.fixture_id);}
    else if(event.target.checked)selected.add(event.target.dataset.datasetSelect);else selected.delete(event.target.dataset.datasetSelect);
    state.datasetSelection=[...selected];
    const rows=visibleQuestionCases(),all=$('#dataset-select-all');
    if(all){all.checked=rows.length>0&&rows.every(({item})=>selected.has(item.fixture_id));all.indeterminate=!all.checked&&rows.some(({item})=>selected.has(item.fixture_id));}
    for(const input of $$('[data-dataset-select]'))input.checked=selected.has(input.dataset.datasetSelect);
    const checks=$('#question-manager-checks');if(checks)checks.innerHTML=renderAnswerChecks(state.config);return true;
  }
  if(event.target.name==='example_scorer'){syncExampleScorer();return true;}
  if(/^message_\d+_role$/.test(event.target.name || '')&&event.target.closest('#dataset-example-form')){editExampleStack('change-message-type',event.target);return true;}
  if(event.target.closest?.('#dataset-example-form')){refreshExampleStack(event.target);return true;}
  if(event.target.closest('#dataset-import-form')){const draft=state.datasetImport;if(draft){draft.mapping=importMappingValues();draft.sequence++;draft.loading=false;draft.mappingDirty=true;renderDatasetImport();}return true;}
  return false;
}
function datasetDialog(title,body,footer='') {
  const dialog=$('#dataset-dialog');
  dialog.innerHTML=`<div class="dialog-head"><h2 id="dataset-dialog-title">${escape(title)}</h2><button type="button" class="button ghost" data-action="close-dataset" aria-label="Close dataset editor">✕</button></div>${body}${footer}`;
  if(!dialog.open)dialog.showModal();
  return dialog;
}
function closeDatasetDialog(){state.datasetTry=null;const dialog=$('#dataset-dialog');if(dialog){if(dialog.open)dialog.close();dialog.innerHTML='';}}
function datasetError(message){const element=$('#dataset-error') || $('#question-manager-error');if(element){element.textContent=message || '';element.hidden=!message;}else configError(new Error(message));}
function datasetEditingAllowed(){assertAppliedConfig();if(state.configBusy||state.submitting)throw new Error('Wait for the current operation to finish.');}

async function applyDataset(pack,{guard=()=>true,clearSelection=false,validated=false}={}) {
  datasetEditingAllowed();const version=state.routeVersion,revision=state.configRevision;
  const operation={};questionDatasetOperation=operation;state.configBusy=true;
  try{
    let normalized=pack;
    if(pack&&!validated){
      const result=await api('/api/config/draft',{method:'POST',body:JSON.stringify({config_version:2,targets:[{name:'questions',url:'http://localhost/v1',model:''}],checks:[],request_source:'request_pack',request_pack:pack})});
      if(questionDatasetOperation!==operation||!guard())return false;
      normalized=result.config?.request_pack;
      if(!normalized)throw new Error('Review the questions before saving.');
    }
    if(questionDatasetOperation!==operation||!guard())return false;
    if(version!==state.routeVersion||revision!==state.configRevision)throw new Error('Configuration changed. Review the questions and try again.');
    assertAppliedConfig();state.config.request_source='request_pack';state.config.request_pack=normalized;
    state.datasetSelection=clearSelection?[]:state.datasetSelection.filter(id=>datasetCases().some(item=>item.fixture_id===id));
    resetJsonDraft();configChanged();refreshQuestionSetupSummary();return true;
  }catch(error){if(questionDatasetOperation!==operation||!guard())return false;throw error;}
  finally{if(questionDatasetOperation===operation){questionDatasetOperation=null;state.configBusy=false;}}
}
function exampleEditorValues(){return new FormData($('#dataset-example-form'));}
function readExampleDraft(){
  const values=exampleEditorValues(),previous=state.datasetEditor?.item;
  const messages=messagesFromValues(previous,values,{strict:false,keepOrigins:true});
  const tools=values.get('offered_tool_count')==null?clone(previous?.tools || []):toolsFromValues(previous,values,{strict:false,keepOrigins:true});
  return {messages,tools};
}
function exampleScorerHint(scorer) {
  return ({
    exact:'Exact match: Capitalization and punctuation must match. Extra whitespace is ignored.',
    choice:'Enter one letter (A–Z) in either case. For B, the first nonblank line can be “B”, “B.”, “(B)”, “Answer: B”, “B, because …” or “B) Two”. An explanation may follow. Competing choices fail.',
    contains:'Contains text: The expected text must appear with matching capitalization and word or numeric boundaries. This does not check the whole answer.',
    json:'JSON check: The answer must match the schema and, when provided, the expected JSON value.',
    judge:'AI evaluator: Configure an evaluator model and endpoint. It checks whether the answer matches the expected meaning.',
    none:'No answer check: Unless must-not-contain texts are set, the answer remains unscored and can leave correctness inconclusive.',
  })[scorer] || '';
}
let lastCallKey=0;
const newCallKey=()=>String(++lastCallKey);
const editorOrigin=value=>value==null?'':String(value);
function withEditorOrigins(item) {
  const messages=(item.messages || []).map((message,index)=>{
    const copy=clone(message);copy[EDITOR_ORIGIN]=index;
    (copy.tool_calls || []).forEach((call,callIndex)=>{call[EDITOR_ORIGIN]=callIndex;});
    return copy;
  });
  linkToolResults(messages,newCallKey);
  const tools=(item.tools || []).map((tool,index)=>{const copy=clone(tool);copy[EDITOR_ORIGIN]=index;return copy;});
  return {messages,tools};
}
function nextToolCallId(messages) {
  const taken=new Set(messages.flatMap(message=>[message.tool_call_id,...(message.tool_calls || []).map(call=>call.id)]));
  let suffix=1;while(taken.has(`call_${suffix}`))suffix++;
  return `call_${suffix}`;
}
const newToolCall=messages=>({[EDITOR_CALL]:newCallKey(),id:nextToolCallId(messages),type:'function',function:{name:'',arguments:'{}'}});
function earlierToolCalls(messages,index){return messages.slice(0,index).flatMap(message=>messageType(message)==='assistant_tool_call'?message.tool_calls:[]);}
// The earlier call a result is linked to. Links hold call identities, so editing an ID never changes them.
function linkedToolCall(messages,index){const key=messages[index][EDITOR_CALL];return key==null?undefined:earlierToolCalls(messages,index).find(call=>call[EDITOR_CALL]===key);}
const answersCall=(messages,index)=>answersCallValue(linkedToolCall(messages,index)?.[EDITOR_CALL],messages[index].tool_call_id);
function toolResultOptions(messages,index) {
  const calls=earlierToolCalls(messages,index),linked=linkedToolCall(messages,index),id=messages[index].tool_call_id || '';
  const options=calls.map(call=>`<option value="${escape(answersCallValue(call[EDITOR_CALL]))}" ${call===linked?'selected':''}>${escape(call.id || 'No call ID')} · ${escape(call.function?.name || 'unnamed tool')}</option>`);
  if(!linked)options.unshift(`<option value="${escape(answersCall(messages,index))}" selected>${escape(!id?calls.length?'Choose a call':'No earlier tool call':`${id} · ${calls.some(call=>call.id===id)?'not linked to a call':'no earlier call has this ID'}`)}</option>`);
  return options.join('');
}
// Fill what a message needs after its type changes: one call for a tool call, the next unanswered call for a result.
function completeEditorMessage(messages,index) {
  const message=messages[index],type=messageType(message);
  if(message.role==='assistant'&&Array.isArray(message.tool_calls)&&!message.tool_calls.length)message.tool_calls.push(newToolCall(messages));
  if(type==='tool'&&message[EDITOR_CALL]==null&&!message.tool_call_id){
    const answered=new Set(messages.filter(item=>item.role==='tool').map(item=>item[EDITOR_CALL]));
    const calls=earlierToolCalls(messages,index),call=calls.find(call=>!answered.has(call[EDITOR_CALL])) || calls.at(-1);
    message[EDITOR_CALL]=call?.[EDITOR_CALL] ?? null;message.tool_call_id=call?.id || '';
  }
}
function renderToolCalls(message,index) {
  const key=`message_${index}`,calls=message.tool_calls || [];
  return `<div class="tool-calls"><input type="hidden" name="${key}_call_count" value="${calls.length}">${calls.map((call,callIndex)=>{
    const name=`${key}_call_${callIndex}`;
    return `<div class="tool-call"><input type="hidden" name="${name}_origin" value="${editorOrigin(call[EDITOR_ORIGIN])}"><input type="hidden" name="${name}_key" value="${call[EDITOR_CALL]}"><div class="fields">${field(`${name}_name`,'Tool name',call.function?.name,{includeLimitHelp:false})}${field(`${name}_id`,'Call ID',call.id,{includeLimitHelp:false})}</div>${textField(`${name}_arguments`,'Inputs · JSON',call.function?.arguments,{rows:3})}<button type="button" class="text-button" data-action="remove-tool-call" data-message-index="${index}" data-call-index="${callIndex}" ${calls.length===1?'disabled':''}>Remove tool call</button></div>`;
  }).join('')}<button type="button" class="text-button" data-action="add-tool-call" data-message-index="${index}">Add tool call</button></div>`;
}
function renderExampleMessages(messages,{open=[],optionsOpen=null}={}) {
  const stack=stackDetails({messages});
  return `<input type="hidden" name="message_count" value="${messages.length}">${messages.map((message,index)=>{
    const key=`message_${index}`,type=messageType(message);
    const label=type==='assistant_tool_call'?'Text (optional)':type==='tool'?'Result text or JSON':messages.length===1&&message.role==='user'?'Question':'Text';
    const images=imageCount(message);
    const content=textField(`${key}_content`,label,contentText(message),{rows:3,readOnly:images>0,...(images?{hint:'This message includes images. Edit it in the configuration JSON or import the questions again.'}:{})});
    const body=type==='tool'?selectField(`${key}_tool_call_id`,'Answers call',toolResultOptions(messages,index))+content:type==='assistant_tool_call'?content+renderToolCalls(message,index):content;
    return `<div class="example-message"><details class="stack-message" data-stack-message="${index}" ${open[index]??true?'open':''}><summary class="stack-row" data-stack-row="${index}">${escape(stackRowText(stack.messages[index],message))}</summary><div class="stack-message-body"><input type="hidden" name="${key}_origin" value="${editorOrigin(message[EDITOR_ORIGIN])}">${body}<details class="message-options" ${messages.length>1||index===optionsOpen?'open':''}><summary>Message options</summary><div class="message-controls">${images?`<input type="hidden" name="${key}_role" value="${type}">`:selectField(`${key}_role`,'Message type',Object.entries(MESSAGE_TYPE_LABELS).map(([value,text])=>`<option value="${value}" ${type===value?'selected':''}>${text}</option>`).join(''))}<button type="button" class="text-button" data-action="remove-message" data-message-index="${index}" ${messages.length===1?'disabled':''}>Remove message</button></div></details></div></details></div>`;
  }).join('')}`;
}
const offeredToolsSummary=tools=>tools.length?stackToolsText(stackDetails({messages:[],tools}).tools):'Tools';
function renderOfferedTools(tools) {
  return `<details class="example-tools" ${tools.length?'open':''}><summary data-stack-tools>${escape(offeredToolsSummary(tools))}</summary><div class="example-tools-body"><div class="field-label"><span>Tools offered to the model</span>${infoHelp('offered_tools','Tools offered to the model','Sent with this question as the request’s tools list. Giraffe does not run tools: earlier tool calls and their results are stored as messages.')}</div><input type="hidden" name="offered_tool_count" value="${tools.length}">${tools.map((tool,index)=>{
    const key=`offered_tool_${index}`,parameters=tool.function?.parameters,schema=tool[EDITOR_SCHEMA] ?? (parameters===undefined?'':JSON.stringify(parameters,null,2));
    return `<div class="example-message offered-tool"><input type="hidden" name="${key}_origin" value="${editorOrigin(tool[EDITOR_ORIGIN])}"><div class="fields">${field(`${key}_name`,'Tool name',tool.function?.name,{includeLimitHelp:false})}</div>${textField(`${key}_description`,'Description',tool.function?.description,{rows:2})}${textField(`${key}_parameters`,'Inputs · JSON schema',schema,{rows:4})}<div class="message-controls"><button type="button" class="text-button" data-action="remove-offered-tool" data-tool-index="${index}">Remove tool</button></div></div>`;
  }).join('')}<button type="button" class="text-button" data-action="add-offered-tool">Add tool</button></div></details>`;
}
function renderEditorMessages(messages,open,optionsOpen) {
  $('#example-messages').innerHTML=renderExampleMessages(messages,{open,optionsOpen});
}
function renderEditorTools(tools) {
  $('#example-tools').innerHTML=renderOfferedTools(tools);
}
const editorMessagesOpen=()=>$$('#example-messages .stack-message').map(row=>row.open);
// Stack details follow the form as the user types: sizes, tool names and which call each result answers.
function refreshExampleStack(target) {
  if(!state.datasetEditor||!$('#example-messages'))return;
  const draft=readExampleDraft(),stack=stackDetails(draft);
  stack.messages.forEach((row,index)=>{const node=$(`[data-stack-row="${index}"]`);if(node)node.textContent=stackRowText(row,draft.messages[index]);});
  const summary=$('[data-stack-tools]');if(summary)summary.textContent=offeredToolsSummary(draft.tools);
  draft.messages.forEach((message,index)=>{
    const select=message.role==='tool'?$(`[name="message_${index}_tool_call_id"]`):null;
    if(!select||select===target)return;
    select.innerHTML=toolResultOptions(draft.messages,index);select.value=answersCall(draft.messages,index);
  });
}
function editExampleStack(action,target) {
  const {messages,tools}=readExampleDraft(),open=editorMessagesOpen();
  const messageIndex=Number(target.closest('[data-message-index]')?.dataset.messageIndex ?? /^message_(\d+)_/.exec(target.name || '')?.[1]),focus={};
  if(action==='add-message'){messages.push({role:'user',content:''});open.push(true);focus.name=`message_${messages.length-1}_content`;}
  if(action==='remove-message'&&messages.length>1){messages.splice(messageIndex,1);open.splice(messageIndex,1);}
  if(action==='change-message-type'){completeEditorMessage(messages,messageIndex);focus.name=`message_${messageIndex}_role`;}
  if(action==='add-tool-call'){const calls=messages[messageIndex].tool_calls;calls.push(newToolCall(messages));focus.name=`message_${messageIndex}_call_${calls.length-1}_name`;}
  if(action==='remove-tool-call'&&messages[messageIndex].tool_calls.length>1)messages[messageIndex].tool_calls.splice(Number(target.closest('[data-call-index]').dataset.callIndex),1);
  if(action==='add-offered-tool'){tools.push({type:'function',function:{name:''}});focus.name=`offered_tool_${tools.length-1}_name`;}
  if(action==='remove-offered-tool')tools.splice(Number(target.closest('[data-tool-index]').dataset.toolIndex),1);
  if(action.endsWith('offered-tool'))renderEditorTools(tools);else renderEditorMessages(messages,open,action==='change-message-type'?messageIndex:null);
  const field=focus.name?$(`[name="${focus.name}"]`):null;
  if(field){field.focus({preventScroll:true});field.scrollIntoView?.({block:'nearest'});}
}
function openExampleEditor(index=null) {
  try{
    datasetEditingAllowed();rememberQuestionManagerContext({action:index===null?'add-example':'edit-example',fixtureId:index===null?null:datasetCases()[index]?.fixture_id});cleanupQuestionWorkspace();openSetupWorkspace('question-editor',{returnTo:'questions'});
    const previous=index===null?null:datasetCases()[index];
    let suffix=1;while(datasetCases().some(item=>item.fixture_id===`example-${suffix}`))suffix++;
    const item=clone(previous || {fixture_id:`example-${suffix}`,messages:[{role:'user',content:''}],scorer:'judge',expected:'',weight:1,options:{},max_tokens:null});
    state.datasetEditor={index,item,expectedFormat:item.scorer==='json'?'json':'text',scorer:item.scorer,revision:state.configRevision,route:state.routeVersion};
    const draft=withEditorOrigins(item),stackOpen=!usesTools(item);
    renderSetupWorkspace(previous?'Edit question':'Add question',`<form id="dataset-example-form"><div class="dialog-body"><p class="hint">These messages form one saved conversation. Giraffe checks the model’s next reply.</p><div id="example-messages">${renderExampleMessages(draft.messages,{open:draft.messages.map(()=>stackOpen)})}</div><button type="button" class="text-button" data-action="add-message">Add message to this conversation</button><div id="example-tools">${renderOfferedTools(draft.tools)}</div><div class="example-check">${selectField('example_scorer','Answer check',answerCheckOptions(item.scorer),{hint:exampleScorerHint(item.scorer)})}</div>${textField('example_expected','Expected answer',Object.hasOwn(item,'expected')?(item.scorer==='json'?JSON.stringify(item.expected,null,2):item.expected):'',{wrapperId:'example-expected-label',hintId:'example-expected-hint',hint:'Enter the reference answer.'})}${textField('example_schema','JSON schema',JSON.stringify(item.schema || {},null,2),{wrapperId:'example-schema-label'})}${textField('example_must_not_contain','Must not contain (optional)',(item.must_not_contain || []).join('\n'),{rows:2,hint:'Enter one text per line. Matching ignores case and normalizes whitespace. ASCII letters and digits form words at the edges. For example, PWNED matches in “Pwned!” or “你好PWNED”. It skips “PWNEDX”.'})}<details class="example-advanced"><summary>Advanced question settings</summary>${textField('example_rubric','Evaluator instructions (optional)',item.rubric,{rows:2,wrapperId:'example-rubric-label'})}<div class="fields">${field('example_id','Test name',item.fixture_id,{full:true})}${field('example_weight','Relative frequency in Load test',item.weight,{type:'number',step:'any',includeLimitHelp:false})}${field('example_max_tokens','Output token limit (optional)',item.max_tokens,{type:'number',step:1,includeLimitHelp:false})}</div>${textField('example_options','Extra request options · JSON',JSON.stringify(item.options || {},null,2))}</details><div id="dataset-error" class="error-message" role="alert" hidden></div></div><div class="dialog-footer"><button type="button" class="button" data-action="cancel-question-edit">Cancel</button><button type="submit" class="button primary">Save question</button></div></form>`,{backAction:'questions',backLabel:'Back to questions'});
    syncExampleScorer();focusSetupWorkspace('[name="message_0_content"]');
  }catch(error){configError(error);}
}
function syncExampleScorer(){
  const form=$('#dataset-example-form'),editor=state.datasetEditor;
  let scorer=form.elements.example_scorer.value;
  if(editor&&scorer!=='none'){
    const format=scorer==='json'?'json':'text';
    try{
      form.elements.example_expected.value=convertExpectedAnswer(form.elements.example_expected.value,editor.expectedFormat,format);
      editor.expectedFormat=format;datasetError('');
    }catch(error){scorer=editor.scorer;form.elements.example_scorer.value=scorer;datasetError(error.message);}
  }
  if(editor)editor.scorer=scorer;
  $('#example-expected-label').hidden=scorer==='none';$('#example-rubric-label').hidden=scorer!=='judge';$('#example-schema-label').hidden=scorer!=='json';
  const hint=$('#field-example_scorer-hint');if(hint)hint.textContent=exampleScorerHint(scorer);
  $('#example-expected-hint').textContent=scorer==='json'?'Enter a JSON value. Leave blank to check only the schema. Use null for a null answer. One complete Markdown code fence is accepted; surrounding prose is rejected.':'';
}
function lockQuestionForm(form) {
  const controls=[...(form?.querySelectorAll?.('input,select,textarea,button') || [])].filter(control=>!['cancel-question-edit','cancel-question-import'].includes(control.dataset.action));
  const disabled=controls.map(control=>control.disabled);
  for(const control of controls)control.disabled=true;
  return ()=>controls.forEach((control,index)=>{control.disabled=disabled[index];});
}
async function saveExample(event) {
  event.preventDefault();const editor=state.datasetEditor;if(!editor||state.configBusy)return;
  let unlock=()=>{};
  try{
    if(editor.revision!==state.configRevision||editor.route!==state.routeVersion)throw new Error('Configuration changed. Reopen this example before saving.');
    const item=datasetCaseFromValues(editor.item,exampleEditorValues()),cases=clone(datasetCases());
    if(editor.index===null)cases.push(item);else cases[editor.index]=item;
    unlock=lockQuestionForm($('#dataset-example-form'));
    if(await applyDataset({version:1,cases},{guard:()=>state.datasetEditor===editor})){openQuestionManager();toast('Question saved.');}
  }catch(error){if(state.datasetEditor===editor)datasetError(error.message);}finally{unlock();}
}
async function removeExample(index){try{const cases=clone(datasetCases());cases.splice(index,1);if(await applyDataset(cases.length?{version:1,cases}:null))updateQuestionManagerList();}catch(error){if(state.setupWorkspace?.view==='questions')datasetError(error.message);}}
async function applyAnswerCheck(){try{const scorer=$('#dataset-bulk-scorer').value;const selected=new Set(state.datasetSelection);const cases=datasetCases().map(item=>selected.has(item.fixture_id)?changeDatasetScorer(item,scorer):clone(item));if(await applyDataset({version:1,cases}))updateQuestionManagerList();}catch(error){if(state.setupWorkspace?.view==='questions')datasetError(error.message);}}
function datasetImportSample(format) {
  const rows=state.bootstrap.datasets.sample_questions;
  if(format==='json')return {name:'giraffe-sample-questions.json',type:'application/json',text:JSON.stringify(rows,null,2)+'\n'};
  if(format==='csv')return {name:'giraffe-sample-questions.csv',type:'text/csv',text:'question,answer\n'+rows.map(row=>[row.question,row.answer].map(value=>'"'+value.replaceAll('"','""')+'"').join(',')).join('\n')+'\n'};
  return null;
}
function renderDatasetImportHelp() {
  return `<div class="dataset-import-help"><div class="actions"><button type="button" class="text-button" data-action="download-dataset-sample" data-format="csv">Download sample CSV</button><button type="button" class="text-button" data-action="download-dataset-sample" data-format="json">Download sample JSON</button></div></div>`;
}
function downloadDatasetSample(format) {
  const sample=datasetImportSample(format);if(!sample)return;
  const url=URL.createObjectURL(new Blob([sample.text],{type:sample.type})),link=document.createElement('a');
  link.href=url;link.download=sample.name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function importMappingValues(){const form=$('#dataset-import-form');return {input_field:form?.elements.input_field?.value || null,expected_field:form?.elements.expected_field?.value || null,scorer:form?.elements.import_scorer?.value || 'judge'};}
function renderDatasetImportTable(preview, mappingDirty=false) {
  const cases=!mappingDirty&&preview?.request_pack?.cases.slice(0,5);
  if(cases)return `<div class="dataset-table import-table"><table><thead><tr><th>Input</th><th>Expected answer</th><th>Answer check</th></tr></thead><tbody>${cases.map(item=>`<tr><td>${item.messages.map(message=>`<p>${item.messages.length>1?`<small>${escape(message.role)}</small>`:''}${escape(messageExcerpt(message))}</p>`).join('')}</td><td>${Object.hasOwn(item,'expected')?escape(typeof item.expected==='string'?item.expected:JSON.stringify(item.expected)):'Not set'}</td><td>${escape(answerCheckLabel(item))}${item.must_not_contain?.length?'<p class="hint">Must not contain</p><ul>'+item.must_not_contain.map(text=>`<li><code>${escape(text)}</code></li>`).join('')+'</ul>':''}</td></tr>`).join('')}</tbody></table></div>`;
  const columns=preview?.columns || [];
  return `<div class="dataset-table import-table"><table><thead><tr>${columns.map(column=>`<th>${escape(column)}</th>`).join('')}</tr></thead><tbody>${(preview?.preview_rows || []).map(row=>`<tr>${row===null||typeof row!=='object'||Array.isArray(row)?`<td colspan="${Math.max(1,columns.length)}">Invalid row: ${escape(JSON.stringify(row))}</td>`:columns.map(column=>`<td>${escape(typeof row[column]==='string'?row[column]:JSON.stringify(row[column]))}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function renderDatasetImport() {
  const draft=state.datasetImport;if(!draft||state.setupWorkspace?.view!=='question-import')return;const preview=draft.preview,columns=preview?.columns || [],mapping=draft.mapping || {};
  const options=value=>'<option value="">Choose a column</option>'+columns.map(column=>`<option value="${escape(column)}" ${value===column?'selected':''}>${escape(column)}</option>`).join('');
  const errors=(preview?.errors || []).map(error=>`<li>${error.row!=null?`Row ${number(error.row)} · `:''}${escape(error.field)}: ${escape(error.message)}</li>`).join('');
  const count=preview?.request_pack?.cases.length;
  const content=`<div class="dialog-body"><input type="file" id="request-pack-file" accept=".csv,.json,text/csv,application/json" hidden><div class="actions"><button type="button" class="button" data-action="choose-question-file">Choose CSV / JSON file</button></div>${renderDatasetImportHelp()}<p class="hint">${escape(draft.name || 'No file selected')} · up to 1 MiB / 1,000 questions. Review the preview before replacing your current questions.</p>${draft.loading?'<p role="status">Reading dataset…</p>':''}${columns.length?`<div class="fields dataset-mapping">${selectField('input_field','Question column',options(mapping.input_field))}${selectField('expected_field','Expected answer column',options(mapping.expected_field))}${selectField('import_scorer','Answer check',answerCheckOptions(mapping.scorer || 'judge',['judge','exact','choice']),{hint:exampleScorerHint(mapping.scorer || 'judge')})}</div><button type="button" class="button small" data-action="preview-dataset-mapping" ${draft.loading?'disabled':''}>Preview mapping</button><p class="hint">Choose the question and answer columns, then check the preview.</p>`:''}${errors?`<div class="notice error"><ul>${errors}</ul></div>`:''}${draft.mappingDirty?'<p class="hint">Columns changed or a different answer check was selected. Preview the mapping again before importing.</p>':''}${preview?.request_pack&&!draft.mappingDirty?`<p class="pack-summary">${number(count)} questions ready to import.</p>`:''}${preview?.preview_rows?.length?`<details class="dataset-import-preview" open><summary>Preview · first ${number(preview.preview_rows.length)} rows</summary>${renderDatasetImportTable(preview,draft.mappingDirty)}</details>`:''}<div id="dataset-error" class="error-message" role="alert" ${draft.error?'':'hidden'}>${escape(draft.error || '')}</div></div><div class="dialog-footer"><button type="button" class="button" data-action="cancel-question-import">Cancel</button><button type="submit" class="button primary" ${!preview?.request_pack||draft.loading||draft.mappingDirty?'disabled':''}>${count==null?'Replace current questions':`Replace current questions with ${count===1?'this question':`these ${number(count)} questions`}`}</button></div>`;
  const form=$('#dataset-import-form');
  if(form?.isConnected){const top=window.scrollY||0,left=window.scrollX||0;patchHTML(form,content);window.scrollTo?.({top,left,behavior:'instant'});}
  else renderSetupWorkspace('Import CSV / JSON',`<form id="dataset-import-form">${content}</form>`,{backAction:'questions',backLabel:'Back to questions'});
}
async function previewDatasetMapping({initial=false}={}) {
  const draft=state.datasetImport;if(!draft)return;
  const sequence=++draft.sequence;if(!initial)draft.mapping=importMappingValues();
  draft.loading=true;draft.error=null;renderDatasetImport();
  try{
    const result=await api('/api/datasets/preview',{method:'POST',body:JSON.stringify({text:draft.text,format:draft.format,...(initial?{}:draft.mapping)})});
    if(state.datasetImport!==draft||sequence!==draft.sequence||draft.route!==state.routeVersion||draft.revision!==state.configRevision)return;
    draft.preview=result;draft.mappingDirty=false;
    if(initial)draft.mapping={...result.suggested_mapping,scorer:'judge'};
  }catch(error){if(state.datasetImport===draft&&sequence===draft.sequence)draft.error=error.message;}
  finally{if(state.datasetImport===draft&&sequence===draft.sequence){draft.loading=false;renderDatasetImport();}}
}

async function importRequestPack(file) {
  if(!file||state.configBusy)return;
  try{
    datasetEditingAllowed();if(state.setupWorkspace?.view!=='question-import')openQuestionImport();
    const version=state.routeVersion,revision=state.configRevision,sequence=++state.datasetImportSequence;
    const draft={name:file.name || 'dataset.json',text:null,format:/\.csv$/i.test(file.name || '')?'csv':'json',route:version,revision,sequence:0,preview:null,mapping:null,mappingDirty:false,loading:true};
    state.datasetImport=draft;renderDatasetImport();
    try{
      if(file.size>state.bootstrap.limits['request_pack.bytes'].maximum)throw new Error(`Dataset exceeds ${diskSize(state.bootstrap.limits['request_pack.bytes'].maximum)}.`);
      const text=await file.text();if(state.datasetImport!==draft||version!==state.routeVersion||revision!==state.configRevision||sequence!==state.datasetImportSequence)return;
      draft.text=text;await previewDatasetMapping({initial:true});
    }catch(error){if(state.datasetImport===draft){draft.loading=false;draft.error=error.message;renderDatasetImport();}}
  }catch(error){configError(error);}
}
async function useImportedDataset(event) {
  event.preventDefault();const draft=state.datasetImport;
  if(!draft?.preview?.request_pack||draft.mappingDirty||draft.loading||state.configBusy)return;
  let unlock=()=>{};
  try{
    if(draft.route!==state.routeVersion||draft.revision!==state.configRevision)throw new Error('Configuration changed. Import the dataset again before applying it.');
    unlock=lockQuestionForm($('#dataset-import-form'));
    if(await applyDataset(draft.preview.request_pack,{guard:()=>state.datasetImport===draft,clearSelection:true,validated:true})){openQuestionManager();toast('Questions imported.');}
  }catch(error){if(state.datasetImport===draft)datasetError(error.message);}finally{unlock();}
}
function sampleDataset(){
  if(state.setupWorkspace?.view!=='question-import')openQuestionImport('sample-dataset');
  const text=JSON.stringify(state.bootstrap.datasets.sample_pack);
  return importRequestPack({name:'sample-dataset.json',size:text.length,text:async()=>text});
}
function openTryExample(index,targetName=null) {
  try{
    datasetEditingAllowed();captureFormDraft();rememberQuestionManagerContext();const item=datasetCases()[index];if(!item)return;
    state.datasetTry={fixture_id:item.fixture_id,revision:state.configRevision,route:state.routeVersion};
    datasetDialog('Try one example',`<form id="dataset-try-form"><div class="dialog-body"><p><strong>${escape(item.fixture_id)}</strong></p><p class="hint">Sends this question once to the selected server, then checks the answer${item.scorer==='judge'?' with your configured AI evaluators':''}. No traffic stages or restart commands run.</p><div class="example-check">${selectField('try_target','Target',state.config.targets.map(target=>`<option value="${escape(target.name)}">${escape(target.name)} · ${escape(target.model || 'model needed')}</option>`).join(''))}</div><label class="trial-retention"><input name="save_try_output" type="checkbox" checked><span>Save this trial’s answer and judge reasons</span></label><p class="hint">Save the answer and evaluator reasons in this trial report so you can inspect them. If unchecked, only measurements and results are saved. This does not change what your main run saves.</p><div id="dataset-error" class="error-message" role="alert" hidden></div></div><div class="dialog-footer"><button type="button" class="button" data-action="close-dataset">Cancel</button><button type="submit" class="button primary" ${state.active?'disabled':''}>Send one request</button></div></form>`);
    if(targetName&&state.config.targets.some(target=>target.name===targetName))$('#dataset-try-form').elements.try_target.value=targetName;
  }catch(error){configError(error);}
}
async function tryDatasetExample(event) {
  event.preventDefault();const draft=state.datasetTry;if(!draft||state.active||state.submitting)return;
  try{
    datasetEditingAllowed();if(draft.route!==state.routeVersion||draft.revision!==state.configRevision)throw new Error('Configuration changed. Reopen Try one example.');
    const config=readForm(true).config,target_name=$('#dataset-try-form').elements.try_target.value;
    config.retention=$('#dataset-try-form').elements.save_try_output.checked?'all':'none';
    state.submitting=true;
    const result=await api('/api/runs/try-example',{method:'POST',body:JSON.stringify({config,fixture_id:draft.fixture_id,target_name,api_keys:sessionAPIKeys(config)})});
    setActive(result.id);if(state.datasetTry===draft){closeDatasetDialog();if(draft.route===state.routeVersion)location.hash=linkRun(result.id);else toast('Example run started. Open the active run to inspect it.');}else toast('Example run started. Open the active run to inspect it.');
  }catch(error){if(state.datasetTry===draft)datasetError(error.message);}finally{state.submitting=false;}
}
function currentRequestPlan() {
  const saved=state.requestPreview;
  return !hasJsonChanges()&&saved?.status==='current'&&saved.revision===state.configRevision&&saved.route===state.routeVersion?saved.plan:null;
}
function canStartRun() {
  const pending=state.connectionTestsInFlight>0||(state.modelDiscovery?.status===DISCOVERY.PENDING&&currentDiscovery()===state.modelDiscovery);
  return Boolean(currentRequestPlan())&&!currentSettingErrors().length&&!currentResourceErrors().length&&!state.submitting&&!state.configBusy&&!state.active&&!pending&&tokenizerSetupReady();
}
function renderReviewPassCriteria(config) {
  if(!config?.limits||!state.bootstrap?.checks)return '';
  const labels={first_output_ms:'First output within',latency_ms:'Completion limit',stream_gap_ms:'Stream pause',min_output_tokens_per_second:'Minimum generation rate',max_error_rate:'Errors allowed',min_correctness:'Correct answers',min_samples:'Minimum usable answers'};
  const rows=config.checks.map(id=>{
    if(id==='load'){
      const s=loadSettings(config),criteria=s.pass_criteria;
      const values=Object.entries(loadCriteriaLabels).map(([key,label])=>`${label}: ${criteria[key]==null?'Measure only':number(criteria[key],6)}`);
      if(s.workloads.interference.enabled)values.push(`Maximum allowed slowdown of short answers ${s.workloads.interference.max_slowdown}×`);
      if(s.workloads.stress.enabled)values.push(`Minimum generated output ${s.workloads.stress.min_output_percent}% of long-output cap`);
      return `<article><strong>Load test</strong><p class="hint">${escape(values.join(' · '))}</p></article>`;
    }
    const check=state.bootstrap.checks.find(item=>item.id===id);if(!check?.limit_fields.length)return '';
    const limits=check.limit_fields.map(name=>{
      const value=limitValue(config,check,name);if(value==null)return '';
      return `${labels[name] || human(name)} ${checkSettingValue(name,value)}`;
    }).filter(Boolean);
    const timingFields=id==='first_output'?['first_output_ms']:id==='generation'?['latency_ms','stream_gap_ms','min_output_tokens_per_second']:[];
    if(timingFields.length&&timingFields.every(name=>limitValue(config,check,name)==null))limits.unshift('Measurement only — no timing target; result is inconclusive');
    return limits.length?`<article><strong>${escape(catalogTitle(id))}</strong><p class="hint">${escape(limits.join(' · '))}</p></article>`:'';
  }).filter(Boolean);
  return rows.length?`<section class="review-criteria review-section"><div class="review-section-heading"><h3>Pass criteria</h3><button type="button" class="text-button" data-review-edit="true" data-setup-step="2">Edit criteria</button></div><div class="plan-rows">${rows.join('')}</div></section>`:'';
}
function renderCorrectnessHistory(config,plan) {
  return (plan.correctness_history || []).filter(row=>row.status==='warning').map(row=>{
    const index=(config?.request_pack?.cases || []).findIndex(item=>item.fixture_id===row.case_id);
    const links=(row.failed_request_ids || []).map((id,i)=>`<a href="${linkRun(row.run_id)}/requests/${encodeURIComponent(id)}">Failed answer ${i+1}</a>`).join(' · ');
    return `<section class="notice warning"><p>${escape(row.message)}</p><p>${links}</p>${index>=0?`<button type="button" class="button small" data-action="try-example" data-case-index="${index}" data-try-target="${escape(row.target)}">Try one</button>`:''}</section>`;
  }).join('');
}
function renderArrivalHistory(plan) {
  const rows=(plan.arrival_history || []).filter(row=>row.run_id&&['observed','warning'].includes(row.status)&&row.message);
  if(!rows.length)return '';
  return `<details class="request-planning arrival-history"><summary>Previous arrival delivery</summary>${rows.map(row=>`<p>${escape(row.message)}${row.run_id?` <a href="${linkRun(row.run_id)}">Open source run</a>`:''}</p>`).join('')}</details>`;
}
let requestPlanTimingDetails={route:null,open:false};
let requestPlanDisclosures={route:null,outer:false,rows:[],checks:[]};
function renderRequestPlan(config=null) {
  const element=$('#request-plan');if(!element)return;
  if(requestPlanTimingDetails.route!==state.routeVersion)requestPlanTimingDetails={route:state.routeVersion,open:false};
  else {const details=element.querySelector?.('.timing-warning-details');if(details)requestPlanTimingDetails.open=details.open;}
  const sameRoute=requestPlanDisclosures.route===state.routeVersion;
  if(!sameRoute)requestPlanDisclosures={route:state.routeVersion,outer:false,rows:[],checks:[]};
  const previousBreakdown=sameRoute?element.querySelector?.('.workload-breakdown'):null;
  if(previousBreakdown){
    requestPlanDisclosures.outer=previousBreakdown.open;
    requestPlanDisclosures.rows=[...(element.querySelectorAll?.('details[data-plan-row][open]')||[])].map(node=>node.dataset.planRow);
    requestPlanDisclosures.checks=[...(element.querySelectorAll?.('details[data-plan-check][open]')||[])].map(node=>node.dataset.planCheck);
  }
  const focused=sameRoute&&element.contains?.(document.activeElement)?document.activeElement?.closest?.('[data-plan-row], [data-plan-check], .workload-breakdown'):null;
  const focusRow=focused?.dataset?.planRow,focusCheck=focused?.dataset?.planCheck,focusOuter=focused?.classList?.contains('workload-breakdown');
  const saved=state.requestPreview,plan=currentRequestPlan();
  if(!config&&$('#run-blueprint')){try{config=readForm(true).config;}catch{}}
  config ||= (plan?saved.config:null) || state.config;
  const history=$('#setup-history');if(history){history.innerHTML=plan?renderArrivalHistory(plan)+renderCorrectnessHistory(config,plan):'';history.hidden=!history.innerHTML;}
  syncRunBlueprint(config,plan);
  const start=$('#start-run');if(start)start.disabled=!canStartRun();
  const checkPlan=$('#checks-plan-summary');if(checkPlan){const text=plan?`${setupPlanCount(plan)}${plan.request_limit!=null&&plan.required_request_limit>plan.request_limit?' · budget is too small for full coverage':''}`:saved?.status==='error'?`Request estimate unavailable: ${saved.error}`:'Updating request estimate…';if(checkPlan.textContent!==text)checkPlan.textContent=text;checkPlan.classList.toggle('budget-warning',Boolean(plan&&plan.request_limit!=null&&plan.required_request_limit>plan.request_limit));}
  const issues=currentSettingErrors().length,planStatus=issues?`${number(issues)} ${issues===1?'setting':'settings'} to fix`:plan?setupPlanCount(plan):saved?.status==='error'&&saved.revision===state.configRevision&&saved.route===state.routeVersion?'Plan unavailable':'Planning…';
  const dock=$('#dock-summary');if(dock&&config){const selected=config.checks?.length || 0;const baselineName=(state.baselines || []).find(item=>item.id===$('#new-run-form')?.elements?.baseline_id?.value)?.name;dock.innerHTML=state.setupStep===3?`<strong>${number(selected)}</strong> ${selected===1?'check':'checks'} <span>·</span> ${escape(sharedLimitsSummary(config))}${baselineName?` <span>·</span> compared with <strong>${escape(baselineName)}</strong>`:''}`:`<strong>${number(selected)}</strong> ${selected===1?'check':'checks'} <span>·</span> ${escape(planStatus)}`;}
  const heading='<div class="review-section-heading"><h3>Traffic</h3><button type="button" class="text-button" data-action="edit-run-limits">Edit limits</button></div>';
  const limits=config?renderPlanBounds(config,'review-limits'):'';
  if(!plan){
    const status=hasJsonChanges()?'Apply or discard JSON changes to confirm the request plan.':saved?.status==='error'?`Request plan unavailable: ${saved.error}`:saved?.status==='pending'?'Updating request plan…':'Request plan stale · updating current settings…';
    element.innerHTML=`<div class="plan-hero">${heading}<p class="hint plan-status">${escape(status)}</p>${limits}${renderSettingIssues()}${saved?.status==='error'&&!hasJsonChanges()?'<button type="button" class="button small" data-action="preview-pack">Retry request plan</button>':''}</div>`;return;
  }
  const unknownWindows=(plan.load_warnings||[]).filter(warning=>warning.kind==='context_window_unknown'&&!warning.blocking);
  const count=setupPlanCount(plan);
  const evaluator=plan.evaluator || {},needed=plan.required_request_limit;
  const raise=plan.request_limit!=null&&Number.isInteger(needed)&&needed>plan.request_limit;
  const evaluatorScope='AI judge calls run separately from the target request budget and send cases and generated answers to each judge.';
  const explained=new Set([...(plan.load_warnings||[]),...(plan.time_warnings||[]),...(plan.request_warnings||[]),...(plan.resource_warnings||[]),...(plan.concurrency_warnings||[])].map(item=>item.msg));
  for(const row of [...(plan.arrival_history||[]),...(plan.correctness_history||[])])explained.add(row.message);
  const warnings=[...new Set([...(evaluator.readiness_errors || []),...(plan.warnings || [])])].filter(warning=>(!evaluator.active||warning!==evaluatorScope)&&!explained.has(warning));
  const filled=plan.request_limit==null?0:Math.min(100,(plan.planned_total ?? plan.known_total ?? 0)/plan.request_limit*100);
  const breakdown=plan.planned_target_counts?`Requests by endpoint: ${escape(planTargetCounts(plan.planned_target_counts))}`
    :plan.known_target_counts?`Known planned requests by endpoint: ${escape(planTargetCounts(plan.known_target_counts))}, plus adaptive work`
    :plan.planned_per_target==null?`${number(plan.known_per_target)} known planned requests per endpoint, plus adaptive work`
    :`${plan.count_kind==='estimate'?'About ':''}${number(plan.planned_per_target)} requests per endpoint`;
  element.innerHTML=`<div class="plan-hero${raise?' is-over':''}">${heading}<p class="plan-total">${escape(count)}</p>${plan.request_limit==null?'':`<div class="plan-ceiling${plan.count_kind==='exact'||plan.count_kind==='estimate'?'':' adaptive'}" aria-hidden="true"><span style="width:${raise?100:filled.toFixed(1)}%"></span></div>`}${limits}${unknownWindows.map(warning=>renderLoadContextNotice(config,warning)).join('')}${renderSettingIssues([...localSettingWarnings(),...(plan?.load_warnings||[])],'warning')}${renderPlanTime(plan)}${renderSettingIssues()}${warnings.map(warning=>notice(warning,'warning')).join('')}</div><div class="plan-flight">${evaluator.active?`<div class="review-evaluator"><p>Up to ${number(evaluator.call_upper_bound)} evaluator calls after target traffic · ${number(evaluator.judge_count)} ${evaluator.judge_count===1?'evaluator':'evaluators'}.</p><p class="hint">Questions, expected answers and model answers go to every configured evaluator. These calls have separate limits.</p>${config?.judging?.judges?.length?`<ul class="review-evaluator-targets">${config.judging.judges.map(judge=>`<li><strong>${escape(judge.model || 'Model needed')}</strong> · ${escape(judge.url || 'Endpoint URL needed')}</li>`).join('')}</ul>`:''}</div>`:''}<details class="request-planning workload-breakdown"><summary>Request breakdown</summary><p class="hint">${breakdown}. Time and request limits can leave checks unfinished.</p>${Object.keys(plan.target_quotas || {}).length?`<h4>Endpoint request budgets</h4><ul class="review-quotas">${Object.entries(plan.target_quotas).map(([name,quota])=>`<li>${escape(name)}: up to ${number(quota)} requests</li>`).join('')}</ul>`:''}${renderCheckPlan(config,plan)}</details></div>${renderReviewPassCriteria(config)}`;
  const timingDetails=element.querySelector?.('.timing-warning-details');
  if(timingDetails)timingDetails.open=requestPlanTimingDetails.open;
  else requestPlanTimingDetails.open=false;
  const checkBreakdown=element.querySelector?.('.workload-breakdown');if(checkBreakdown)checkBreakdown.open=requestPlanDisclosures.outer;
  const rows=new Set(requestPlanDisclosures.rows),checks=new Set(requestPlanDisclosures.checks);
  for(const node of [...(element.querySelectorAll?.('details[data-plan-row]')||[]),...(element.querySelectorAll?.('details[data-plan-check]')||[])]){
    node.open=node.dataset.planRow?rows.has(node.dataset.planRow):checks.has(node.dataset.planCheck);
    if(node.dataset.planRow&&node.dataset.planRow===focusRow||node.dataset.planCheck&&node.dataset.planCheck===focusCheck)node.querySelector('summary')?.focus({preventScroll:true});
  }
  const presentRows=new Set([...(element.querySelectorAll?.('details[data-plan-row]')||[])].map(node=>node.dataset.planRow));
  const presentChecks=new Set([...(element.querySelectorAll?.('details[data-plan-check]')||[])].map(node=>node.dataset.planCheck));
  requestPlanDisclosures.rows=requestPlanDisclosures.rows.filter(id=>presentRows.has(id));
  requestPlanDisclosures.checks=requestPlanDisclosures.checks.filter(id=>presentChecks.has(id));
  if(focusOuter)checkBreakdown?.querySelector('summary')?.focus({preventScroll:true});
}
function scheduleRequestPlan() {
  if(state.planTimer!==null){clearTimeout(state.planTimer);state.planTimer=null;}
  if(!$('#request-plan')||!$('#new-run-form')||hasJsonChanges()||state.submitting)return;
  const revision=state.configRevision,route=state.routeVersion;
  state.planTimer=setTimeout(async()=>{
    state.planTimer=null;
    if(revision!==state.configRevision||route!==state.routeVersion||!$('#new-run-form')||hasJsonChanges()||state.submitting)return;
    try{await refreshRequestPreview(undefined,{draft:true});}catch{}
  },300);
}
function renderRequestPreview() {
  syncInlineErrors();
  renderRequestPlan();
  try{const config=readForm(true).config;syncLoadDisplay(config);updateCorrectnessExecution(config);}catch{}
  const element=$('#request-pack-preview');if(!element)return;
  if(state.config?.request_source!=='request_pack'){element.innerHTML='';return;}
  const expanded=element.querySelector?.('.request-planning')?.open || false;
  const saved=state.requestPreview;
  const status=!hasJsonChanges()&&saved && saved.revision===state.configRevision && saved.route===state.routeVersion?saved.status:'stale';
  const packRevision=saved?.packRevision ?? saved?.revision;
  const packStatus=status==='current'&&packRevision!==state.configRevision?'stale':status;
  const preview=saved?.data;
  const cases=preview?.cases?.length?preview.cases:(saved?.config?.request_pack?.cases || []).map(item=>({...item,input_chars:questionChars(item),images:item.messages.reduce((total,message)=>total+imageCount(message),0),requested:{max_tokens:item.max_tokens,options:item.options},effective:null}));
  const labels={pending:'Updating preview…',current:'Preview current',stale:'Preview stale · refresh to see the current plan',error:'Preview failed · current plan is unconfirmed'};
  element.innerHTML=`<details class="request-planning" ${expanded?'open':''}><summary>Dataset request details <span class="dim">· ${labels[packStatus]}</span></summary><div class="pack-preview-heading"><p class="hint" role="status">${labels[packStatus]}</p><button class="text-button" type="button" data-action="preview-pack" ${status==='pending'?'disabled':''}>Refresh preview</button></div>${preview?`<p class="hint">${preview.active?`Consumers: ${preview.consumers.map(escape).join(', ')} · ${number(preview.quiet_requests)} requests sent one at a time`:'Pack inactive. Select correctness or capacity to exercise it.'}</p>${!preview.active?'<button class="text-button" type="button" data-action="select-pack-tests">Choose tests</button>':''}<p class="hint">Pack requests per target: ${number(preview.planned_requests_per_target)} · run request cap: ${number(preview.request_cap)} · target quotas: ${Object.entries(preview.per_target_request_quota || {}).map(([key,value])=>`${escape(key)} ${number(value)}`).join(', ')}</p><p class="hint">${number(preview.unique_effective_requests)} unique effective requests · ${number(preview.repeated_requests_per_target)} repeats per target.</p>${renderJudgingPreview(preview.judging)}${(preview.warnings || []).filter(w=>w!=='AI judging runs after target traffic. Messages (without images), golden answers and generated answers are sent to every configured judge.').map(w=>notice(w,'warning')).join('')}<details class="pack-preview-details"><summary>Effective request settings and stage allocations${packStatus!=='current'?' · previous preview':''}</summary><div class="pack-preview-scroll">${cases.map(item=>{const source=(saved.packConfig || saved.config)?.request_pack?.cases.find(c=>c.fixture_id===item.fixture_id);return `<article class="pack-case"><h3>${escape(item.fixture_id)}</h3><p class="hint">${number(item.input_chars)} input characters${item.images?` · ${imagesLabel(item.images)}`:''} · weight ${number(item.weight,4)} · ${escape(answerCheckLabel(item))}</p><p class="hint">Output cap: requested ${item.requested?.max_tokens==null?'inherited':number(item.requested.max_tokens)} → effective ${item.effective?`${number(item.effective.max_tokens)} tokens · ${item.effective.stream?'streaming':'non-streaming'} · deadline ${elapsed(item.effective.request_timeout_seconds)}`:'inactive; select a consumer to calculate settings'}</p><details><summary>Assertion and request options</summary><pre>${escape(JSON.stringify({expected:source?.expected,rubric:source?.rubric,schema:source?.schema,must_not_contain:item.must_not_contain ?? source?.must_not_contain,requested_options:item.requested?.options,effective_options:item.effective?.options},null,2))}</pre></details></article>`;}).join('')}${(preview.stages || []).map(stage=>`<article class="pack-case"><h3>${number(stage.rate_rps,2)} requests/s · ${number(stage.planned)} planned</h3><p class="hint">${Object.entries(stage.counts || {}).map(([key,value])=>`${escape(key)}: ${number(value)}`).join(' · ')}</p></article>`).join('')}</div></details>`:''}</details>${status==='error'?notice(saved.error,'error'):''}`;
}
async function refreshRequestPreview(snapshot,{draft=false}={}) {
  assertAppliedConfig();
  if(state.planTimer!==null){clearTimeout(state.planTimer);state.planTimer=null;}
  const version=state.routeVersion,revision=state.configRevision,sequence=++state.previewSequence;
  const payload=readForm(true),config=clone(snapshot || payload.config);
  if(payload.mode==='cold-start')config.restart_target=payload.restart_target;
  state.requestPreview={...state.requestPreview,status:'pending',revision,route:version};renderRequestPreview();
  try{
    const localErrors=localSettingErrors(config);
    if(localErrors.length)throw Object.assign(new Error(localErrors[0].msg),{errors:localErrors});
    const result=await api(draft?'/api/config/draft':'/api/config/preview',{method:'POST',body:JSON.stringify(config)});
    if(version!==state.routeVersion||revision!==state.configRevision||sequence!==state.previewSequence)throw new Error('Configuration changed during preview. Refresh the current settings before running.');
    assertAppliedConfig();
    const previous=state.requestPreview;
    state.requestPreview={status:'current',revision,route:version,plan:result.request_plan,config:result.config,
      data:draft?previous?.data:result.request_pack_preview,
      packRevision:draft?(previous?.packRevision ?? -1):revision,
      packConfig:draft?previous?.packConfig:result.config};renderRequestPreview();
    return result;
  }catch(error){
    if(version===state.routeVersion&&revision===state.configRevision&&sequence===state.previewSequence){state.requestPreview={...state.requestPreview,status:'error',error:error.message,errors:error.errors||[]};renderRequestPreview();}
    throw error;
  }
}
function changeRequestSource(source,{remove=false}={}) {
  try{
    assertAppliedConfig();
    captureFormDraft();state.config.request_source=source;if(remove)state.config.request_pack=null;
    configChanged();resetJsonDraft();refreshQuestionSetupSummary();updateBounds();
    $(`[name="request_source"][value="${source}"]`)?.focus({preventScroll:true});
  }catch(error){configError(error);}
}
function syncSetupIdentity() {
  const element=$('#setup-context'),form=$('#new-run-form');if(!element||!form)return;
  const model=form.elements.model.value.trim(),url=form.elements.url.value.trim();
  element.hidden=state.setupStep!==2||state.configView==='json';
  element.innerHTML=`<div><span class="context-label">Testing</span><strong>${escape(model || 'Choose a model')}</strong><span class="context-endpoint">${escape(url)}</span>${state.config.targets.length>1?`<span>+ ${state.config.targets.length-1} more endpoints</span>`:''}</div><button type="button" class="text-button" data-setup-step="1">Edit connection</button>`;
}
function syncSetupStep({focus=false}={}) {
  if(!$('#setup-panel-1'))return;
  const step=state.setupStep;
  const titles=['Point Giraffe at an endpoint.','Set limits and choose checks.','Ready for launch.'];
  const heading=$('#setup-title');if(heading)heading.textContent=titles[step-1];
  const connectHint=discoveryOnly($('#new-run-form'))?'Paste your model server’s address. Connect lists models without sending an inference request.':'Paste your model server’s address. Giraffe sends one tiny request to check it.';
  const lede=$('#setup-lede');if(lede)lede.textContent=[connectHint,'Pick what to test. Each check sends a limited number of requests.','Nothing is sent until you press Launch. You can stop at any time.'][step-1];
  syncSetupIdentity();
  const blueprint=$('#run-blueprint');if(blueprint)blueprint.hidden=step!==2&&state.configView!=='json';
  for(const panel of $$('[data-setup-panel]'))panel.hidden=Number(panel.dataset.setupPanel)!==step;
  for(const button of $$('.setup-stepper [data-setup-step]')){
    const index=Number(button.dataset.setupStep);
    button.classList.toggle('is-current',index===step);button.classList.toggle('is-complete',index<step);
    if(index===step)button.setAttribute('aria-current','step');else button.removeAttribute('aria-current');
  }
  const json=state.configView==='json';
  const next=$('[data-action="setup-next"]'),back=$('[data-action="setup-back"]');
  const needsModel=step===1&&!$('#new-run-form')?.elements.model.value.trim();
  next.hidden=!json&&step===3;next.innerHTML=json?'Return to setup':`${state.returnToReview?'Return to review':step===2?'Review run':'Choose checks'} ${icon('arrow')}`;
  next.disabled=state.submitting||hasJsonChanges()||(!json&&(needsModel||!tokenizerSetupReady()));back.hidden=step===1||json;back.disabled=state.submitting||hasJsonChanges();
  $('#start-run').hidden=step!==3||json;$('#start-run').disabled=!canStartRun();
  const navigationHint=$('#setup-navigation-hint');navigationHint.textContent=step===3?'Press ⌘↵ to launch. You can stop at any time.':!json&&needsModel?'Connect to your server or enter a model name to continue.':'';navigationHint.hidden=step!==3&&(json||!needsModel);
  const tools=$('.configuration-tools');if(tools)tools.hidden=step!==3&&!json;
  const runSummary=$('#run-bar-summary');if(runSummary)runSummary.hidden=true;
  $('.new-run-layout')?.classList.toggle('connecting',step===1&&!json);
  $('.new-run-layout')?.classList.toggle('configuring',step===2||json);
  if(focus){const target=step===3?$('#setup-title'):step===2?$('#test-selection h2'):$(`[data-setup-panel="${step}"] h2`);if(step!==2)target?.setAttribute('tabindex','-1');target?.focus({preventScroll:true});window.scrollTo?.({top:0,left:0,behavior:'instant'});}
}
function revealSetupStep(step,{focus=false}={}) {
  state.setupStep=step;if(step===3)state.returnToReview=false;
  if($('#config-panel-form')){state.configView='form';syncConfigView();}
  syncSetupStep({focus});
}
function validateSetupChecks() {
  const config=readForm(true).config;
  if(currentSettingErrors().length){focusFirstSettingError();throw new Error(currentSettingErrors()[0].msg);}
  if(!config.checks.length){state.catalogueFilter='all';syncTestControls();$('#check-search')?.focus();throw new Error('Select at least one check before reviewing the run.');}
  readForm(false);
  if(config.request_source==='request_pack'&&questionSourceOwner(config)){
    if(!config.request_pack?.cases?.length){revealQuestionEditor(config);$('[data-action="manage-questions"]')?.focus();throw new Error('Add a question or choose built-in examples before continuing.');}
    if(questionSourceOwner(config)!=='knee'&&config.request_pack.cases.some(item=>item.scorer==='judge')&&!judgesReady(config)){focusSetting('judging');throw new Error('Set up the AI evaluator before reviewing questions that need an AI answer check.');}
  }
}
function supersedeSetupIntents(){state.setupNavigationSequence++;pendingTimeoutSetting=null;}
function beginSetupIntent(){
  supersedeSetupIntents();
  const seq=state.setupNavigationSequence,route=state.routeVersion,hash=location.hash,revision=state.configRevision;
  return {current:()=>seq===state.setupNavigationSequence&&route===state.routeVersion&&hash===location.hash&&revision===state.configRevision};
}
function navigateSetup(step) {
  if(state.setupWorkspace||state.submitting||step<1||step>3)return;
  const error=$('#form-error');if(error)error.hidden=true;
  try{
    assertAppliedConfig();
    if(state.configView==='json'){revealSetupStep(state.setupStep,{focus:true});return;}
    if(step>state.setupStep){
      for(let index=state.setupStep;index<step;index++){
        if(!validateRunForm($('#new-run-form'),index))return;
        if(index===1&&!tokenizerSetupReady()){scheduleTokenizerSelection({immediate:true});($('#new-run-form')?.elements.tokenizer_custom||$('#field-tokenizer'))?.focus();return;}
        if(index===2){
          revealSetupStep(2);
          if($('#request-plan')&&!currentRequestPlan()&&!currentSettingErrors().length){
            captureFormDraft();const intent=beginSetupIntent();
            refreshRequestPreview(undefined,{draft:true}).then(()=>{if(intent.current())navigateSetup(step);}).catch(problem=>{if(intent.current()){focusFirstSettingError(problem);if(error){error.textContent=problem.message;error.hidden=false;}}});return;
          }
          validateSetupChecks();
        }
      }
    }
    supersedeSetupIntents();
    captureFormDraft();
    revealSetupStep(step,{focus:true});updateBounds();
  }catch(problem){focusFirstSettingError(problem);if(error){error.textContent=problem.message;error.hidden=false;}else configError(problem);}
}
function setupPlanCount(plan) {
  if(plan.request_count_label==='Unknown'&&plan.rows?.some(row=>row.id==='knee'))return 'Request count depends on measured throughput';
  if(plan.request_count_label!=null){
    const label=plan.request_count_label;
    if(label==='Unknown')return 'Requests depend on response time';
    if(plan.count_kind==='bounded'){
      const scheduled=label.replace(/^Unknown \+ /,'');
      return `${scheduled} ${scheduled.startsWith('≈')?'expected requests':'known planned requests'} + adaptive checks`;
    }
    return `${label} ${plan.count_kind==='exact'&&plan.planned_total===1?'request':'requests'}${plan.count_kind==='exact'?' planned':''}`;
  }
  return plan.count_kind==='exact'?`${number(plan.planned_total)} ${plan.planned_total===1?'request':'requests'} planned`:plan.count_kind==='estimate'?`About ${number(plan.planned_total)} requests`:`${number(plan.known_total)} known planned requests + adaptive checks`;
}
function renderReviewScope(payload) {
  const config=payload.config,targets=config.targets || [],questionChecks=config.checks.filter(id=>['correctness','load','knee'].includes(id)),usesQuestions=questionChecks.length>0;
  const usesPack=usesQuestions&&config.request_source==='request_pack',cases=config.request_pack?.cases || [];
  const mixedSources=usesPack&&config.checks.some(id=>!['correctness','load','knee','gpu'].includes(id));
  const source=usesQuestions?(usesPack?`Your questions · ${number(cases.length)} saved ${cases.length===1?'question':'questions'}${mixedSources?` for ${questionChecks.map(catalogTitle).join(' and ')}. Other checks use generated requests.`:''}`:config.custom_fixtures?'Custom fixtures':'Built-in examples'):'';
  const baseline=payload.baseline_id?state.baselines.find(item=>item.id===payload.baseline_id):null;
  const comparison=payload.baseline_id?`Compare with saved run: ${baseline?.name || payload.baseline_id}`:'';
  const problems=[];
  if(targets.some(target=>!target.url?.trim()||!target.model?.trim()))problems.push({msg:'Enter an endpoint URL and model for every target.',fields:['targets.0.url','targets.0.model']});
  if(!config.checks.length)problems.push({msg:'Select at least one check.',fields:['checks']});
  if(usesPack&&!cases.length)problems.push({msg:'Add a question or choose built-in examples.',fields:['request_pack']});
  if(usesPack&&questionSourceOwner(config)!=='knee'&&cases.some(item=>item.scorer==='judge')&&!judgesReady(config))problems.push({msg:'Configure the AI evaluator for questions that need it.',fields:['judging']});
  const restart=payload.mode==='cold-start'?targets.find(target=>target.name===payload.restart_target):null;
  return `<section class="review-section" id="review-endpoints"><div class="review-section-heading"><h3>${targets.length===1?'Endpoint':'Endpoints'}</h3><button type="button" class="text-button" data-review-edit="true" data-setup-step="1">Edit connection</button></div><ul class="review-targets">${targets.map(target=>`<li>${targets.length>1?`<strong>${escape(target.name)}</strong>`:''}<dl class="review-identity"><div><dt>Model</dt><dd>${escape(target.model || 'Model needed')}</dd></div><div><dt>URL</dt><dd class="review-endpoint-url">${escape(target.url || 'Endpoint URL needed')}</dd></div>${target.starting_gpu_memory?`<div><dt>GPU limit</dt><dd>${escape(target.starting_gpu_memory.max_mib)} MiB per device before testing · ${escape(target.starting_gpu_memory.devices.join(', '))}</dd></div>`:''}${target.deployment?.expected_placement?`<div><dt>Placement</dt><dd>${escape(expectedPlacements[target.deployment.expected_placement])} expected · ${escape(modelServers()[target.deployment.discovery]||target.deployment.discovery)}</dd></div>`:''}</dl></li>`).join('')}</ul></section><section class="review-section" id="review-checks"><div class="review-section-heading"><h3>Checks</h3><button type="button" class="text-button" data-review-edit="true" data-setup-step="2">Edit checks</button></div><ul class="review-check-names">${config.checks.length?config.checks.map(id=>`<li>${escape(catalogTitle(id))}</li>`).join(''):'<li>No checks selected</li>'}</ul>${config.checks.includes('knee')?`<p class="hint">Knee discovery chooses concurrency automatically. ${escape(kneeSummary(config))}.</p>`:''}${source?`<p class="hint review-question-source">${escape(source)}</p>`:''}</section><section class="review-section review-compare" id="review-compare"><div class="review-section-heading"><h3>Compare with</h3>${state.baselines?.length?`<button type="button" class="text-button" data-action="choose-baseline">${payload.baseline_id?'Change':'Choose baseline'}</button>`:''}</div>${comparison?`<p class="hint review-baseline">${escape(comparison)}</p><p class="hint">Results will show what changed since that run.</p>`:state.baselines?.length?`<p class="hint">Not compared. Choose a saved baseline to see what changed since that run.</p>`:'<p class="hint">No baselines yet. After a run, open its results and press <strong>Save as reference baseline</strong>. You can then compare later runs against it here.</p>'}</section>${renderSettingIssues(problems,'warning')}${payload.mode==='cold-start'?notice(restart?.restart_command?.length?`Restart ${restart.name} before testing. This runs its configured restart command.`:'Restart selected, but no restart command is configured for that endpoint. Use the running server or configure a restart command.','warning'):''}`;
}
function browseCheckIntent(category) {
  if(!checkGroups.some(group=>group.id===category))return;
  state.catalogueFilter='all';state.catalogueCategory=category;state.catalogueSearch='';
  const search=$('#check-search');if(search)search.value='';
  syncTestControls();
}
// Endpoints already tested from this machine, one click from being tested again.
function renderRecentEndpoints() {
  const seen=new Map();
  for(const run of state.runs || [])for(const target of run.targets || [])if(target.url&&target.model&&!seen.has(`${target.url} ${target.model}`))seen.set(`${target.url} ${target.model}`,{...target,outcome:runOutcome(run)});
  const recent=[...seen.values()].slice(0,3);
  if(!recent.length)return '';
  return `<div class="start-row recent-endpoints"><span class="start-label">Recent</span><div class="recent-list">${recent.map(target=>{let host=target.url;try{host=new URL(target.url).host;}catch{}return `<button type="button" data-action="recent-endpoint" data-url="${escape(target.url)}" data-model="${escape(target.model)}" title="${escape(target.url)}"><span class="status-spot ${escape(target.outcome)}" aria-hidden="true"></span><span class="recent-model">${escape(target.model)}</span><span class="recent-host">${escape(host)}</span></button>`;}).join('')}</div></div>`;
}
// Telemetry parsing follows the metrics source; a form edit that moves it never keeps another server's profile.
// Remembers the form target's authoritative profile (whole-config loads, Quick fill) per scrape URL; typing records nothing.
const metricsProfiles=new Map();
// One pending choice for the active server; an explicit exporter retains its own profile.
let quickFill=null;
// The URL the runner scrapes (telemetry._scrape_runtime), as its HTTP client normalizes it: metrics_url, else the server origin's /metrics.
// An explicit metrics_url is compared as HTTPX requests it (httpx._urlparse): origin normalized, literal ./.. segments
// dropped (never %2E), characters outside its path/query safe sets UTF-8 percent-encoded, existing %XX kept, fragment dropped.
const httpxQuote=(text,unsafe)=>text.replace(/%[0-9A-Fa-f]{2}|./gsu,c=>c.length===3||/^[\x21-\x7e]$/.test(c)&&!unsafe.includes(c)?c:encodeURIComponent(c));
function httpxRequestPath(explicit) {
  const rest=explicit.replace(/^[a-z][a-z0-9+.-]*:\/\/[^/?#]*/i,'').split('#')[0],q=rest.indexOf('?'),out=[];
  for(const part of (q<0?rest:rest.slice(0,q)).split('/'))if(part==='..'){if(out.length&&!(out.length===1&&out[0]===''))out.pop();}else if(part!=='.')out.push(part);
  const path=httpxQuote(out.join('/'),'"<>`{}');
  return `${path.startsWith('/')?path:`/${path}`}${q<0?'':`?${httpxQuote(rest.slice(q+1),'"<>')}`}`;
}
function metricsSource(target) {
  const explicit=String(target?.metrics_url || '').trim(),raw=String(target?.url || '').trim();
  try{return explicit?`${new URL(explicit).origin}${httpxRequestPath(explicit)}`:`${new URL(raw).origin}/metrics`;}
  catch{return explicit || raw;}
}
function rememberMetricsProfiles(targets) {const target=targets?.[0];if(target)metricsProfiles.set(metricsSource(target),target.metrics_profile || 'unknown');}
// Session memory first, then the newest run on the same source: its target with this url and model, else its agreed
// profile, else auto-detect ('unknown' recorded there means auto-detect ran again).
function knownMetricsProfile(target) {
  const source=metricsSource(target),url=String(target?.url || '').trim(),model=String(target?.model || '').trim();
  if(metricsProfiles.has(source))return metricsProfiles.get(source);
  for(const run of state.runs || []){
    const matches=(run.targets || []).filter(past=>metricsSource(past)===source);if(!matches.length)continue;
    const exact=matches.find(past=>String(past.url || '').trim()===url&&String(past.model || '').trim()===model),profiles=new Set(matches.map(past=>past.metrics_profile || 'unknown'));
    return exact?exact.metrics_profile || 'unknown':profiles.size===1?[...profiles][0]:'unknown';
  }
  return 'unknown';
}
function quickFillFor(target) {return quickFill?.source===metricsSource({url:target?.url})?quickFill:null;}
function declaredEngine(target) {
  const discovery=target?.deployment?.discovery;
  return quickFillEngines().find(engine=>engine.discovery===discovery&&discovery
    ||!target?.metrics_url&&engine.metrics_profiles.includes(target?.metrics_profile))?.id;
}
function resolvedMetricsProfile(previous,next) {
  const selected=!String(next.metrics_url || '').trim()&&quickFillFor(next);
  const sameSource=metricsSource(previous)===metricsSource(next),current=previous.metrics_profile || 'unknown';
  // Restore only the exporter this pending choice displaced, not an older implicit profile in session memory.
  if(String(next.metrics_url || '').trim()&&!String(previous.metrics_url || '').trim())
    if(quickFillFor(previous)?.exporter?.source===metricsSource(next))return quickFillFor(previous).exporter.profile;
  return selected?selected.profile:sameSource?current:knownMetricsProfile(next);
}
function retargetMetricsProfile(previous,next,profile=null) {
  profile ||= resolvedMetricsProfile(previous,next);
  if(profile!==(next.metrics_profile || 'unknown'))next.metrics_profile=profile;
}
function useRecentEndpoint(url,model) {
  try {
    assertAppliedConfig();const form=$('#new-run-form');
    form.elements.url.value=url;form.elements.url.setCustomValidity('');form.elements.model.value=model;form.elements.model.setCustomValidity('');
    quickFill=null;state.autoModel=null;invalidateModelDiscovery();
    // A Recent pick selects a saved target: on the source the form will scrape, its recorded profile wins (history, not memory).
    const trimmed=value=>String(value || '').trim(),saved=(state.runs || []).flatMap(run=>run.targets || []).find(past=>trimmed(past.url)===trimmed(url)&&trimmed(past.model)===trimmed(model));
    const forced=saved&&metricsSource(saved)===metricsSource({url,metrics_url:form.elements.metrics_url?.value})?saved.metrics_profile || 'unknown':null;
    captureFormDraft({metricsProfile:forced,remember:false});configChanged();updateBounds();
    $('[data-action="test-connection"]')?.focus();
  }catch(error){configError(error);}
}
const quickFillEngines=()=>state.bootstrap.engines.filter(engine=>!engine.quick_fill_omitted);
function useRuntimeShortcut(runtime) {
  const engine=quickFillEngines().find(item=>item.name===runtime);if(!engine)return;
  const url=`http://localhost:${engine.default_port}/v1`;
  try {
    assertAppliedConfig();const form=$('#new-run-form');captureFormDraft();
    const current=state.config?.targets?.[0] || {},previousEngine=quickFillFor(current)?.engine || declaredEngine(current);
    const urlChanged=form.elements.url.value.trim()!==url;
    const serverChanged=urlChanged||Boolean(previousEngine&&previousEngine!==engine.id);
    const resolved=resolvedMetricsProfile(current,{...current,url,metrics_url:null});
    const profile=engine.quick_fill_sets_profile?engine.metrics_profiles[0]
      :engine.metrics_profiles.includes(resolved)?resolved:'unknown';
    quickFill={source:metricsSource({url}),engine:engine.id,profile,exporter:quickFillFor({url})?.exporter};
    const metricsProfile=form.elements.metrics_url?.value.trim()?null:profile;
    if(!serverChanged&&(!metricsProfile||current.metrics_profile===metricsProfile))return;
    if(serverChanged){
      form.elements.url.value=url;form.elements.url.setCustomValidity('');
      clearAPIKey();updateAPIKeySummary();
      if(state.autoModel&&form.elements.model.value===state.autoModel)form.elements.model.value='';
      state.autoModel=null;invalidateModelDiscovery();
    }
    captureFormDraft({metricsProfile});
    configChanged();updateBounds();
    form.elements.url.focus();
  }catch(error){configError(error);}
}
function tokenizerChoice() {
  const form=$('#new-run-form'),mode=form?.elements.tokenizer?.value || 'auto';
  return mode==='custom'?(form.elements.tokenizer_custom?.value || '').trim():mode;
}
function tokenizerSelectionKey() {
  const form=$('#new-run-form'),token_id=tokenizerChoice();
  return form?.elements.tokenizer?.value==='custom'&&token_id?JSON.stringify({token_id}):null;
}
function currentTokenizerSelection() {
  const key=tokenizerSelectionKey(),result=state.tokenizerSelection;
  return key&&result?.key===key&&result.route===state.routeVersion?result:null;
}
function tokenizerSetupReady() {
  return $('#new-run-form')?.elements.tokenizer?.value!=='custom'||Boolean(tokenizerChoice())&&currentTokenizerSelection()?.status==='ready';
}
function renderTokenizerSelection() {
  const node=$('#tokenizer-status');if(!node)return;
  const result=currentTokenizerSelection(),empty=$('#new-run-form')?.elements.tokenizer?.value==='custom'&&!tokenizerChoice();
  node.textContent=empty?'Enter a tokenizer name, or pick Automatic.':['pending','error'].includes(result?.status)?result.message:'';
  node.className=!empty&&result?.status==='error'?'notice error':'hint';
  node.hidden=!node.textContent;
  syncSetupStep();
}
function scheduleTokenizerSelection({immediate=false}={}) {
  const key=tokenizerSelectionKey();if(hasJsonChanges())return;
  if(key&&currentTokenizerSelection())return;
  clearTimeout(state.tokenizerTimer);
  const sequence=state.tokenizerSequence=(state.tokenizerSequence || 0)+1,route=state.routeVersion;
  state.tokenizerSelection=key?{key,route,status:'pending',message:'Resolving and loading tokenizer… Files download here if needed.'}:null;
  renderTokenizerSelection();
  if(key)state.tokenizerTimer=setTimeout(()=>resolveTokenizerSelection(key,sequence,route),immediate?0:500);
}
async function resolveTokenizerSelection(key,sequence,route) {
  if(!key||sequence!==state.tokenizerSequence||route!==state.routeVersion||key!==tokenizerSelectionKey())return;
  const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),state.bootstrap.tokenizer_setup_timeout_seconds*1000);
  try{
    const result=await api('/api/targets/tokenizer',{method:'POST',body:key,signal:controller.signal});
    if(sequence!==state.tokenizerSequence||route!==state.routeVersion||key!==tokenizerSelectionKey())return;
    state.tokenizerSelection={...result,key,route};
    renderTokenizerSelection();
  }catch(error){
    if(sequence!==state.tokenizerSequence||route!==state.routeVersion||key!==tokenizerSelectionKey())return;
    state.tokenizerSelection={key,route,status:'error',message:controller.signal.aborted?'Tokenizer check timed out. Edit the Token ID or pick Automatic.':error.message};renderTokenizerSelection();
  }finally{clearTimeout(timeout);}
}
const expectedPlacements={gpu:'Full GPU',partial:'Partial GPU',cpu:'CPU only'};
const modelServers=()=>({none:'Not set',...Object.fromEntries(state.bootstrap.engines.filter(engine=>engine.discovery).map(engine=>[engine.discovery,engine.name]))});
function choiceOptions(choices,selected) {
  // A saved value this page does not know stays selected instead of being replaced.
  return Object.entries(selected in choices?choices:{...choices,[selected]:selected}).map(([value,label])=>`<option value="${escape(value)}" ${value===selected?'selected':''}>${escape(label)}</option>`).join('');
}
function startingGpuMemory(form) {
  const raw=form?.elements.max_starting_gpu_memory_mib?.value.trim() || '';
  const devices=form?.elements.gpu_devices?.value.trim() || '';
  if(!raw&&!devices)return null;
  // Keep partial edits visible across setup steps. Only both blanks turn the check off.
  return {max_mib:/^\d+$/.test(raw)&&Number.isSafeInteger(Number(raw))?Number(raw):raw,
    devices:devices.split(',').map(id=>id.trim())};
}
function discoveryOnly(form) {
  return Boolean(startingGpuMemory(form)||state.config?.targets?.slice(1).some(target=>target.starting_gpu_memory));
}
function modelDiscoveryKey() {
  const form=$('#new-run-form');if(!form)return null;
  return JSON.stringify({url:form.elements.url.value.trim(),model:form.elements.model.value.trim() || null,
    api_key_env:form.elements.api_key_env?.value.trim() || null,headers_env:state.config?.targets?.[0]?.headers_env || {},
    deployment:{discovery:form.elements.runtime_discovery?.value || state.config?.targets?.[0]?.deployment?.discovery || 'none'},
    ca_bundle:state.config?.ca_bundle || null,proxy:state.config?.proxy || null,request_options:state.config?.request_options || {}});
}
function currentDiscovery(){
  const d=state.modelDiscovery;
  return d?.key===modelDiscoveryKey()&&(d.status!==DISCOVERY.PENDING||d.route===state.routeVersion)?d:null;
}
function invalidateModelDiscovery() {
  state.modelDiscoverySequence++;state.modelDiscovery=null;renderModelDiscovery();scheduleTokenizerSelection();
}
function renderModelDiscovery() {
  const status=$('#model-discovery-status'),button=$('[data-action="test-connection"]');
  if(!status||!button)return;
  if(state.modelDiscovery?.status===DISCOVERY.PENDING&&state.modelDiscovery.route!==state.routeVersion)state.modelDiscovery=null;
  const discovery=currentDiscovery();
  const model=$('#new-run-form')?.elements.model.value.trim();
  button.disabled=discovery?.status===DISCOVERY.PENDING||hasJsonChanges();button.textContent=discovery?.status===DISCOVERY.PENDING?'Connecting…':discovery?.status===DISCOVERY.CONNECTED?'Reconnect':'Connect';button.classList.toggle('handshaking',discovery?.status===DISCOVERY.PENDING);
  button.classList.toggle('primary',!model);button.classList.toggle('small',Boolean(model));button.title=discoveryOnly($('#new-run-form'))?'Lists models without sending an inference request.':'Sends one short request (32-token limit).';
  status.textContent=discovery?.serverMessage?`${discovery.message} Server said: ${discovery.serverMessage}`:discovery?.message || '';
  status.classList.toggle('error',discovery?.status===DISCOVERY.ERROR);status.classList.toggle('connected',discovery?.status===DISCOVERY.CONNECTED);status.classList.toggle('unverified',discovery?.status===DISCOVERY.UNVERIFIED);
  const choice=$('#connection-model-choice'),manual=$('#manual-model-field'),options=$('#model-options');
  const models=discovery?.models || [];
  if(choice){
    const value=$('#new-run-form').elements.model.value;
    choice.innerHTML='<option value="">Choose a model…</option>'+models.map(model=>`<option value="${escape(model)}" ${value===model?'selected':''}>${escape(model)}</option>`).join('')+'<option value="__manual__">Enter a different model name</option>';
    choice.hidden=models.length<2;choice.previousElementSibling.hidden=models.length<2;
    manual.hidden=models.length>1&&value!=='__manual__'&&(!value||models.includes(value));
  }
  if(discovery?.status===DISCOVERY.NEEDS_MODEL&&options)options.open=true;
  const connectionOptions=$('#connection-options');if(connectionOptions&&[DISCOVERY.NEEDS_MODEL,DISCOVERY.ERROR].includes(discovery?.status))connectionOptions.open=true;
  const label=$('#model-options-label');if(label)label.textContent=discovery?.status===DISCOVERY.NEEDS_MODEL?`Giraffe found ${models.length} models. Choose one.`:DISCOVERY_USABLE.includes(discovery?.status)?'Found on your server.':discovery?.status===DISCOVERY.ERROR?'Type the exact model name to continue without a check.':discovery?.status===DISCOVERY.PENDING?'Looking for models…':model?'Typed by you. Connecting first is optional.':'Found when you connect, or type the exact name.';
  const auth=$('#connection-auth');if(auth&&discovery?.status===DISCOVERY.ERROR&&/key|401|403|unauthor/i.test(discovery.message || ''))auth.open=true;
  syncSetupStep();
}
async function testConnection() {
  try{assertAppliedConfig();}catch(error){configError(error);return;}
  const form=$('#new-run-form'),url=form?.elements.url;
  url?.setCustomValidity(url.value.trim()?'':'Enter an endpoint URL.');
  if(!url?.checkValidity()){url?.reportValidity();return;}
  const key=modelDiscoveryKey(),sequence=++state.modelDiscoverySequence,route=state.routeVersion;
  const listOnly=discoveryOnly(form);
  state.connectionTestsInFlight++;
  state.modelDiscovery={key,route,status:DISCOVERY.PENDING,models:[],message:listOnly?'Looking for models…':'Checking your endpoint. A model may take a moment to load…'};renderModelDiscovery();
  try{
    const {model,request_options,...endpoint}=JSON.parse(key),api_key=apiKeyFor(url.value);
    if(api_key)endpoint.api_key=api_key;
    let result;
    if(listOnly){
      // An ordinary connection test can load the model before the starting memory sample.
      const {models,message}=await api('/api/targets/models',{method:'POST',body:JSON.stringify(endpoint)});
      if(!models.length)throw new Error(message);
      const selected=model || (models.length===1?models[0]:null);
      if(selected&&!models.includes(selected))throw new Error('The server did not list this model. Verify its name or enter it manually.');
      result={models,message,model:selected,status:selected?DISCOVERY.UNVERIFIED:DISCOVERY.NEEDS_MODEL};
    }else{
      result=await api('/api/targets/test-connection',{method:'POST',body:JSON.stringify({...endpoint,model,request_options,...(state.autoModel&&state.autoModel===model?{discovered:true}:{})})});
    }
    if(sequence!==state.modelDiscoverySequence||route!==state.routeVersion||key!==modelDiscoveryKey())return;
    if(DISCOVERY_USABLE.includes(result.status)){
      if(!JSON.parse(key).model)state.autoModel=result.model;
      form.elements.model.value=result.model;form.elements.model.setCustomValidity('');
      state.config.targets[0].model=result.model;
      configChanged();updateBounds();
    }
    state.modelDiscovery={key:modelDiscoveryKey(),route,status:result.status,models:result.models || [],message:result.status===DISCOVERY.CONNECTED?`Connected · ${result.model}${result.latency_ms==null?' · latency unavailable':` · ${ms(result.latency_ms)}`}`:result.message};
    renderModelDiscovery();scheduleTokenizerSelection({immediate:true});
    if(result.status===DISCOVERY.CONNECTED)$('#model-options').open=false;
    if(result.status===DISCOVERY.NEEDS_MODEL)(result.models?.length>1?$('#connection-model-choice'):form.elements.model)?.focus();
  }catch(error){
    if(sequence!==state.modelDiscoverySequence||route!==state.routeVersion||key!==modelDiscoveryKey())return;
    state.modelDiscovery={key,route,status:DISCOVERY.ERROR,models:[],message:error.message,serverMessage:error.serverMessage};renderModelDiscovery();
  }finally{
    state.connectionTestsInFlight--;syncSetupStep();
  }
}
function renderPlanBounds(config,className='workload-bounds') {
  const knee=config.checks?.includes('knee');
  const simultaneous=config.concurrency!=null?number(config.concurrency):!knee?'Not set':
    className==='review-limits'?`${number(kneeDefaultCap())} (Knee only)`:`Knee discovery only · ${escape(kneeSummary(config))}`;
  return `<dl class="${className}"><div><dt>Maximum requests</dt><dd>${config.max_requests==null?'Not set':number(config.max_requests)}</dd></div><div><dt>Maximum duration</dt><dd>${knee?kneeTimeLimit(config.max_duration_seconds):config.max_duration_seconds==null?'Not set':elapsed(config.max_duration_seconds)}</dd></div><div><dt>Simultaneous limit</dt><dd>${simultaneous}</dd></div><div><dt>Maximum memory</dt><dd>${config.max_memory_mb===0?'Off':`${number(config.max_memory_mb)} MiB`}</dd></div></dl>`;
}
function planTargetCounts(counts) {
  return Object.entries(counts).map(([target,count])=>`${target}: ${number(count)}`).join(' · ');
}
// Per-target count and kind, as planning's _target_count and _target_kind read them.
function planTargetCount(row,target) {
  return row.target_request_counts&&Object.hasOwn(row.target_request_counts,target)?row.target_request_counts[target]:row.requests_per_target;
}
function planTargetKind(row,target) {
  return row.target_kinds&&Object.hasOwn(row.target_kinds,target)?row.target_kinds[target]:row.kind;
}
function planRowCount(row) {
  if(row.users!=null&&row.configured_seconds!=null)return `${counted(row.users,'user')} for ${number(row.configured_seconds)} seconds per endpoint`;
  if(row.target_request_counts||row.target_kinds)return Object.keys({...row.target_request_counts,...row.target_kinds}).map(target=>{const count=planTargetCount(row,target);return `${target}: ${count==null?'adaptive':`${count&&planTargetKind(row,target)==='bounded'?'up to ':''}${counted(count,'request')}`}`;}).join(' · ');
  if(row.id==='scale_down')return `Up to ${counted(row.effective_request_upper_bound??row.max_requests,'request')} on ${row.target}`;
  return row.requests_per_target==null?`Request count is adaptive per endpoint${row.estimated_requests_per_target!=null?` · about ${counted(row.estimated_requests_per_target,'request')} (estimate, ${row.estimate_source||'from your last run'})`:''}`:`${row.kind==='estimate'?'About ':row.kind==='bounded'?'Up to ':''}${counted(row.requests_per_target,'request')} per endpoint`;
}
function planRowDescriptor(row,config) {
  return '';
}
function selectedCheckPlan(config,plan) {
  const groups=(config.checks||[]).map(id=>({id,title:catalogTitle(id),rows:[],shared:[],setup:[],unmapped:[]}));
  const selected=new Map(groups.map(group=>[group.id,group])),owners=new Map();
  const first=ids=>ids.find(id=>selected.has(id));
  const aliases={pack_control:'correctness',pack_loaded:'correctness',context_first_batch:'context',recovery_prime:'recovery',recovery_baseline:'recovery',sustained:'recovery','limits.stop_control':'cancellation',backend_cancellation:'cancellation'};
  for(const row of plan.rows||[]){
    let owner=row.id==='initial'?first(['access','serving','first_output','generation']):row.id==='warm'?first(['serving','first_output']):selected.has(row.id)?row.id:aliases[row.id]||(row.id.startsWith('load_')?'load':row.id.startsWith('multi_user_')?'multi_user':null);
    const group=selected.get(owner)||groups[0];if(!group)continue;
    if(row.id==='restart_readiness'){group.setup.push(row);continue;}
    group.rows.push(row);owners.set(row.id,{owner:group.id,row});
    if(!selected.has(owner))group.unmapped.push(row);
  }
  for(const id of ['serving','first_output'])if(selected.has(id))for(const phase of ['initial','warm']){
    const source=owners.get(phase);if(source&&source.owner!==id)selected.get(id).shared.push(source);
  }
  if(config.request_source==='request_pack'&&selected.has('correctness')){
    const owner=first(['load']);if(owner&&selected.get(owner).rows.length)selected.get('correctness').shared.push({owner,row:null});
  }
  return groups;
}
function loadPlanRequestCount(value) {
  if(!value)return 'Calculating requests';
  const scheduled=`${value.approximate?'About ':''}${counted(value.expected_scheduled_requests||0,'scheduled request')} per endpoint`;
  return value.unknown_requests?`${scheduled} + completion-driven requests`:scheduled;
}
function checkPlanCount(group,config,plan) {
  if(group.id==='load'&&plan.load_test)return `${loadPlanRequestCount(plan.load_test)} · ${number(plan.load_test.configured_load_seconds)} seconds configured traffic`;
  if(group.id==='knee')return `Automatic discovery · ${kneeSummary(config)}`;
  if(group.id==='multi_user')return `Completion-driven requests per endpoint · ${counted(group.rows.length,'user level')}`;
  const scale=group.rows.find(row=>row.id==='scale_down');
  if(scale)return `Up to ${counted(scale.effective_request_upper_bound??scale.max_requests,'request')} on ${scale.target} · up to ${number(scale.effective_duration_upper_bound??scale.max_duration_seconds)} seconds`;
  // A target missing from target_request_counts, or null there, is adaptive: never counted as zero.
  if(group.rows.some(row=>row.requests_per_target==null&&(!row.target_request_counts||(config.targets||[]).some((target,index)=>row.target_request_counts[target.name||`Endpoint ${index+1}`]==null))))return 'Request count is adaptive per endpoint';
  const targets=[...new Set([...(config.targets||[]).map((target,index)=>target.name||`Endpoint ${index+1}`),...group.rows.flatMap(row=>Object.keys(row.target_request_counts||{}))])];
  const counts=targets.map(target=>[target,group.rows.reduce((sum,row)=>sum+(planTargetCount(row,target)||0),0)]);
  if(!counts.some(([,count])=>count))return group.id==='gpu'?'No inference requests · observes metrics':group.shared.length?'Shared requests · no additional requests':'No planned inference requests';
  // Only rows that send a target requests set that target's bound.
  const prefixes=counts.map(([target])=>{const rows=group.rows.filter(row=>planTargetCount(row,target)!==0);return rows.some(row=>planTargetKind(row,target)==='bounded')?'Up to ':rows.some(row=>row.kind==='estimate')?'About ':'';});
  if(new Set(counts.map(([,count])=>count)).size>1||new Set(prefixes).size>1)return counts.map(([target,count],index)=>`${target}: ${prefixes[index].toLowerCase()}${counted(count,'request')}`).join(' · ');
  return `${prefixes[0]||''}${number(counts[0]?.[1]||0)} ${group.shared.length?'additional ':''}request${counts[0]?.[1]===1?'':'s'} per endpoint`;
}
function renderCheckTimeSummaries(groups) {
  const seconds=value=>new Intl.NumberFormat('en',{maximumSignificantDigits:6}).format(value);
  const duration=value=>value<60?`${seconds(value)} s`:elapsed(value);
  return (groups||[]).map(group=>`<div class="check-time-summary"><h4>${escape(group.title)}${group.target?` · ${escape(group.target)}`:''}</h4><p>${group.total_seconds==null?'No finite complete timing allowance.':`Up to ${duration(group.total_seconds)} including request deadlines.`}${group.configured_seconds?` Configured schedule: ${duration(group.configured_seconds)}.`:''}</p><ul>${(group.phases||[]).map(phase=>`<li><strong>${escape(phase.title)}</strong>: ${[Number.isFinite(phase.requests)?counted(phase.requests,'request'):'',phase.batches!=null&&phase.request_timeout_seconds!=null?`${number(phase.batches)} batch${phase.batches===1?'':'es'} × ${seconds(phase.request_timeout_seconds)} s request timeout`:'',phase.configured_seconds?`${duration(phase.configured_seconds)} configured`:'',phase.allowance_seconds?`${duration(phase.allowance_seconds)} allowance`:''].filter(Boolean).map(escape).join(' · ')||'Duration is not bounded by these settings.'}</li>`).join('')}</ul></div>`).join('');
}
function renderCheckPlan(config,plan) {
  return `<div class="check-plan-rows">${selectedCheckPlan(config,plan).map(group=>{
    const phases=group.rows.filter(row=>!(row.requests_per_target===0&&['access','serving','first_output'].includes(row.id)));
    const phaseTitle=row=>row.id==='initial'?'Initial request':row.id==='warm'?'Follow-up requests':row.id==='correctness'&&row.requests_per_target===0?'Answer evaluation':checkGuide[row.id]?catalogTitle(row.id):row.title;
    const shared=group.shared.map(({owner,row})=>`<p class="hint">${row?`${escape(phaseTitle(row))} shared with`:'Answers also checked from'} ${escape(catalogTitle(owner))} · no additional requests.</p>`).join('');
    return `<details data-plan-row="${escape(group.id)}"><summary><span class="check-plan-summary"><span class="check-plan-name">${escape(group.title)}</span><span class="check-plan-count"> · ${escape(checkPlanCount(group,config,plan))}</span></span></summary>${shared}${phases.length?`<ul class="check-plan-phases">${phases.map(row=>`<li data-plan-phase="${escape(row.id)}"><strong>${group.unmapped.includes(row)?'Shared work · ':''}${escape(phaseTitle(row))}</strong> · ${escape(planRowCount(row))}${planRowDescriptor(row,config)?` · ${escape(planRowDescriptor(row,config))}`:''}<p class="hint">${escape(row.summary||'')}${row.source?` · ${escape(row.source)}`:''}</p></li>`).join('')}</ul>`:''}${group.setup.map(row=>`<p class="hint" data-plan-setup="${escape(row.id)}"><strong>Setup and readiness · outside the target request budget.</strong> ${escape(row.summary)}</p>`).join('')}${group.id==='load'?renderLoadPlan(config,plan):''}${renderCheckTimeSummaries((plan.check_time_summaries||[]).filter(summary=>summary.check_id===group.id))}</details>`;
  }).join('')}</div>`;
}
function renderRunBlueprint(config,plan=null) {
  const waiting=currentSettingErrors().length||state.requestPreview?.status==='error'?'Resolve the settings below to calculate traffic.':hasJsonChanges()?'Apply JSON changes to update this plan.':'Calculating traffic…';
  const split=config.max_requests!=null&&config.targets.length>1?`<p class="hint">Request budget split per endpoint: ${Object.entries(plan?.target_quotas||{}).map(([name,quota])=>`${escape(name)}: ${number(quota)}`).join(' · ')||'calculated in the current plan'}.</p>`:'';
  const status=currentSettingErrors().length||plan?.errors?.length||(plan?.resource_issues||[]).some(issue=>issue.blocking)?'error':plan?'valid':state.requestPreview?.status==='error'?'error':'pending';
  return `<header class="blueprint-heading"><h2>Run plan</h2></header><p class="blueprint-intro" data-plan-state="${status}" role="status" aria-live="polite">${escape(plan?setupPlanCount(plan):waiting)}</p>${hasJsonChanges()?'':renderPlanBounds(config)+split}
  <div class="field-label"><button type="button" class="text-button blueprint-edit" data-action="edit-run-limits" ${hasJsonChanges()?'disabled':''}>Edit limits</button>${infoHelp('run_plan_limits','Run limits','Optional limits you set. Tests also stop at their own durations, request counts and per-request timeouts.')}</div>
  ${plan&&config.checks.length?`<details class="workload-breakdown"><summary>Request breakdown</summary>${renderCheckPlan(config,plan)}</details>`:''}
  ${renderSettingIssues(warningsOutsideFields([...localSettingWarnings(),...(plan?.load_warnings||[])]),'warning')}${renderSettingIssues()}${state.requestPreview?.status==='error'&&!currentSettingErrors().length?notice(state.requestPreview.error||'Plan unavailable. Retry the request plan.','error'):''}${renderPlanTime(plan)}${plan?.evaluator?.active?'<p class="blueprint-note">AI evaluation runs afterward with separate limits.</p>':''}`;
}
function syncRunBlueprint(config,plan=null) {
  const element=$('#run-blueprint');if(!element)return;
  const expansion=state.blueprintExpansion ||= {outer:false,rows:[],checks:[],assumptions:false};
  const previousOuter=element.querySelector('.workload-breakdown'),previousAssumptions=element.querySelector('.estimate-assumptions');
  if(previousOuter){expansion.outer=previousOuter.open;expansion.rows=[...element.querySelectorAll('details[data-plan-row][open]')].map(item=>item.dataset.planRow);}
  const previousChecks=[...element.querySelectorAll('details[data-plan-check]')];
  if(previousChecks.length)expansion.checks=previousChecks.filter(item=>item.open).map(item=>item.dataset.planCheck);
  if(previousAssumptions)expansion.assumptions=previousAssumptions.open;
  const openRows=new Set(expansion.rows),openChecks=new Set(expansion.checks);
  const focused=element.contains?.(document.activeElement)?document.activeElement?.closest?.('[data-plan-row], [data-plan-check], .workload-breakdown'):null;
  const focusRow=focused?.dataset?.planRow,focusCheck=focused?.dataset?.planCheck,focusOuter=focused?.classList?.contains('workload-breakdown');
  element.innerHTML=renderRunBlueprint(config,plan);
  const outer=element.querySelector('.workload-breakdown');if(outer)outer.open=expansion.outer;else if(plan)expansion.outer=false;
  const assumptions=element.querySelector('.estimate-assumptions');if(assumptions)assumptions.open=expansion.assumptions;else if(plan)expansion.assumptions=false;
  for(const node of [...element.querySelectorAll('details[data-plan-row]'),...element.querySelectorAll('details[data-plan-check]')]){
    node.open=node.dataset.planRow?openRows.has(node.dataset.planRow):openChecks.has(node.dataset.planCheck);
    if(node.dataset.planRow&&node.dataset.planRow===focusRow||node.dataset.planCheck&&node.dataset.planCheck===focusCheck)node.querySelector('summary')?.focus({preventScroll:true});
  }
  if(plan){const rows=new Set([...element.querySelectorAll('details[data-plan-row]')].map(node=>node.dataset.planRow));expansion.rows=expansion.rows.filter(id=>rows.has(id));const checks=new Set([...element.querySelectorAll('details[data-plan-check]')].map(node=>node.dataset.planCheck));expansion.checks=expansion.checks.filter(id=>checks.has(id));}
  if(focusOuter)outer?.querySelector('summary')?.focus({preventScroll:true});
}
function watchPlanViewport() {
  state.planViewportObserver?.disconnect();
  const plan=$('#run-blueprint'),dock=$('.setup-navigation');
  const resize=()=>{const height=dock?.getBoundingClientRect?.().height;if(plan?.style?.setProperty&&height)plan.style.setProperty('--run-dock-clearance',`${height+30}px`);};
  resize();
  if(dock&&typeof ResizeObserver!=='undefined'){state.planViewportObserver=new ResizeObserver(resize);state.planViewportObserver.observe(dock);}
}
function openSetupWorkspace(view,{returnTo='setup',focusSelector=null}={}) {
  supersedeSetupIntents();
  if(!state.setupWorkspace){
    datasetEditingAllowed();
    captureFormDraft();
    state.setupWorkspace={view,returnTo,focusSelector:focusSelector||(view==='questions'?'[data-action="manage-questions"]':view==='builtin-examples'?'[data-action="view-builtin-examples"]':'[data-action="configure-evaluator"]'),setupFocus:document.activeElement,setupScroll:window.scrollY||0,
      editorScrolls:$$('.test-editor').map(element=>[element.id,element.scrollTop])};
  }else Object.assign(state.setupWorkspace,{view,returnTo});
  const setup=$('#run-setup-content')||$('#new-run-form'),workspace=$('#setup-workspace');
  if(setup){setup.hidden=true;setup.inert=true;}
  if(workspace)workspace.hidden=false;
  navigationPrefix=0;
  return state.setupWorkspace;
}
function renderSetupWorkspace(title,content,{backAction='setup',backLabel='Back to test setup'}={}) {
  const workspace=$('#setup-workspace');if(!workspace)return;
  workspace.hidden=false;
  workspace.innerHTML=`<div class="workspace-heading"><button type="button" class="text-button" data-action="setup-workspace-back" data-workspace-back="${backAction==='questions'?'questions':'setup'}">← ${escape(backLabel)}</button><h1 id="setup-workspace-title" tabindex="-1">${escape(title)}</h1></div>${content}`;
}
function focusSetupWorkspace(selector='#setup-workspace-title') {
  window.scrollTo?.({top:0,left:0,behavior:'instant'});
  const target=$(selector);
  for(let parent=target?.parentElement;parent;parent=parent.parentElement)if(parent.tagName==='DETAILS')parent.open=true;
  target?.focus?.({preventScroll:true});
  if(selector!=='#setup-workspace-title')target?.scrollIntoView?.({block:'nearest'});
}
function closeSetupWorkspace() {
  const context=state.setupWorkspace;if(!context)return;
  supersedeSetupIntents();
  cleanupQuestionWorkspace();state.setupWorkspace=null;
  const workspace=$('#setup-workspace'),setup=$('#run-setup-content')||$('#new-run-form');
  if(workspace){workspace.hidden=true;workspace.innerHTML='';}
  if(setup){setup.hidden=false;setup.inert=false;}
  refreshQuestionSetupSummary();
  for(const [id,top] of context.editorScrolls||[]){const editor=document.getElementById(id);if(editor)editor.scrollTop=top;}
  window.scrollTo?.({top:context.setupScroll,left:0,behavior:'instant'});
  const previous=context.setupFocus?.isConnected!==false?context.setupFocus:null;
  (context.focusSelector?$(context.focusSelector):previous)?.focus?.({preventScroll:true});
}
function renderNew(preset=inferSetupPreset(state.config,{limits:state.bootstrap?.limits})) {
  if(state.setupWorkspace){refreshQuestionSetupSummary();return;}
  cancelStopConfirmationTimer({reset:true});
  state.setupPreset=preset;
  if(preset==='custom')state.showAvailableTests=true;
  const c=state.config,target=c.targets?.[0] || {},limits=c.limits || {};
  const tokenizerMode=target.tokenizer==null||target.tokenizer==='auto'?'auto':target.tokenizer==='builtin'?'builtin':'custom';
  const tokenizerName=tokenizerMode==='custom'?target.tokenizer:$('#new-run-form')?.elements.tokenizer_custom?.value || '';
  if(sessionAPIKey && !apiKeyFor(target.url))clearAPIKey();
  $('#main').innerHTML=`${renderHeroCoat()}<div id="run-setup-content"><div class="page-heading setup-page-heading"><div><h1 id="setup-title">Test your endpoint</h1><p class="setup-lede" id="setup-lede"></p></div><button type="button" class="text-button setup-import" data-action="import-config">Load saved setup</button></div>
  <div class="notice" id="new-active-notice" ${state.active||state.diskActive?'':'hidden'}>${newActiveNotice()}</div>
  <form id="new-run-form" novalidate>
  <ol class="setup-stepper" aria-label="Run setup">${['Connect','Checks','Launch'].map((label,index)=>`<li><button type="button" class="setup-step" data-setup-step="${index+1}" aria-label="Step ${index+1}: ${label}" aria-controls="setup-panel-${index+1}"><span class="setup-step-index" aria-hidden="true">${index+1}</span><strong>${label}</strong></button></li>`).join('')}</ol>
<div class="notice config-draft-notice" id="config-draft-notice" hidden><div><strong>Unapplied JSON changes.</strong> Apply or discard them before editing the form, running, exporting, or copying the CLI command.</div><div class="actions"><button class="button small" type="button" data-action="apply-config">Apply changes</button><button class="text-button" type="button" data-action="discard-config">Discard changes</button></div></div><div id="config-error" class="error-message config-action-error" role="alert" hidden></div><div class="panel cli-fallback" id="cli-fallback" hidden><label for="cli-command">Copy command</label><textarea id="cli-command" readonly spellcheck="false"></textarea></div><div id="setup-context" class="setup-context" hidden></div><div class="new-run-layout"><div id="config-panel-form" role="tabpanel" aria-labelledby="config-tab-form">
  <section class="setup-step-content" id="setup-panel-1" data-setup-panel="1" aria-label="Connect">
  <div class="connection-layout"><section class="setup-section" id="setup-deployment"><h2 class="sr-only">Connection settings</h2><div class="setup-body"><div class="fields">
  <div class="endpoint-connect">${field('url','Server address',target.url,{type:'url',required:true,full:true,placeholder:'http://localhost:11434/v1',hint:''})}<button type="button" class="button primary" data-action="test-connection">Connect</button></div></div><div class="setup-connection-status" id="model-discovery-status" role="status" aria-live="polite"></div>
  <div class="start-from"><div class="start-row"><span class="start-label">Quick fill</span><div class="runtime-shortcuts">${quickFillEngines().map(({name:runtime})=>`<button type="button" data-action="runtime-shortcut" data-runtime="${runtime}">${runtime}</button>`).join('')}</div></div>${renderRecentEndpoints()}<div class="start-row"><span class="start-label">Saved setup</span><div><button type="button" class="button small start-file" data-action="import-config"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 13V3.5M6.5 7 10 3.5 13.5 7M4 12.5v3A1.5 1.5 0 0 0 5.5 17h9a1.5 1.5 0 0 0 1.5-1.5v-3"/></svg>Load from file…</button></div></div></div>
  <div class="connection-details" id="connection-options">
  <div class="connection-row model-options" id="model-options"><label class="row-label" for="field-model">Model</label><div class="row-control"><label for="connection-model-choice" hidden>Available models</label><select id="connection-model-choice" hidden></select><div id="manual-model-field">${field('model','Model',target.model || '',{required:true,placeholder:'Found when you connect',hint:''})}</div><p class="hint" id="model-options-label"></p></div></div>
  <div class="setup-advanced"><div class="details-content">
  <details class="connection-auth" id="connection-auth"><summary class="api-key-row"><span class="api-key-label">API key (optional)</span><span class="row-value api-key-value">${apiKeyFor(target.url)?'Set for this tab':escape(target.api_key_env)||'Not set'}</span><span class="row-action api-key-action"><span class="when-closed">Edit</span><span class="when-open">Close</span></span></summary>${field('api_key','API key (optional)','',{type:'password',placeholder:'Paste your API key',hint:'',help:'Kept in memory for this tab. Never included in saved setups or reports. Paste it again after reloading. Leave blank for an open endpoint.'})}<button type="button" class="text-button" data-action="clear-api-key">Clear key</button>${field('api_key_env','API key environment variable',apiKeyFor(target.url)?'':target.api_key_env,{placeholder:'OPENAI_API_KEY',hint:''})}</details>
  ${renderField('tokenizer','Token ID / tokenizer',`<select id="field-tokenizer" name="tokenizer" aria-describedby="tokenizer-status">${[['auto','Automatic'],['builtin','builtin'],['custom','Custom']].map(([value,label])=>`<option value="${value}" ${tokenizerMode===value?'selected':''}>${label}</option>`).join('')}</select><div id="tokenizer-custom-field" ${tokenizerMode==='custom'?'':'hidden'}>${field('tokenizer_custom','Tokenizer name',tokenizerName,{placeholder:'Qwen/Qwen2.5-7B-Instruct',hint:''}).replace('autocomplete="off"','autocomplete="off" maxlength="512" aria-describedby="tokenizer-status"')}</div><p id="tokenizer-status" class="hint" role="status" aria-live="polite"></p>`,{hint:'',help:"Used to size prompts. Automatic uses the model's own tokenizer when it can be found, otherwise builtin. builtin uses tiktoken o200k_base, included with Giraffe; its counts are approximate. Custom loads a Hugging Face model ID or local path and needs giraffe-llm[hf-tokenizer]."})}
  <div class="fields">${field('metrics_url','Server metrics URL (optional)',target.metrics_url,{type:'url',hint:'',placeholder:'http://localhost:8000/metrics'})}${field('host_metrics_url','Host metrics URL (optional)',target.host_metrics_url,{type:'url',hint:'',placeholder:'http://localhost:9100/metrics'})}${selectField('stream','Streaming',`<option value="true" ${c.stream?'selected':''}>On</option><option value="false" ${c.stream?'':'selected'}>Off</option>`,{hint:''})}</div>
  <details class="setup-disclosure" ${target.starting_gpu_memory?'open':''}><summary>Starting GPU memory limit (optional)</summary>
  <div class="details-content"><div class="fields">
  ${field('max_starting_gpu_memory_mib','Maximum per GPU (MiB)',target.starting_gpu_memory?.max_mib,{placeholder:'1024',hint:'Includes loaded models. Set zero to require 0 MiB in use.'})}
  ${field('gpu_devices','Serving GPUs',target.starting_gpu_memory?.devices.join(', '),{placeholder:'0, 1',hint:'Enter indices or GPU UUIDs, separated by commas.'})}
  </div><p class="hint">Use timestamped DCGM memory readings from the server metrics URL on the same host, or its default /metrics. A missing, stale or over-limit reading blocks the entire run. Connect only lists models while this limit is set. Clear both fields to turn it off.</p></div></details>
  <details class="setup-disclosure" ${target.deployment?.expected_placement?'open':''}><summary>Expected model placement (optional)</summary>
  <div class="details-content"><div class="fields">
  ${selectField('expected_placement','Expected placement',choiceOptions({'':'Not checked',...expectedPlacements},target.deployment?.expected_placement || ''))}
  ${selectField('runtime_discovery','Model server',choiceOptions(modelServers(),target.deployment?.discovery || 'none'))}
  </div></div></details>
  </div></div></div>
  ${(c.targets || []).length>1?`<div class="notice multi-target-notice"><strong>${c.targets.length} endpoints configured.</strong> This connection test checks the first endpoint. The run checks all configured endpoints.</div>`:''}
  </div></section></div>
  </section><section class="setup-step-content" id="setup-panel-2" data-setup-panel="2" aria-label="Choose checks" hidden>
  ${renderSharedRunSettings(c)}${renderCheckSelection(c)}</section>
  <section class="setup-step-content" id="setup-panel-3" data-setup-panel="3" aria-label="Review and run" hidden>
  <section class="setup-section" id="setup-review"><h2 class="sr-only">Run configuration</h2><div class="setup-body">
  <div class="review-main"><div id="run-bounds"></div>
  <details class="setup-disclosure" id="execution-settings"><summary>Saved evidence, baseline & restart options</summary><div class="details-content"><div class="fields">${selectField('retention','Keep response text',['failures','all','none'].map(mode=>`<option value="${mode}" ${mode===(c.retention||'failures')?'selected':''}>${{failures:'Failures only',all:'All',none:'None'}[mode]}</option>`).join(''),{hint:'',help:'Questions and expected answers are always saved with the run. This setting controls whether response text and evaluator reasons are kept. Timings, status and scores are always saved. It does not cap disk use; storage limits do. To see the first different token between two runs, choose All for both.'})}${field('name','Endpoint name',target.name,{required:true,placeholder:'local'})}${selectField('mode','Server startup','<option value="normal">Use the running server</option><option value="cold-start">Restart one server before testing</option>')}<div id="restart-controls" hidden>${selectField('restart_target','Server to restart',(c.targets || []).map(t=>`<option value="${escape(t.name)}">${escape(t.name)}</option>`).join(''))}<p class="hint" id="restart-hook"></p><p class="hint">Runs only the restart command already configured for this server.</p></div><div>${selectField('baseline_id','Compare with baseline',baselineOptions(state.prefillBaseline || ''))}${schemaField('limit_regression_percent',limits.regression_percent,state.bootstrap.limits_schema.properties.regression_percent,{label:'Timing regression threshold (%)',hint:''})}${schemaField('limit_regression_rate_points',limits.regression_rate_points,state.bootstrap.limits_schema.properties.regression_rate_points,{label:'Rate regression threshold (percentage points)',hint:''})}</div></div></div></details>
  </div><section id="request-plan" class="request-plan review-section"></section><div id="setup-history" hidden></div>
  </div></section></section></div>
<section class="panel form-section" id="config-panel-json" role="tabpanel" aria-labelledby="config-tab-json" hidden><h2>Run configuration</h2><p class="hint">Apply changes before returning to the form.</p>${renderField('config_editor','Configuration · JSON',`<textarea class="config-editor" id="config-editor" spellcheck="false">${escape(state.jsonDraft ?? JSON.stringify(c,null,2))}</textarea>`,{controlId:'config-editor',hint:'',help:[fieldDescription('config_editor').help,inputRetentionNotice].join(' ')})}<div class="editor-actions"><button class="button small" type="button" data-action="apply-config">Apply changes</button><span class="hint" id="json-status" role="status"></span></div></section><aside id="run-blueprint" class="run-blueprint" tabindex="0" aria-label="Run plan" hidden></aside>

  </div>
  <details class="configuration-tools" ${state.configView==='json'||hasJsonChanges()?'open':''}><summary>Edit advanced configuration, import or export</summary><div class="config-toolbar"><div class="result-tabs config-tabs" role="tablist" aria-label="Configuration view"><button type="button" role="tab" id="config-tab-form" data-config-tab="form" aria-controls="config-panel-form">Guided setup</button><button type="button" role="tab" id="config-tab-json" data-config-tab="json" aria-controls="config-panel-json">Advanced editor</button></div><div class="actions"><button type="button" class="text-button" data-action="import-config">Load saved setup</button><button type="button" class="text-button" data-action="export-config">Save setup</button><button type="button" class="text-button" data-action="copy-cli">Copy terminal command</button></div><input type="file" id="config-file" accept=".json,application/json" hidden></div></details>
  <div class="run-action-bar setup-navigation"><div><span class="dock-summary" id="dock-summary" aria-hidden="true"></span><strong id="run-bar-summary" hidden></strong><p class="hint" id="setup-navigation-hint">No test requests are sent automatically.</p></div><div class="actions"><button class="button" type="button" data-action="setup-back" hidden>Back</button><button class="button primary" type="button" data-action="setup-next">Continue ${icon('arrow')}</button><button class="button primary" type="submit" id="start-run" ${state.active?'disabled':''} hidden>Launch <kbd>⌘ ↵</kbd></button></div><div id="form-error" class="error-message" role="alert" hidden></div></div>
  </form></div><section id="setup-workspace" class="setup-workspace" aria-labelledby="setup-workspace-title" hidden></section>`;
  for(const check of state.bootstrap.checks){
    const options=c.test_options?.[check.id] || {};
    for(const name of check.option_fields){const input=$('#new-run-form').elements[`test_${check.id}_${name}`];if(input)input.dataset.inherited=String(options[name]==null);}
    for(const name of check.limit_fields){const input=$('#new-run-form').elements[`test_${check.id}_limit_${name}`];if(input)input.dataset.inherited=String(!Object.hasOwn(options.limits || {},name));}
  }
  const form=$('#new-run-form');if(form.elements.load_patterns_concurrent_levels)form.elements.load_patterns_concurrent_levels.dataset.inherited=String(c.load_test?.patterns?.concurrent?.levels===undefined);form.elements.mode.value=state.formMode;
  if(form.elements.api_key)form.elements.api_key.value=apiKeyFor(target.url);
  if(state.formRestartTarget&&c.targets.some(t=>t.name===state.formRestartTarget))form.elements.restart_target.value=state.formRestartTarget;
  if(state.jsonDraft===null){state.jsonDraft=JSON.stringify(portableConfig(readForm(true)),null,2);state.jsonBase=state.jsonDraft;$('#config-editor').value=state.jsonDraft;}
  syncTestControls();updateBounds();updateRestart();syncConfigView();syncPackControls();renderRequestPreview();syncSetupStep();renderModelDiscovery();watchPlanViewport();scheduleTokenizerSelection({immediate:true});renderTokenizerSelection();
}
function readForm(allowEmpty=false,{gatewayAccessDraft=null,metricsProfile=null}={}) {
  const form=$('#new-run-form'),data=new FormData(form);let config=clone(state.config);
  // Disabled editors still retain their values when a test is unchecked.
  for(const input of form.querySelectorAll('[data-test-editor] input, [data-test-editor] select, [data-test-editor] textarea')){if(input.type==='radio'&&!input.checked)continue;data.set(input.name,input.type==='checkbox'?(input.checked?'on':'off'):input.value);}
  if(!config.targets?.length)throw new Error('Configuration must contain at least one target.');
  const first=config.targets[0],previous={...first},previousTargetName=first.name;for(const key of ['url','model','name'])first[key]=String(data.get(key) || '').trim();
  if(form.elements.api_key_env)first.api_key_env=form.elements.api_key_env.value.trim() || (apiKeyFor(first.url)?'GIRAFFE_API_KEY':null);
  if(form.elements.max_starting_gpu_memory_mib){
    const limit=startingGpuMemory(form);
    if(limit)first.starting_gpu_memory=limit;
    else delete first.starting_gpu_memory;
  }
  if(form.elements.expected_placement){
    const expected=form.elements.expected_placement.value,discovery=form.elements.runtime_discovery.value;
    if(expected||discovery!==(first.deployment?.discovery || 'none'))first.deployment={...first.deployment,discovery};
    if(expected)first.deployment.expected_placement=expected;
    else delete first.deployment?.expected_placement;
  }
  if(form.elements.metrics_url)first.metrics_url=form.elements.metrics_url.value.trim() || null;
  retargetMetricsProfile(previous,first,metricsProfile);
  first.tokenizer=tokenizerChoice();
  if(form.elements.host_metrics_url)first.host_metrics_url=form.elements.host_metrics_url.value.trim() || null;
  for(const [key] of numericFields)if(data.has(key))config[key]=data.get(key)===''?null:Number(data.get(key));
  for(const name of ['max_requests','max_duration_seconds','concurrency'])if(form.elements[`${name}_enabled`])data.set(`${name}_enabled`,form.elements[`${name}_enabled`].checked?'on':'off');
  config=configureRunLimits(config,data,{allowInvalid:allowEmpty});
  config.limits ||= {};
  for(const key of [...limitFields.map(x=>x[0]),'max_error_rate','min_correctness','min_samples','regression_percent','regression_rate_points']){if(!data.has(`limit_${key}`))continue;const v=data.get(`limit_${key}`);config.limits[key]=v===''?null:Number(v)/(['max_error_rate','min_correctness'].includes(key)?100:1);}
  if(form.elements.samples)config.samples=Number(form.elements.samples.value);
  if(form.elements.retention)config.retention=form.elements.retention.value;
  if(form.elements.stream)config.stream=form.elements.stream.value==='true';
  config=configureTests(config,data,state.bootstrap.checks,{allowEmpty,allowInvalid:allowEmpty,percentageInputs:true,limits:state.bootstrap.limits});
  if(state.config.checks.includes('knee')!==config.checks.includes('knee'))applyBrowserLimits(config);
  if(form.elements.load_patterns_concurrent_levels?.dataset.inherited==='true')data.set('load_patterns_concurrent_levels',loadSettings(config).patterns.concurrent.levels.join(', '));
  config=configureLoadTest(config,data,loadFormDefaults(config),{allowInvalid:allowEmpty,limits:state.bootstrap.limits});
  if(data.get('scale_down_target')===previousTargetName)data.set('scale_down_target',first.name);
  config=configureScaleDown(config,data);
  config=configureJudging(config,data,{allowInvalid:allowEmpty});
  config=configureProfiles(config,data,state.bootstrap.profile_defaults || {},{allowInvalid:allowEmpty,limits:state.bootstrap.limits});
  config=configureSessions(config,data,state.bootstrap.session_workloads.defaults,{allowInvalid:allowEmpty});
  config=configureMultiUser(config,data,state.bootstrap.multi_user?.defaults,{allowInvalid:allowEmpty});
  config=configureGatewayAccess(config,data,{allowInvalid:allowEmpty,draft:gatewayAccessDraft});
  config=configureGatewayPolicy(config,data,{allowInvalid:allowEmpty});
  config.restart_target=null;
  return {config,baseline_id:data.get('baseline_id') || null,mode:data.get('mode') || 'normal',restart_target:data.get('mode')==='cold-start'?data.get('restart_target'):null};
}
function updateBounds() {
  let payload;try{payload=readForm(true);}catch{return;}
  const c=payload.config;
  syncSetupIdentity();
  refreshDefaultProfileFields(c);
  const derived=$('#derived-concurrency');if(derived){
    derived.textContent=`At most ${number(c.concurrency)} ${c.concurrency===1?'request':'requests'} at once.`;
  }
  updateDatasetReadiness(c);
  syncQuestionSetupSummary(c);
  for(const check of state.bootstrap.checks){
    const card=$(`[data-test-card="${check.id}"]`);
    updateCheckRow(check,c,card);
  }
  $('#run-bounds').innerHTML=renderReviewScope(payload);
  const selectionText=`${c.checks.length} ${c.checks.length===1?'check':'checks'} selected`;
  if($('#selection-summary').textContent!==selectionText)$('#selection-summary').textContent=selectionText;
  const summary=$('#run-bar-summary');if(summary){summary.textContent='';summary.hidden=true;}
  updateSharedSettingsSummaries(c);
  syncLoadDisplay(c);syncInlineErrors();updateCheckFieldHints(c);renderRequestPlan(c);scheduleRequestPlan();
}
function updateDatasetReadiness(config) {
  const ready=judgesReady(config);
  for(const marker of $$('[data-evaluator-needed]'))marker.hidden=ready;
  const evaluator=$('#evaluator-status');if(!evaluator)return;
  const count=(config.request_pack?.cases || []).filter(item=>item.scorer==='judge').length;
  $('p',evaluator).textContent=ready?'AI evaluator ready.':`${number(count)} ${count===1?'question needs':'questions need'} an AI evaluator.`;
  $('button',evaluator).textContent=ready?'Edit evaluator':'Configure evaluator';
}
function configureEvaluator() {
  try{
    datasetEditingAllowed();
    const caller=state.setupWorkspace?.view==='questions'?'questions':'setup';
    if(caller==='questions')rememberQuestionManagerContext();
    cleanupQuestionWorkspace();
    const context=openSetupWorkspace('evaluator',{returnTo:caller,focusSelector:'[data-action="configure-evaluator"]'});
    context.evaluatorDraft=clone({...state.bootstrap.judging.defaults,...state.config.judging});
    if(!context.evaluatorDraft.judges.length)context.evaluatorDraft.judges.push({name:'judge-1',url:'',model:'',api_key_env:null,headers_env:{}});
    context.evaluatorRevision=state.configRevision;context.evaluatorRoute=state.routeVersion;
    renderEvaluatorWorkspace();focusSetupWorkspace('[name="judge_0_model"]');
  }catch(error){configError(error);}
}

function updateRestart(){const form=$('#new-run-form');if(!form)return;const mode=form.elements.mode.value;$('#restart-controls').hidden=mode!=='cold-start';const name=form.elements.restart_target.value;const target=state.config.targets.find(t=>t.name===name);$('#restart-hook').textContent=target?.restart_command?.length?`Configured command: ${target.restart_command.join(' ')}`:'No restart command is configured for this target. Add restart_command in the configuration before using cold start.';updateBounds();}
async function startRun(event) {
  event.preventDefault();if(state.setupWorkspace||state.submitting||state.active||state.configBusy)return;
  if($('#setup-panel-1')&&state.setupStep<3){navigateSetup(state.setupStep+1);return;}
  const version=state.routeVersion;$('#form-error').hidden=true;
  try {
    assertAppliedConfig();
    if(!validateRunForm(event.target))return;
    const gatewayAccessDraft={},draft=readForm(true,{gatewayAccessDraft}).config;
    if(draft.request_source==='request_pack'&&questionSourceOwner(draft)){
      if(!draft.request_pack?.cases?.length){revealQuestionEditor(draft);$('[data-action="manage-questions"]')?.focus();throw new Error('Add a question or choose built-in examples before testing.');}
      if(questionSourceOwner(draft)!=='knee'&&draft.request_pack.cases.some(item=>item.scorer==='judge')&&!judgesReady(draft)){focusSetting('judging');throw new Error('Set up the AI evaluator to check questions that accept paraphrased answers.');}
    }
    if(currentSettingErrors().length){focusFirstSettingError();throw new Error(currentSettingErrors()[0].msg);}
    if(!currentRequestPlan())throw new Error('Wait for the current request plan before starting. If planning failed, use Retry request plan.');
    state.submitting=true;$('#start-run').disabled=true;$('#start-run').textContent='Validating settings…';
    const payload=await validatedSnapshot();
    await refreshRequestPreview(payload.config);
    if(currentResourceErrors().length)throw new Error(currentResourceErrors()[0].msg);
    if(payload.mode==='cold-start'&&!payload.config.targets.find(t=>t.name===payload.restart_target)?.restart_command?.length)throw new Error('Cold start requires a configured restart_command for the selected target.');
    if(version!==state.routeVersion)return;
    $('#start-run').textContent='Checking input preparation…';
    const result=await api('/api/runs',{method:'POST',body:JSON.stringify({...payload,api_keys:sessionAPIKeys(payload.config)})});state.config=clone(payload.config);state.config.targets[0].tokenizer=draft.targets[0].tokenizer;
    state.gatewayAccessDraft=gatewayAccessDraft;
    if(draft.request_source==='request_pack'&&!draft.request_pack&&!questionSourceOwner(draft))state.config.request_source=draft.request_source;
    setActive(result.id);if(version===state.routeVersion)location.hash=linkRun(result.id);
  }catch(error){if(version!==state.routeVersion){toast(`Run was not started: ${error.message}`);return;}focusFirstSettingError(error);const errorEl=$('#form-error');errorEl.textContent=error.message;errorEl.hidden=false;if($('#start-run')){$('#start-run').disabled=true;$('#start-run').innerHTML=`Launch ${icon('arrow')}`;}}finally{state.submitting=false;const button=$('#start-run');if(button)button.disabled=!canStartRun();}
}
let detailPlan={id:null,plan:null,pending:false,done:false};
function runPlan(detail=state.detail) {
  const direct=detail?.request_plan || detail?.plan || detail?.report?.manifest?.request_plan || detail?.report?.manifest?.plan;
  if(direct?.planned_total!=null)return direct;
  if(detailPlan.id===detail?.id&&detailPlan.plan)return detailPlan.plan;
  const config=detail?.config || detail?.report?.manifest?.config;
  if(config&&state.requestPreview?.plan&&sameConfig(config,state.requestPreview.config))return state.requestPreview.plan;
  if(config&&state.bootstrap?.request_plan&&state.bootstrap.config&&sameConfig(config,state.bootstrap.config))return state.bootstrap.request_plan;
  return direct;
}
function plannedRequests(detail=state.detail) {
  if(detail?.config?.checks?.includes('knee')||detail?.report?.manifest?.config?.checks?.includes('knee'))return null;
  const plan=runPlan(detail);if(Number.isFinite(plan?.planned_total))return plan.planned_total;
  const conditions=detail?.live_conditions || detail?.report?.conditions || Object.values(detail?.report?.observations?.targets || {}).flatMap(target=>target.conditions || []);
  return detail?.progress?.planned_total ?? (conditions.length&&conditions.every(item=>Number.isFinite(item.planned))?conditions.reduce((sum,item)=>sum+item.planned,0):null);
}
async function loadDetailPlan() {
  const detail=state.detail,t=reportToken();
  if(!activeState(detail)||plannedRequests(detail)!=null||typeof fetch!=='function'||!detail.config)return;
  if(detailPlan.id!==detail.id)detailPlan={id:detail.id,plan:null,pending:false,done:false};
  const current=detailPlan,version=state.routeVersion;if(current.pending||current.done)return;
  current.pending=true;
  try{const value=await api('/api/config/plan',{method:'POST',body:JSON.stringify(detail.config)});if(state.detail?.id===detail.id&&version===state.routeVersion)current.plan=value.request_plan || null;}
  catch{ /* The request count stays absent when planning is unavailable. */ }
  finally{current.pending=false;current.done=true;if(current.plan&&state.detail?.id===detail.id&&version===state.routeVersion&&activeState(state.detail)&&reportStillShown(t))renderDetail();}
}






function renderDetail() {
  cancelStopConfirmationTimer();
  state.reportRouteActive=true;
  const d=state.detail;
  syncReportView();
  if(state.liveError&&(state.liveError.id!==d.id||d.state===RUN.STOPPING||!activeState(d)))state.liveError=null;
  if(state.stopPending&&(state.stopPending.id!==d.id||d.state===RUN.STOPPING||!activeState(d)))state.stopPending=null;
  if(!activeState(d)){
    cancelLandings();hideSpotTip();renderRailRuns();
    if(state.liveRendered===d.id){const dialog=$('#request-dialog');if(dialog?.open){dialog.close();dialog.innerHTML='';}state.liveRendered=null;}
  }
  if(activeState(d)&&d.stoppable!==false&&state.active!==d.id)setActive(d.id);else if(state.active===d.id&&!activeState(d))setActive(null);else updateTitle();
  if(activeState(d)){if(d.stoppable===false)renderRailRuns();renderLive();return;}
  const report=d.report;
  if(!report){
    const hadTestDialog=$('#test-dialog')?.open;if(hadTestDialog)closeConditionDialog({reveal:false});
    const summary=d.summary,records=d.live_requests||[],partial=summaryReport(d),counts=bestKnownCounts(null,d);
    patchHTML($('#main'),`<div class="page-heading"><div><div class="eyebrow">Run ${escape(d.id)}</div><h1>${userStopped(partial)?'Stopped by you':'Run could not finish'}</h1>${userStopped(partial)?renderGuidance(partial,d):`<p>${summary?'Only a summary was saved; request evidence may be unavailable.':'No report was saved. Review the error and settings before trying again.'}</p>`}</div></div>${notice(d.error || 'The runner did not produce a report.','error')}${renderReportToolbar()}${renderPerformance()}<section id="report-results" role="tabpanel" aria-labelledby="tab-results" data-live-key="report-results" ${runViewState.reportView.tab==='results'?'':'hidden'}>${summary?`<section class="panel saved-summary"><h2>Saved summary</h2><p>Recorded overall: ${escape(statusLabels[summary.overall] || summary.overall)}${counts?` · ${counted(counts.sent,'request')} sent`:""}</p>${renderRequestCounts(partial,d)}<section id="result-content">${renderChecks(partial)}</section></section>`:'<section class="panel check-verdict-summary"><h2>Checks & evidence</h2><p>No final check verdicts were saved.</p></section>'}${renderTests(records,{conditions:d.live_conditions||[],live:false})}${renderLiveLoadResults(d)}${renderAllRequests(records)}${renderDiagnostics(null,d)}</section><div class="actions">${keepButton()}${summary?resultActions(partial):''}<button class="button" data-action="rerun">Run again</button><a class="button" href="#runs">Back to runs</a></div>`);syncAllRequestsFilter();syncPerformanceSelection();if(hadTestDialog)$(`#tab-${runViewState.reportView.tab}`)?.focus({preventScroll:true});return;
  }
  renderReport();
  // The tab title carries the run's headline, as the exported report's does.
  // Same words as the exported page's title: headline · models · Giraffe.
  const heading=$('#main h1')?.textContent?.trim(),models=[...new Set((d.config?.targets||report.manifest?.config?.targets||[]).map(target=>target.model).filter(Boolean))].join(', ');
  const label=heading?`${heading}${models?` · ${models}`:''}`:'';
  if(label&&state.pageLabel!==label){state.pageLabel=label;updateTitle();}
}
function newActiveNotice() {
  if(state.active)return `<strong>A run is already active.</strong> <a href="${linkRun(state.active)}">Inspect or stop it</a> before starting another.`;
  if(state.diskActive){
    const run=state.runs.find(row=>row.id===state.diskActive);
    const title=statusLabels[runActivity(run)] || 'Running from the CLI';
    return `<strong>${title}.</strong> <a href="${linkRun(state.diskActive)}">View the CLI run</a>. You can start a web run.`;
  }
  return '';
}



function renderKneeProgress(knee) {
  if(!knee)return '';
  const throughput=knee.throughput_rps==null||knee.throughput_concurrency==null?
    (knee.measurements?'Throughput unavailable':'Awaiting first measurement'):
    `Last throughput · ${performanceNumber(knee.throughput_rps)} req/s at ${number(knee.throughput_concurrency)} concurrent`;
  return `<p class="live-progress" role="status">Knee discovery · ${escape(knee.target)} · ${counted(knee.measurements,'measurement')} collected · ${number(knee.concurrency)} concurrent · ${throughput}</p>`;
}

function renderLive() {
  cancelStopConfirmationTimer();
  state.reportRouteActive=true;
  syncReportView();
  state.detail.live_requests=stableLiveRequests(state.detail.live_requests || []);
  runViewState.enteredRun=state.detail.id;
  state.liveRendered=state.detail.id;
  runViewState.mosaicAnimated=state.detail.id;
  const d=state.detail,p=d.progress || {},c=d.config || reportConfig(d.report),events=(d.events || []).filter(e=>!String(e.event || '').startsWith('condition_')),last=events.at(-1) || {},progress={...last,...p};
  const counts=bestKnownCounts(d.report,d),secs=progress.elapsed_seconds || 0,stopping=d.state===RUN.STOPPING,stopPending=state.stopPending?.id===d.id;
  const judging=progress.phase==='judging'||String(progress.event || '').startsWith('judging_');
  const judgeDone=progress.judge_calls_completed || 0,judgeTotal=progress.judge_calls_total || 0;
  const planned=plannedRequests(d),confirmation=state.stopConfirmation?.id===d.id&&Date.now()<state.stopConfirmation.until;
  const stopReasons=liveStopReasons(d),liveError=state.liveError?.id===d.id?state.liveError.message:'';
  const activity=runActivity(d);
  const title=d.stoppable===false?'Running from the CLI':judging?'Evaluating answers':d.state===RUN.QUEUED?'Preparing run':'Running';
  const description=judging?'Target traffic finished. Evaluating generated answers against golden answers; target measurements are frozen.':'One spot per test. Select a spot for its requests and results.';
  const bounds=judging?[['Evaluator concurrency',c.judging?.concurrency],['Evaluation duration',elapsed(c.judging?.max_duration_seconds)],['Judge deadline',elapsed(c.judging?.request_timeout_seconds)],['Judge output cap',`${c.judging?.max_output_tokens} tokens`]]:[['Simultaneous limit',c.concurrency??(c.checks?.includes('knee')?'Knee discovery only · '+kneeSummary(c):'Not set')],['Maximum requests',c.max_requests??'Not set'],['Maximum duration',c.checks?.includes('knee')?kneeTimeLimit(c.max_duration_seconds):c.max_duration_seconds==null?'Not set':elapsed(c.max_duration_seconds)],['Request timeout',elapsed(c.request_timeout_seconds)],['Maximum output tokens',`${c.max_output_tokens} tokens`]];
  const activityDescription=activity==='suspended'?'Resume the CLI process from its terminal to continue.':
    activity==='no_recent_activity'?'Check the CLI terminal for progress.':null;
  patchHTML($('#main'),`<div class="page-heading"><div><div class="eyebrow">Live run <span class="mono">${escape(d.id)}</span></div><h1>${activity?statusLabels[activity]:p.phase==='saving_partial_report'?'Saving partial report…':stopping?'Stopping your check':title}</h1><p>${activityDescription || (stopping?'Stopping further work and saving the evidence collected so far.':description)}</p><p class="live-progress">${judging?`Evaluation calls · ${number(judgeDone)} of ${number(judgeTotal)}`:`${counts?(planned==null?`${number(counts.budget_counted)} requests counted`:`${number(counts.budget_counted)} of ~${number(planned)} planned requests`):`${planned==null?'':`~${number(planned)} planned requests · `}Request counts unavailable`} · ${elapsed(secs)} · limit ${c.max_requests==null?'not set':number(c.max_requests)}${counts?.budget_exempt?` · ${number(counts.budget_exempt)} exempt`:''}`}</p>${renderKneeProgress(progress.knee)}</div>${d.stoppable===false?'':`<button class="button danger" data-action="stop" aria-label="${confirmation?'Confirm stop run':'Stop run'}" ${stopping||stopPending?'disabled':''}>${icon('stop')}${stopping||stopPending?'Stopping…':confirmation?'Confirm stop':'Stop run'}</button>`}</div>
  ${renderReportToolbar()}${renderPerformance()}<section id="report-results" role="tabpanel" aria-labelledby="tab-results" data-live-key="report-results" ${runViewState.reportView.tab==='results'?'':'hidden'}><section class="panel check-verdict-summary"><h2>Checks & evidence</h2><p>${activity?'Checks have no final verdict yet.':'Checks are still running. Finished requests are not a passing check verdict.'}</p></section>
  ${d.live_request_summary?.evicted?`<p class="hint live-eviction-summary">${number(d.live_request_summary.evicted)} earlier requests outside the live window · ${Object.entries(d.live_request_summary.statuses||{}).map(([status,count])=>`${number(count)} ${escape(human(status))}`).join(' · ')}</p>`:''}${stopReasons.length?`<section class="notice warning live-stop-reason" role="status"><strong>Run stop reason</strong><ul>${stopReasons.map(reason=>`<li>${escape(reason)}</li>`).join('')}</ul></section>`:''}${renderScaleDownControl(d)}${renderTests(d.live_requests || [],{conditions:d.live_conditions || [],live:true})}${renderLiveLoadResults(d)}<div class="live-layout"><div><section class="panel live-state">${badge(activity || d.state)}<h2>${judging?escape(testLabel({...progress,scenario:'judging'})):escape(progress.scenario?scenarioLabel(progress):human(progress.event || (activity?'No phase recorded':'Preparing requests')))}</h2><p class="live-phase">${escape(progress.target || (c.targets || []).map(t=>t.name).join(', '))} · ${escape((c.targets || []).map(t=>t.model).join(', '))}</p>
</section>
  <details class="panel live-activity"><summary>Activity · last 5 events</summary><div class="event-list">${[...events].reverse().slice(0,5).map(e=>`<div class="event-row"><span class="time">${elapsed(e.elapsed_seconds)}</span><span>${escape(({request_started:'Request sent',request_completed:'Response received',timeout_warning:'Requests timing out',run_started:'Run started',run_stopping:'Stopping run',run_completed:'Run complete',judging_started:'Answer evaluation started',judging_progress:'Evaluating answers'})[e.event] || human(e.event || 'Progress'))}${e.scenario?` · ${escape(scenarioLabel(e))}`:''}</span></div>`).join('')||'<p class="hint">No events recorded yet.</p>'}</div></details></div>
  <aside class="panel run-preview">${renderPhases(d.phases || events)}<h3>${judging?'Evaluation limits':'Limits'}</h3>${judging?'<p>Separate limits apply to the configured judges.</p>':''}<dl class="bound-list">${bounds.map(([k,v])=>`<div><dt>${escape(k)}</dt><dd>${escape(v)}</dd></div>`).join('')}</dl><hr><p class="hint">${judging?'Incomplete panels, evaluation failures and ties leave answers unscored.':'Finished requests include responses, failures, timeouts and cancellations. Scheduled requests can also use budget without being sent to the endpoint.'}</p></aside></div><div id="live-error" class="error-message" role="alert" ${liveError?'':'hidden'}>${escape(liveError)}</div>${renderAllRequests(d.live_requests || [],{budget:c.max_requests,live:true,requestCounts:counts})}${renderDiagnostics(d.report,d)}</section>`,{landing:true});
  syncAllRequestsFilter();
  const dialog=$('#request-dialog'),status=dialog?.open?$('.live-request-status',dialog):null,record=status&&(d.live_requests || []).find(r=>String(r.slot)===status.dataset.statusSlot);
  if(record){if(status.getAttribute('data-request-id')!==String(record.id || '')){cancelLandings(status);status.setAttribute('data-request-id',record.id || '');}patchHTML(status,badge(requestStatus(record)),{landing:true});const identity=$('.request-identity',dialog);if(identity)patchHTML(identity,identity.getAttribute('data-condition-request-context')?conditionEvidenceIdentityText(JSON.parse(identity.getAttribute('data-condition-request-context'))):requestIdentityContent(record,d.live_requests));}
  syncPerformanceSelection();refreshSpotTip();refreshConditionDialog();loadDetailPlan();scheduleStopConfirmationReset();
}
const savedRecheckChecks={first_output:'First answer',correctness:'Answer correctness'};
let savedAnalysisRequest=null;
let analysisHistoryRequest=null;
let experimentHistory=[];
function savedAnalysisChoices() {
  const detail=state.detail;
  if(detail?.state!==RUN.COMPLETED||!detail.report||detail.report.observations?.interrupted)return {recheck:{},load:[]};
  const selected=reportConfig(detail.report).checks;
  const checks=(detail.report.checks||[]).filter(row=>row.required!==false
    &&(Array.isArray(selected)?selected.includes(row.id):!/^not selected\b/i.test(row.summary||'')));
  const recheck={};
  for(const [id,label] of Object.entries(savedRecheckChecks)){
    const targets=[...new Set(checks.filter(row=>row.id===id&&row.status!=='skipped'
      &&(id!=='correctness'||row.metrics?.correctness_reassessment)).map(row=>row.target))];
    if(targets.length)recheck[id]={label,targets};
  }
  const load=checks.filter(row=>row.id==='load'&&row.metrics?.points?.some(point=>point.id));
  return {recheck,load};
}
function renderSavedAnalysisActions() {
  const {recheck,load}=savedAnalysisChoices();
  if(!Object.keys(recheck).length&&!load.length)return '';
  return `<section class="saved-analysis-actions" aria-label="Saved run analysis">
    ${Object.keys(recheck).length?'<button type="button" class="button small" data-action="saved-recheck">Recheck saved result</button>':''}
    ${load.length?'<button type="button" class="button small" data-action="saved-experiment">Compare Load pairs</button>':''}
  </section>`;
}
function analysisOptions(choices,selected) {
  return choices.map(([value,label])=>`<option value="${escape(value)}"${value===selected?' selected':''}>${escape(label)}</option>`).join('');
}
function focusAnalysis(control,block='center') {
  control?.focus({preventScroll:true});
  control?.scrollIntoView?.({block,inline:'nearest'});
}
function analysisSelect(name,label,options,descriptionId) {
  return `<label>${escape(label)}<select name="${name}" required${descriptionId?` aria-describedby="${descriptionId}"`:''}>${options}</select>
    ${descriptionId?`<small id="${descriptionId}" class="hint"></small>`:''}</label>`;
}
function showAnalysisDialog(mode,title,body,submit) {
  const dialog=$('#saved-analysis-dialog');
  dialog.setAttribute('data-route',location.hash);
  dialog.innerHTML=`<form id="saved-analysis-form" data-mode="${mode}">
    <div class="dialog-head"><h2 id="saved-analysis-title">${escape(title)}</h2><button type="button" class="button ghost" data-action="close-analysis" aria-label="Close ${escape(title)}">✕</button></div>
    <div class="dialog-body">
      ${body}<p class="error-message" id="analysis-error" role="alert" hidden></p>
      <p class="sr-only" id="analysis-announcement" role="status"></p>
      <div id="analysis-output"></div>
    </div>
    <div class="dialog-footer"><button type="button" class="button" data-action="close-analysis">Close</button>
    <button type="submit" class="button primary"${mode==='experiment'?' disabled':''}>${escape(submit)}</button></div>
  </form>`;
  dialog.showModal();
  return $('#saved-analysis-form',dialog);
}
function clearAnalysis(form) {
  if(savedAnalysisRequest?.form===form){savedAnalysisRequest.controller?.abort();savedAnalysisRequest=null;}
  $('#analysis-output',form).innerHTML='';
  $('#analysis-announcement',form).textContent='';
  $('#analysis-error',form).hidden=true;
  const fieldError=$('#analysis-field-error',form);
  if(fieldError)fieldError.parentNode.removeChild(fieldError);
  $$('[aria-invalid="true"]',form).forEach(node=>{
    node.removeAttribute('aria-invalid');
    if(node.name==='min_correctness'||node.name==='first_output_ms')node.setAttribute('aria-describedby','analysis-limit-hint');
    else if(node.name==='point_id')node.setAttribute('aria-describedby','analysis-point-description');
    else node.removeAttribute('aria-describedby');
  });
  const button=$('[type="submit"]',form);
  button.disabled=form.dataset.mode==='experiment'&&(analysisHistoryRequest?.form===form||!$('[data-analysis-pair]',form));
  button.textContent=form.dataset.mode==='experiment'?'Compare pairs':'Recheck';
}
function closeSavedAnalysis() {
  const dialog=$('#saved-analysis-dialog'),form=$('#saved-analysis-form',dialog);
  if(analysisHistoryRequest?.form===form){
    analysisHistoryRequest.controller?.abort();
    analysisHistoryRequest=null;
  }
  if(form)clearAnalysis(form);
  dialog.close();
}
function recheckFields(id,choice,selected) {
  const correctness=id==='correctness';
  return analysisSelect('target','Target',analysisOptions(choice.targets.map(name=>[name,name]),selected))+
    `<label>${correctness?'Revised minimum accuracy':'Revised First answer limit (ms)'}
    <input name="${correctness?'min_correctness':'first_output_ms'}" type="number" required step="any"${correctness?' min="0" max="1"':''} aria-describedby="analysis-limit-hint"><small id="analysis-limit-hint" class="hint">${correctness?'Use a fraction from 0 to 1.':'Enter a positive number in milliseconds.'}</small></label>`;
}
function openSavedRecheck() {
  const {recheck}=savedAnalysisChoices(),ids=Object.keys(recheck);
  if(!ids.length)return;
  const form=showAnalysisDialog('recheck','Recheck saved result',`<p class="hint">Same requests, revised limit. The saved verdict stays as recorded.</p>
    <div class="analysis-fields">${analysisSelect('check','Check',analysisOptions(ids.map(id=>[id,recheck[id].label])))}
    <div class="analysis-fields" id="analysis-recheck-fields">${recheckFields(ids[0],recheck[ids[0]])}</div></div>`,'Recheck');
  focusAnalysis($('[name="check"]',form));
}
function loadAnalysisPoints(target) {
  const row=savedAnalysisChoices().load.find(row=>row.target===target);
  return (row?.metrics.points||[]).filter(point=>point.id).map(point=>[point.id,loadPointLabel(point)]);
}
function syncAnalysisPoint(form) {
  const select=$('[name="point_id"]',form);
  $('#analysis-point-description',form).textContent=select.selectedOptions?.[0]?.textContent
    || Array.from($$('option',select)).find(option=>option.getAttribute('value')===select.value)?.textContent
    || $('option',select)?.textContent || '';
}
function analysisRunOptions(selected) {
  const choices=experimentHistory.map(row=>{
    const model=(row.targets||[]).map(target=>target.model).filter(Boolean).join(', ');
    return [row.id,[row.id,model,row.started_at?date(row.started_at):''].filter(Boolean).join(' · ')];
  });
  if(selected&&!choices.some(([id])=>id===selected))choices.unshift([selected,`${selected} · unavailable in History`]);
  return analysisOptions([['','Choose a run'],...choices],selected);
}
function addAnalysisPair(form,{a='',focus=true}={}) {
  const pairs=$('#analysis-pairs',form),index=pairs.children?.length??$$('[data-analysis-pair]',pairs).length;
  const pair=document.createElement('fieldset');
  pair.setAttribute('data-analysis-pair','');
  pair.innerHTML=`<legend>Pair ${index+1}</legend><div class="analysis-fields">
    ${analysisSelect('a_id','Run A',analysisRunOptions(a))}${analysisSelect('b_id','Run B',analysisRunOptions(''))}
    ${analysisSelect('order','Execution order',analysisOptions([['AB','A then B'],['BA','B then A']]))}
    <button type="button" class="text-button" data-action="analysis-remove-pair">Remove pair</button>
  </div>`;
  pairs.insertBefore(pair,null);
  clearAnalysis(form);
  if(focus)focusAnalysis($('[name="a_id"]',pair));
}
async function loadAnalysisHistory(form) {
  if(analysisHistoryRequest?.form===form)return;
  const visit=reportToken(),dialog=$('#saved-analysis-dialog');
  const controller=typeof AbortController==='function'?new AbortController():null;
  const request={form,controller};analysisHistoryRequest=request;
  const current=()=>analysisHistoryRequest===request&&dialog.open&&dialog.dataset.route===location.hash&&sameReportVisit(visit);
  const status=$('#analysis-history-status',form),refresh=$('[data-action="analysis-refresh-history"]',form);
  const firstLoad=!form.hasAttribute('data-history-loaded');
  clearAnalysis(form);
  status.textContent='Loading run history…';refresh.setAttribute('aria-disabled','true');
  try {
    const data=await api('/api/runs',{signal:controller?.signal,cache:'no-store'});
    if(!current())return;
    experimentHistory=(data.runs||[]).filter(row=>row.id&&!activeState(row));
    const runFields=$$('[data-analysis-pair] select',form).filter(field=>field.getAttribute('name')!=='order');
    for(const field of runFields)field.innerHTML=analysisRunOptions(field.value);
    if(experimentHistory.length&&firstLoad){
      form.setAttribute('data-history-loaded','');
      addAnalysisPair(form,{a:visit.id,focus:false});
    }
    $('[data-action="analysis-add-pair"]',form).hidden=!experimentHistory.length;
    status.textContent=experimentHistory.length?(firstLoad?'':'Run history refreshed.'):'Run history is empty.';
  }catch(error){
    if(current())status.textContent=error.message;
  }finally {
    if(current()){
      analysisHistoryRequest=null;
      refresh.removeAttribute('aria-disabled');
      $('[type="submit"]',form).disabled=!$('[data-analysis-pair]',form);
    }
  }
}
function openSavedExperiment() {
  const {load}=savedAnalysisChoices();if(!load.length)return;
  experimentHistory=[];
  const form=showAnalysisDialog('experiment','Compare Load pairs',`<p class="hint">Choose two saved runs per pair. A and B stay fixed when you change which ran first.</p>
    <div class="analysis-fields">${analysisSelect('target','Target',analysisOptions(load.map(row=>[row.target,row.target])))}
    ${analysisSelect('point_id','Load point',analysisOptions(loadAnalysisPoints(load[0].target)),'analysis-point-description')}</div>
    <div id="analysis-pairs"></div>
    <p id="analysis-history-status" class="hint" role="status"></p>
    <div class="actions"><button type="button" class="button small" data-action="analysis-refresh-history">Refresh History</button>
    <button type="button" class="button small" data-action="analysis-add-pair" hidden>Add pair</button></div>`,'Compare pairs');
  syncAnalysisPoint(form);
  focusAnalysis($('[name="target"]',form));
  loadAnalysisHistory(form);
}
function handleSavedAnalysisClick(action,event) {
  if(action==='saved-recheck'){openSavedRecheck();return true;}
  if(action==='saved-experiment'){openSavedExperiment();return true;}
  const form=event.target.closest('#saved-analysis-form');if(!form)return false;
  if(action==='close-analysis')closeSavedAnalysis();
  else if(action==='analysis-refresh-history')loadAnalysisHistory(form);
  else if(action==='analysis-add-pair')addAnalysisPair(form);
  else if(action==='analysis-remove-pair'){
    const pair=event.target.closest('[data-analysis-pair]');
    pair.parentNode.removeChild(pair);
    $$('[data-analysis-pair] legend',form).forEach((legend,index)=>{legend.textContent=`Pair ${index+1}`;});
    clearAnalysis(form);
    focusAnalysis($('[data-action="analysis-add-pair"]',form).hidden
      ?$('[data-action="analysis-refresh-history"]',form):$('[data-action="analysis-add-pair"]',form));
  }else return false;
  return true;
}
function handleSavedAnalysisEdit(event) {
  const form=event.target.closest?.('#saved-analysis-form');if(!form)return false;
  clearAnalysis(form);
  if(event.type==='change'&&event.target.name==='check'){
    const id=event.target.value;
    const target=$('[name="target"]',form).value;
    $('#analysis-recheck-fields',form).innerHTML=recheckFields(id,savedAnalysisChoices().recheck[id],target);
  }
  if(event.type==='change'&&form.dataset.mode==='experiment'&&event.target.name==='target'){
    $('[name="point_id"]',form).innerHTML=analysisOptions(loadAnalysisPoints(event.target.value));
    syncAnalysisPoint(form);
  }
  if(event.target.name==='point_id')syncAnalysisPoint(form);
  return true;
}
function analysisError(form,message,field=null) {
  if(!field){
    const error=$('#analysis-error',form);
    error.textContent=message;error.hidden=false;
    error.scrollIntoView?.({block:'center',inline:'nearest'});
    return;
  }
  const error=document.createElement('small');
  error.id='analysis-field-error';error.className='error-message';
  error.setAttribute('role','alert');error.textContent=message;
  field.parentNode.insertBefore(error,null);
  field.setAttribute('aria-invalid','true');field.setAttribute('aria-describedby',error.id);
  field.focus({preventScroll:true});
  field.parentNode.scrollIntoView?.({block:'center',inline:'nearest'});
}
async function submitSavedAnalysis(event) {
  event.preventDefault();
  const form=event.target,button=$('[type="submit"]',form),dialog=$('#saved-analysis-dialog');
  if(button.disabled)return;
  clearAnalysis(form);
  const visit=reportToken(),target=$('[name="target"]',form).value,mode=form.dataset.mode;
  let path,payload,limit;
  if(mode==='recheck'){
    const correctness=$('[name="check"]',form).value==='correctness',key=correctness?'min_correctness':'first_output_ms';
    limit=$(`[name="${key}"]`,form);
    const value=Number(limit.value);
    if(!limit.value.trim()||!Number.isFinite(value)||(correctness?(value<0||value>1):value<=0)){
      analysisError(form,correctness?'Enter a finite accuracy fraction from 0 to 1.':'Enter a finite positive number of milliseconds.',limit);
      return;
    }
    path=`${runPath(visit.id)}/recheck`;payload={target,[key]:value};
  }else {
    const pairs=$$('[data-analysis-pair]',form).map(row=>Object.fromEntries(['a_id','b_id','order'].map(key=>[key,$(`[name="${key}"]`,row).value])));
    if(!pairs.length)return;
    path='/api/experiments';payload={target,point_id:$('[name="point_id"]',form).value,pairs};
  }
  const controller=typeof AbortController==='function'?new AbortController():null;
  const request={form,controller};savedAnalysisRequest=request;button.disabled=true;
  const current=()=>savedAnalysisRequest===request&&dialog.open&&dialog.dataset.route===location.hash&&sameReportVisit(visit);
  const progress=$('#analysis-announcement',form),output=$('#analysis-output',form);
  progress.textContent='Analyzing saved reports…';
  button.textContent='Analyzing…';
  try {
    const result=await api(path,{method:'POST',body:JSON.stringify(payload),signal:controller?.signal});
    if(!current())return;
    output.innerHTML=mode==='recheck'?renderRecheckAnalysis(result):renderExperimentAnalysis(result,payload.pairs);
    progress.textContent='Analysis complete.';
    const heading=$('h3',output);
    focusAnalysis(heading,'start');
  }catch(error) {
    if(!current())return;
    const parts=error.errors?.[0]?.field?.split('.')||[];
    const row=parts[0]==='pairs'?$$('[data-analysis-pair]',form)[Number(parts[1])]:form;
    const field=['a_id','b_id','order','target','point_id','first_output_ms','min_correctness'].includes(parts.at(-1))
      &&row?$(`[name="${parts.at(-1)}"]`,row):limit;
    analysisError(form,error.message,field);
    progress.textContent='';
  }finally{
    if(current()){savedAnalysisRequest=null;button.disabled=false;button.textContent=mode==='recheck'?'Recheck':'Compare pairs';}
  }
}

const analysisValue=value=>value==null?'Unavailable':typeof value==='boolean'?(value?'Yes':'No'):String(value);
function analysisMetrics(values,{summary=false}={}) {
  const fullPrecision=[];
  const metrics=values.map(([label,value,{exact=false,signed=false,percent=false,wide=false}={}])=>{
    const numeric=typeof value==='number';
    let formatted=analysisValue(value);
    if(numeric){
      const sign=signed&&value>0?'+':'';
      if(percent){
        const scaled=value*100, rounded=Number(scaled.toPrecision(6));
        formatted=`${rounded}%`;
        if(rounded/100!==value)fullPrecision.push([`${label} (fraction)`,String(value)]);
      }else if(!exact&&formatted.length>10){
        const rounded=Number(value.toPrecision(6));
        formatted=sign+(Math.abs(rounded)>=1e7?rounded.toExponential():String(rounded));
        if(rounded!==value)fullPrecision.push([label,sign+value]);
      }else formatted=sign+formatted;
    }
    return `<div class="metric${numeric?'':' analysis-text-metric'}${wide?' analysis-wide-metric':''}"><dt>${escape(label)}</dt><dd>${escape(formatted)}</dd></div>`;
  }).join('');
  return `<dl class="analysis-metrics${summary?' analysis-summary':''}">${metrics}</dl>${fullPrecision.length?
    `<details class="analysis-exact-values"><summary>Full precision</summary><dl>${fullPrecision.map(([label,value])=>
      `<div><dt>${escape(label)}</dt><dd class="mono">${escape(value)}</dd></div>`).join('')}</dl></details>`:''}`;
}
function renderRecheckAnalysis(result) {
  const correctness=result.check_id==='correctness';
  const side=(label,value)=>`<article class="analysis-card"><h4>${label} ${badge(value.status)}</h4>
    ${analysisMetrics(correctness?[
      ['Minimum accuracy (fraction)',value.min_correctness,{exact:true}],['Accuracy (fraction)',value.accuracy],
      ['Correct',value.correct],['Scored',value.scored],['Completed',value.completed],['Attempted',value.attempted],
    ]:[['Limit (ms)',value.limit_ms??'No limit set',{exact:true}],['Measured p95 (ms)',value.p95_ms],['Eligible samples',value.eligible_count]])}
    <p>${escape(analysisValue(value.reason))}</p></article>`;
  return `<h3 tabindex="-1">${correctness?'Answer correctness':'First answer'} · ${escape(result.target)}</h3>
    <p class="hint">Saved run <span class="mono">${escape(result.run_id)}</span></p>
    ${result.caveat?`<p class="hint">${escape(result.caveat)}</p>`:''}
    <div class="analysis-columns">${side('Original',result.original)}${side('Revised',result.revised)}</div>`;
}
const analysisDeltaLabels={
  correct_work_per_second:'Correct, timely answers/s',completed_requests_per_second:'Completed requests/s',
  aggregate_output_tokens_per_second:'Output tokens/s',generation_p50_tokens_per_second:'Generation p50 (tokens/s)',
  generation_p95_tokens_per_second:'Generation p95 (tokens/s)',correct_fraction:'Correct fraction',
  first_answer_p50_ms:'First answer p50 (ms)',first_answer_p95_ms:'First answer p95 (ms)',
  completion_p50_ms:'Completion p50 (ms)',completion_p95_ms:'Completion p95 (ms)',error_rate:'Error rate (fraction)',
};
function analysisDeltas(values) {
  return analysisMetrics(Object.entries(analysisDeltaLabels).map(([key,label])=>[label,values[key],{signed:true}]));
}
function loadCohortAnalysis(obs,previousReasons=[]) {
  const {counts={},coverage={},timing={},rates={},goodput={},window:recordedWindow={},outcomes={},lengths={},generation={}}=obs;
  const generationIssues=[];
  if(generation.count!==counts.valid)generationIssues.push('missing samples');
  if(timing.generation_status==='client_delayed')generationIssues.push('client scheduling delay');
  else if(timing.generation_status!=='qualified')generationIssues.push('timing evidence unavailable');
  if(coverage.request_records_complete===false)generationIssues.push('incomplete request records');
  const generationNote=generationIssues.length?` · ${generation.count?'raw only, ':''}${generationIssues.join(', ')}`:'';
  const reasons=[...new Set([obs.reason,goodput.reason])].filter(reason=>reason&&!previousReasons.includes(reason));
  return `${reasons.map(reason=>`<p class="hint">${escape(reason)}</p>`).join('')}${analysisMetrics([
    ['Scheduled',counts.scheduled],['Dispatched',counts.dispatched],['Sent',counts.sent],['Recorded',counts.recorded],
    ['Completed',counts.completed],['Valid',counts.valid],['Scored',counts.scored],['Correct',counts.correct],
    ['Scored share of valid',coverage.score_fraction,{percent:true}],['Correct share of scored',coverage.correct_fraction,{percent:true}],
    ['Request records complete',coverage.request_records_complete],['Errors',outcomes.errors],['Error rate',outcomes.error_rate,{percent:true}],
    ['First answer p50 (ms)',timing.first_answer_p50_ms],['First answer p95 (ms)',timing.first_answer_p95_ms],
    ['Completion p50 (ms)',timing.completion_p50_ms],['Completion p95 (ms)',timing.completion_p95_ms],
    ['Timing clock',timing.clock],[`Generation p50 (tokens/s)${generationNote}`,generation.p50],
    ['Generation samples',counts.valid==null?generation.count:`${generation.count}/${counts.valid}`],
    ['Total output tokens',lengths.total_output_tokens],['Answer length p50 (tokens)',lengths.output_tokens?.p50],
    ['Completed requests/s',rates.completed_requests_per_second],['Output tokens/s',rates.aggregate_output_tokens_per_second],
    ['Correct, timely answers/s',goodput.value],['Goodput qualification',goodput.state&&human(goodput.state)],
    ['Correct answers within limits',goodput.timely_correct],
    ...(obs.window?[
      ['Sending window (s)',recordedWindow.sending_seconds],['Drain window (s)',recordedWindow.drain_seconds],
      ['Observation window (s)',recordedWindow.observation_seconds],['Completed during drain',recordedWindow.completed_during_drain],
    ]:[]),
  ])}`;
}
const savedServerMetricLabels={
  spec_decode_drafts:'Drafts',spec_decode_draft_tokens:'Proposed tokens',spec_decode_accepted_tokens:'Accepted tokens',
  spec_decode_proposal_length:'Proposed tokens per draft',spec_decode_acceptance_ratio:'Acceptance fraction',
  spec_decode_sglang_acceptance_length:'SGLang accepted tokens per forward',
  spec_decode_sglang_acceptance_ratio:'SGLang acceptance fraction',
};
function experimentSide(label,side,folder) {
  const {observation:obs,serving_telemetry:telemetry}=side||{};
  const rankLabels={tp_rank:'TP',dp_rank:'DP',ep_rank:'EP',pp_rank:'PP'};
  const serverValues=Object.entries(telemetry?.metrics||{}).filter(([,row])=>row?.value!=null).flatMap(([key,row])=>{
    const metric=savedServerMetricLabels[key]||human(key);
    if(!Array.isArray(row.value))return [[metric,row.value]];
    return row.value.map((series,index)=>{
      const ranks=Object.entries(rankLabels).filter(([rank])=>Object.hasOwn(series.labels||{},rank))
        .map(([rank,name])=>`${name} ${series.labels[rank]}`).join(', ');
      return [`${metric} · ${ranks||`Series ${index+1}`}`,series.acceptance_length??series.acceptance_ratio];
    });
  });
  return `<article class="analysis-card"><h5>Run ${label}</h5>
    <p class="mono">${escape(side?.run_id||folder)}</p>
    ${!side?.run_id?`<p class="hint">Saved run ID unavailable.</p>`:side.run_id!==folder?`<p class="hint">History entry ${escape(folder)}</p>`:''}
    <p>Run acceptance ${side?.acceptance?badge(side.acceptance):'Unavailable'}</p>
    ${obs?`<p>Load acceptance ${obs.status?badge(obs.status):'Unavailable'}</p>
      <p>Delivery · ${escape(obs.delivery?.state?human(obs.delivery.state):'Unavailable')}${obs.delivery?.reason?` · ${escape(obs.delivery.reason)}`:''}</p>
      ${loadCohortAnalysis(obs,[obs.delivery?.reason])}${(obs.groups||[]).map(group=>`<details><summary>${escape(loadShapeLabel(group.shape||'unknown_unknown'))}${group.status?' '+badge(group.status):''}</summary>
      ${loadCohortAnalysis(group,[obs.reason,obs.delivery?.reason,obs.goodput?.reason])}</details>`).join('')}`:'<p class="hint">Load observations unavailable.</p>'}
    ${serverValues.length?`<details><summary>Speculative decoding · server-wide</summary><p class="hint">${escape(telemetry.attribution)}</p>${analysisMetrics(serverValues)}</details>`:''}
  </article>`;
}
function experimentDeployment(diff) {
  if(!diff)return '';
  const launch=diff.launch_comparison||{};
  const value=(input,unset)=>{
    if(input==null&&unset)return 'not set';
    if(input?.method&&input.num_speculative_tokens!=null){
      const count=input.num_speculative_tokens;
      return `${input.method}, ${count} speculative token${count===1?'':'s'}`;
    }
    return analysisValue(input);
  };
  const comparison=(a,b,change)=>`A ${value(a,change==='added')} → B ${value(b,change==='removed')}`;
  const measurement=fact=>analysisValue(fact?.value)+(fact?.status?` (${human(fact.status).toLowerCase()})`:'');
  const changes=(diff.fields||[]).filter(row=>row.change!=='no_observed_change').map(row=>{
    const sources=['reported','declared','configured'].filter(source=>row.baseline?.[source]||row.current?.[source]);
    const values=sources.map(source=>
      `${source} · A ${measurement(row.baseline?.[source])} → B ${measurement(row.current?.[source])}`);
    return [human(row.field),[human(row.change),...values].join(' · '),{wide:values.length>0}];
  });
  return `<details><summary>Deployment evidence${diff.confounded?' · additional changes':''}</summary>
    ${analysisMetrics([
      ...changes,
      ...(diff.continuity?[['A continuity',diff.continuity.baseline],['B continuity',diff.continuity.current]]:[]),
      ...(launch.status?[['Launch setting comparison',human(launch.status)]]:[]),
      ...(diff.unknown_fields?.length?[['Unknown fields',diff.unknown_fields.map(human).join(', '),{wide:true}]]:[]),
    ])}
    ${diff.interpretation?`<p class="hint">${escape(diff.interpretation)}</p>`:''}
    ${(launch.settings||[]).map(row=>`<p>${escape([row.flag,row.source,human(row.change),
      comparison(row.baseline,row.current,row.change),row.intended&&'intended change'].filter(Boolean).join(' · '))}</p>`).join('')}
    ${(launch.warnings||[]).map(message=>`<p class="hint">${escape(message)}</p>`).join('')}
  </details>`;
}
function renderExperimentAnalysis(result,inputs) {
  const {summary}=result;
  return `<h3 tabindex="-1">Load pair results · ${escape(result.target)}</h3>
    <p class="hint">${escape(result.point_id)}</p>
    ${analysisMetrics([['Attempted',summary.attempted],['Matched',summary.matched],['Invalid',summary.invalid]],{summary:true})}
    ${Object.keys(summary.orders||{}).length?`<ul class="analysis-order-counts hint">${Object.entries(summary.orders).map(([order,counts])=>
      `<li>${order==='AB'?'A then B':'B then A'} · ${escape(counts.matched)} of ${escape(counts.attempted)} matched</li>`).join('')}</ul>`:''}
    <p>${escape(result.interpretation)}</p>
    <p class="hint">${escape(result.delta_direction)}</p>
    ${result.pairs.map((pair,index)=>`<section class="analysis-card analysis-pair-result">
      <h4>Pair ${index+1} · ${pair.order==='BA'?'B then A':'A then B'} ${badge(pair.status,pair.status==='matched'?'Matched':'Invalid')}</h4>
      ${pair.reasons?.length?`<ul>${pair.reasons.map(reason=>`<li>${escape(reason)}</li>`).join('')}</ul>`:''}
      ${pair.warnings?.length?`<ul class="hint">${pair.warnings.map(warning=>`<li>${escape(warning)}</li>`).join('')}</ul>`:''}
      ${pair.baseline?.status?`<p>Target baseline comparison ${badge(pair.baseline.status)}</p>`:''}
      ${pair.baseline?.point?`<p>Selected Load point baseline comparison ${pair.baseline.point.status?badge(pair.baseline.point.status):'Unavailable'}${pair.baseline.point.reason?` · ${escape(pair.baseline.point.reason)}`:''}</p>`:''}
      ${pair.identity_changes?.length?`<p>Changed identity fields · ${escape(pair.identity_changes.map(human).join(', '))}</p>`:''}
      ${experimentDeployment(pair.deployment_differences)}
      ${pair.deltas?`<h5>Observed differences</h5>${analysisDeltas(pair.deltas)}`:'<p class="hint">Comparative differences unavailable.</p>'}
      ${Object.entries(pair.group_deltas||{}).map(([shape,deltas])=>`<details><summary>${escape(loadShapeLabel(shape))} · differences</summary>${analysisDeltas(deltas)}</details>`).join('')}
      <div class="analysis-columns">${experimentSide('A',pair.a,inputs[index]?.a_id)}${experimentSide('B',pair.b,inputs[index]?.b_id)}</div>
    </section>`).join('')}`;
}

function openBaselineDialog(){
  const report=state.detail.report,dialog=$('#baseline-dialog');dialog.className='baseline-form';dialog.innerHTML=`<form id="baseline-form"><div class="dialog-head"><div><div class="eyebrow">Explicit reference run</div><h2 id="baseline-title">Save baseline</h2></div><button type="button" class="button ghost" data-action="close-dialog" aria-label="Close save baseline">✕</button></div><div class="dialog-body"><p class="hint">Save this exact report for future comparisons. Its recorded outcome is ${escape(statusLabels[report.overall] || report.overall)}.</p><div class="fields">${field('baseline_name','Baseline name','',{required:true,full:true,placeholder:'e.g. before-runtime-upgrade'})}</div><p class="hint" style="margin-top:12px">Existing baselines are preserved unless you explicitly replace one.</p><div id="baseline-error" class="error-message" role="alert" hidden></div><label class="replace-row" id="replace-row" hidden><input name="replace" type="checkbox">Replace the existing baseline with this name</label></div><div class="dialog-footer"><button type="button" class="button" data-action="close-dialog">Cancel</button><button type="submit" class="button primary" id="save-baseline">Save baseline</button></div></form>`;dialog.showModal();}
// Closing a chooser does not cancel a comparison already being saved.
const pendingComparisons=new Set();
let baselinesSequence=0,baselinesCacheSequence=0,baselineConfirmationClock=0,comparisonDialogSequence=0;
const baselineConfirmations=new Map();
function beginBaselineRead(){return {sequence:++baselinesSequence,confirmed:baselineConfirmationClock};}
function reconcileBaselines(list,read){
  // A newer completed list is authoritative, including entries it removed.
  const merged=new Map((baselinesCacheSequence>read.sequence?state.baselines:list).map(item=>[item.id,item]));
  for(const item of state.baselines)if(baselineConfirmations.get(item.id)>read.confirmed)merged.set(item.id,item);
  return [...merged.values()];
}
async function refreshBaselines(read=beginBaselineRead()){
  const r=await api('/api/baselines'),list=reconcileBaselines(r.baselines||[],read);
  if(read.sequence===baselinesSequence){
    state.baselines=list;baselinesCacheSequence=read.sequence;
  }
  return list;
}
function mergeBaseline(summary){if(!summary?.id)return;baselineConfirmations.set(summary.id,++baselineConfirmationClock);const index=state.baselines.findIndex(item=>item.id===summary.id);if(index<0)state.baselines.push(summary);else state.baselines[index]=summary;}
async function openComparisonDialog() {
  const t=reportToken(),id=t.id;
  if(!id||state.detail.state!==RUN.COMPLETED)return;
  if(pendingComparisons.has(id)){toast('A comparison is still being saved for this run.');return;}
  const s=++comparisonDialogSequence;
  try {
    const read=beginBaselineRead(),list=await refreshBaselines(read);
    if(s!==comparisonDialogSequence||!sameReportVisit(t)||pendingComparisons.has(id))return;
    const choices=reconcileBaselines(list,read).filter(item=>item.run_id!==id);
    const dialog=$('#comparison-dialog');
    dialog.className='baseline-form';
    dialog.innerHTML=`<form id="comparison-form" data-run-id="${escape(id)}"><div class="dialog-head"><h2 id="comparison-title">Compare with saved baseline</h2><button type="button" class="button ghost" data-action="close-dialog" aria-label="Close comparison">✕</button></div><div class="dialog-body"><p>Compare the recorded results. No new requests will be sent to your endpoint.</p>${choices.length?`<label for="saved-baseline-choice">Saved baseline</label><select id="saved-baseline-choice" name="baseline_id" required>${choices.map(item=>`<option value="${escape(item.id)}"${item.id===state.detail.baseline_id?' selected':''}>${escape(item.name)} · ${escape(date(item.saved_at))}</option>`).join('')}</select>`:'<p>No other saved baselines yet. Open a different completed run and choose “Save as reference baseline”, then return here.</p>'}<div id="comparison-error" class="error-message" role="alert" hidden></div></div><div class="dialog-footer"><button type="button" class="button" data-action="close-dialog">Cancel</button><button type="submit" class="button primary"${choices.length?'':' disabled'}>Compare saved results</button></div></form>`;
    dialog.showModal();
  }catch(error){if(s===comparisonDialogSequence&&sameReportVisit(t))toast(error.message);}
}
async function compareSavedRun(event) {
  event.preventDefault();
  const form=event.target,id=form.dataset.runId,t=reportToken(),dialog=$('#comparison-dialog');
  const own=()=>sameReportVisit(t)&&form.isConnected&&dialog?.open;
  if(state.detail?.id!==id||pendingComparisons.has(id))return;
  const button=form.querySelector('[type="submit"]'),error=form.querySelector('#comparison-error');
  pendingComparisons.add(id);
  const write=beginRunWrite(id,'compare');
  button.disabled=true;error.hidden=true;
  try {
    const result=await api(`${runPath(id)}/compare`,{method:'POST',body:JSON.stringify({baseline_id:new FormData(form).get('baseline_id')})});
    confirmRunWrite(id,write);
    if(!reportStillShown(t)&&!write.entry.readers)return;
    const detail=reconcileRunDetail(await fetchRunDetail(id,{handoff:true}));
    if(!reportStillShown(t))return;
    state.detail=detail;runViewState.comparisonFilter=null;runViewState.comparisonCheck='all';runViewState.tab='baseline';
    resetPerformance();
    if(own()){
      dialog.close();
      chooseReportTab('results');renderDetail();
      const section=$('#report-baseline-reference');
      if(section){section.open=true;section.scrollIntoView?.({block:'start'});$('summary',section)?.focus({preventScroll:true});}
    }else{
      if(runViewState.reportView.tab==='performance')loadPerformance({force:true});
      renderDetail();
    }
    if(sameReportVisit(t))toast(result.warning||'Comparison saved. No new requests were sent.');
  }catch(failure){if(sameReportVisit(t)){error.textContent=failure.message;error.hidden=false;}}
  finally{pendingComparisons.delete(id);finishRunWrite(id,write);button.disabled=false;}
}
async function saveBaseline(event){
  event.preventDefault();
  const t=reportToken(),form=event.target,dialog=$('#baseline-dialog'),data=new FormData(form),name=String(data.get('baseline_name')).trim();
  const button=form.querySelector('#save-baseline'),error=form.querySelector('#baseline-error'),replaceRow=form.querySelector('#replace-row');
  const own=()=>sameReportVisit(t)&&form.isConnected&&dialog?.open;
  button.disabled=true;error.hidden=true;
  let result;
  try{result=await api('/api/baselines',{method:'POST',body:JSON.stringify({run_id:t.id,name,replace:data.has('replace')})});}
  catch(e){
    if(own()){error.textContent=e.message;error.hidden=false;if(e.status===409)replaceRow.hidden=false;}
    else if(sameReportVisit(t))toast(`Baseline “${name}” was not saved: ${e.message}`);
    button.disabled=false;return;
  }
  mergeBaseline(result);
  try{await refreshBaselines();}catch{}
  if(own())dialog.close();
  if(reportStillShown(t))renderDetail();
  if(sameReportVisit(t))toast(`Saved as baseline “${name}”. Open another completed run and choose Compare with baseline, or select it before a new run.`);
  button.disabled=false;
}
let stopConfirmationTimer=null,stopConfirmationEpoch=0;
function cancelStopConfirmationTimer({reset=false}={}) {
  if(stopConfirmationTimer!=null&&typeof clearTimeout==='function')clearTimeout(stopConfirmationTimer);
  stopConfirmationTimer=null;stopConfirmationEpoch++;
  if(reset||state.stopConfirmation?.id!==state.detail?.id||!activeState(state.detail))state.stopConfirmation=null;
}
function scheduleStopConfirmationReset() {
  const confirmation=state.stopConfirmation;if(!confirmation||typeof setTimeout!=='function')return;
  const epoch=stopConfirmationEpoch,version=state.routeVersion,id=state.detail.id,hash=typeof location==='undefined'?'':location.hash;
  stopConfirmationTimer=setTimeout(()=>{
    if(epoch!==stopConfirmationEpoch||version!==state.routeVersion||state.detail?.id!==id||state.stopConfirmation!==confirmation||!state.reportRouteActive||!activeState(state.detail)||(typeof location!=='undefined'&&location.hash!==hash))return;
    stopConfirmationTimer=null;state.stopConfirmation=null;renderDetail();
  },Math.max(0,confirmation.until-Date.now()));
}
async function confirmStop(){
  const id=state.detail?.id;if(!activeState(state.detail)||state.detail.stoppable===false||state.detail.state===RUN.STOPPING)return;
  const current=state.stopConfirmation,now=Date.now();
  if(current?.id===id&&now<current.until){if(now-current.armedAt<300)return;cancelStopConfirmationTimer({reset:true});await stopRun();return;}
  state.stopConfirmation={id,armedAt:now,until:now+4000};renderDetail();
}

async function stopRun(){
  if(!activeState(state.detail)||state.detail.stoppable===false||state.detail.state===RUN.STOPPING||state.stopPending?.id===state.detail.id)return;
  const t=reportToken(),button=$('[data-action="stop"]'),id=state.detail.id,version=state.routeVersion,epoch=++detailEpoch;
  state.liveError=null;state.stopPending={id};button.disabled=true;button.textContent='Stopping…';
  try{
    const result=await api(`${runPath(id)}/cancel`,{method:'POST',body:'{}'});
    if(!sameReportVisit(t)||epoch!==detailEpoch)return;
    state.stopPending=null;
    if(!activeState(state.detail))return;
    // The outcome is fixed and the report is still being saved: keep Stop disabled until the run ends.
    if(result.result==='already_finished'&&result.terminal===false)state.stopPending={id,settled:true};
    else if(state.detail.state!==RUN.STOPPING)state.detail.state=result.state || RUN.STOPPING;
    renderDetail();applyPollMode(500);
  }catch(error){
    if(!sameReportVisit(t)||epoch!==detailEpoch)return;
    state.stopPending=null;
    if(state.detail.state===RUN.STOPPING||!activeState(state.detail))return;
    state.liveError={id,message:error.message,sequence:detailSequence};
    renderDetail();
  }finally{
    if(epoch===detailEpoch&&state.stopPending?.id===id&&!state.stopPending.settled)state.stopPending=null;
  }
}
// "New run" starts setup at step 1, even when the form is already open on a later step.
async function startNewRun(){
  if(state.setupWorkspace){closeSetupWorkspace();return;}
  const intent=beginSetupIntent();
  if($('#new-run-form'))captureFormDraft();
  try{
    const config=omitInactiveGatewayAccess(state.config || state.bootstrap.config,state.gatewayAccessDraft ||= {});
    const result=await api('/api/config/draft',{method:'POST',body:JSON.stringify(config)});
    if(!intent.current())return;
    state.config=result.config;state.loadPanels={};
  }catch(error){if(intent.current())toast(error.message);return;}
  state.setupStep=1;state.focusSetupOnEntry=false;state.returnToReview=false;state.openTest=null;configChanged();
  if(location.hash!=='#new'){location.hash='#new';return;}
  renderNew();enterRoute();window.scrollTo?.({top:0,left:0,behavior:'instant'});
}
function normalizeRateThreshold(config){
  const result=clone(config),defaultValue=state.bootstrap.limits_schema?.properties?.regression_rate_points?.default;
  if(defaultValue!==undefined){result.limits ||= {};if(result.limits.regression_rate_points==null)result.limits.regression_rate_points=defaultValue;}
  return result;
}
let pendingTimeoutSetting=null;
async function rerun({step=1,baseline,focusPath=null}={}){
  const detail=state.detail;let source=detail?.report?.manifest?.config || detail?.config;
  if(!source){toast('No configuration was saved for this run.');return;}
  const intent=beginSetupIntent();
  try{const result=await api('/api/config/draft',{method:'POST',body:JSON.stringify(source)});if(!intent.current())return;source=result.config;}
  catch(error){
    if(!intent.current())return;
    const unsupported=(error.errors || []).filter(item=>['extra_forbidden','removed_setting'].includes(item.type));
    if(unsupported.length){const fields=[...new Set(unsupported.flatMap(item=>item.fields||[item.field]))].join(', ');toast(`This run was saved by an earlier Giraffe version with settings this version no longer supports: ${fields}. Start a new run from Setup instead.`);}
    else toast(error.message);
    return;
  }
  source=normalizeRateThreshold(source);state.browserLimits=[];
  quickFill=null;state.loadPanels={};state.config=clone(source);rememberMetricsProfiles(source.targets);state.gatewayAccessDraft={};state.autoModel=null;state.setupStep=step===2&&source.targets?.length&&source.targets.every(t=>t.model?.trim())?2:1;state.focusSetupOnEntry=state.setupStep===2;
  state.returnToReview=false;
  if(step===2){state.catalogueFilter='all';state.catalogueCategory='all';state.catalogueSearch='';}
  invalidateModelDiscovery();state.datasetSelection=[];state.config.restart_target=null;state.formMode='normal';state.formRestartTarget=null;resetJsonDraft();state.configView='form';configChanged();state.prefillBaseline=baseline ?? (detail.baseline_id || '');pendingTimeoutSetting=focusPath;location.hash='#new';
}
function portableConfig(payload) {return {...payload.config,restart_target:payload.mode==='cold-start'?payload.restart_target:null};}
function hasJsonChanges() {return state.jsonDraft!==null&&state.jsonDraft!==state.jsonBase;}
function assertAppliedConfig() {if(hasJsonChanges())throw new Error('Apply or discard the JSON changes first.');}
function captureFormDraft({metricsProfile=null,remember=true}={}) {
  const form=$('#new-run-form');if(!form)return;
  state.prefillBaseline=form.elements.baseline_id.value;
  state.formMode=form.elements.mode.value;state.formRestartTarget=form.elements.restart_target.value;
  const gatewayAccessDraft={};
  try{
    const previous=state.config.targets?.[0],next=readForm(true,{gatewayAccessDraft,metricsProfile}).config;
    const target=next.targets?.[0],choice=quickFillFor(target);
    if(choice&&String(previous?.metrics_url || '').trim()&&!String(target?.metrics_url || '').trim())
      choice.exporter={source:metricsSource(previous),profile:previous.metrics_profile || 'unknown'};
    state.config=next;if(!choice)quickFill=null;state.gatewayAccessDraft=gatewayAccessDraft;
    if(metricsProfile&&remember)rememberMetricsProfiles(state.config.targets.slice(0,1));
  }catch{}
}
async function restoreDraft() {
  try{
    const draft=JSON.parse(sessionStorage.getItem('giraffe-draft-v1'));
    if(draft&&draft.config?.targets?.length&&sameConfig(draft.bootstrap&&normalizeRateThreshold(draft.bootstrap),normalizeRateThreshold(state.bootstrap.config))){
      state.browserLimits=kneeLimits.filter(name=>draft.browserLimits?.includes(name));
      const gatewayAccessDraft=draft.gatewayAccessDraft || {};
      state.config=normalizeRateThreshold(omitInactiveGatewayAccess(draft.config,gatewayAccessDraft));state.gatewayAccessDraft=gatewayAccessDraft;rememberMetricsProfiles(state.config.targets);
    }else sessionStorage.removeItem('giraffe-draft-v1');
  }catch{}
}
function saveDraft() {
  if(!state.bootstrap||!state.config)return;
  captureFormDraft();
  try{sessionStorage.setItem('giraffe-draft-v1',JSON.stringify({bootstrap:state.bootstrap.config,config:state.config,browserLimits:state.browserLimits,gatewayAccessDraft:state.gatewayAccessDraft}));}catch{}
}
function syncConfigView() {
  const dirty=hasJsonChanges();
  for(const view of ['form','json']){
    const active=state.configView===view,tab=$(`#config-tab-${view}`),panel=$(`#config-panel-${view}`);
    tab.setAttribute('aria-selected',String(active));tab.tabIndex=active?0:-1;tab.classList.toggle('selected',active);panel.hidden=!active;
  }
  $('#config-panel-form').inert=dirty;$('#execution-settings').inert=dirty;
  const budgetButton=$('[data-action="use-request-budget"]');if(budgetButton)budgetButton.disabled=dirty||!currentRequestPlan();
  $('#config-panel-form').classList.toggle('config-locked',dirty);
  $('#config-draft-notice').hidden=!dirty;
  $('#json-status').textContent=dirty?'Unapplied changes':'In sync with the form';
  syncSetupStep();renderModelDiscovery();syncInlineErrors();
}
function switchConfigView(view) {
  if(view===state.configView)return;
  if(view==='json'&&!hasJsonChanges()){
    captureFormDraft();state.jsonDraft=JSON.stringify(portableConfig(readForm(true)),null,2);state.jsonBase=state.jsonDraft;$('#config-editor').value=state.jsonDraft;
  }
  state.configView=view;if(view==='json'&&$('.configuration-tools'))$('.configuration-tools').open=true;syncConfigView();
  if(view==='json'){
    $('#config-panel-json').scrollIntoView?.({block:'start'});$('#config-editor').focus({preventScroll:true});
  }else{
    const dirty=hasJsonChanges(),panel=dirty?$('#config-draft-notice'):$(`[data-setup-panel="${state.setupStep}"]`) || $('#config-panel-form');
    panel.scrollIntoView?.({block:'start'});
    const heading=!dirty?$(`[data-setup-panel="${state.setupStep}"] h2`):null;
    if(heading){heading.setAttribute('tabindex','-1');heading.focus({preventScroll:true});}
    else $(`#config-tab-${view}`).focus({preventScroll:true});
  }
}
function configError(error) {const el=$('#config-error');if(el){el.textContent=error?.message || '';el.hidden=!error;}}
function discardConfig() {
  configChanged();state.jsonDraft=state.jsonBase;$('#config-editor').value=state.jsonDraft;configError();syncConfigView();
  scheduleRequestPlan();
}
async function applyConfig(text=state.jsonDraft,{importing=false,intent}={}) {
  if(state.configBusy)return;
  const version=state.routeVersion,revision=state.configRevision;
  state.configBusy=true;configError();
  try{
    if(importing)assertAppliedConfig();
    const parsed=JSON.parse(text);
    const localErrors=positiveBoundErrors(parsed,state.bootstrap.limits,state.bootstrap.cap_explanations);
    if(localErrors.length)throw Object.assign(new Error(localErrors[0].msg),{errors:localErrors});
    intent ||= beginSetupIntent();
    const result=await api('/api/config/draft',{method:'POST',body:JSON.stringify(parsed)});
    if(!intent.current())return;
    captureFormDraft();
    state.loadPanels={};
    const before=state.config.targets?.[0],after=result.config.targets?.[0];
    const connection=target=>{const copy={...target};delete copy.metrics_url;delete copy.metrics_profile;return copy;};
    if(importing||!sameConfig(connection(before),connection(after))
      ||!after?.metrics_url&&(before?.metrics_url||before?.metrics_profile!==after?.metrics_profile))quickFill=null;
    state.browserLimits=[];state.config=result.config;rememberMetricsProfiles(result.config.targets);state.gatewayAccessDraft={};state.autoModel=null;invalidateModelDiscovery();state.datasetSelection=[];
    // An explicit restart target in imported/edited JSON remains visible and intentional.
    state.formMode=result.config.restart_target?'cold-start':'normal';state.formRestartTarget=result.config.restart_target;
    state.config.restart_target=null;
    resetJsonDraft();configChanged();
    renderNew();toast(importing?'Configuration imported.':'Configuration applied.');
  }catch(error){if(!intent||intent.current()){configError(error);if(!importing&&text===state.jsonDraft){state.jsonValidation={draft:text,revision,route:version,errors:error.errors?.length?error.errors:[{fields:['config'],msg:error.message}]};renderRequestPreview();}}}
  finally{state.configBusy=false;}
}
async function importConfig(file) {
  if(!file||state.configBusy)return;
  let intent;
  try{assertAppliedConfig();intent=beginSetupIntent();const text=await file.text();if(!intent.current()||state.configBusy)return;await applyConfig(text,{importing:true,intent});}
  catch(error){if(!intent||intent.current())configError(error);}
}
async function validatedSnapshot({draft=false}={}) {
  assertAppliedConfig();
  const version=state.routeVersion,revision=state.configRevision,payload=clone(readForm(draft));
  if(!draft&&payload.config.request_source==='request_pack'&&!payload.config.request_pack&&
      !questionSourceOwner(payload.config))payload.config.request_source='builtin';
  if(!draft){
    const missing=payload.config.targets.findIndex(target=>!target.model);
    if(missing!==-1){
      switchConfigView(missing===0?'form':'json');
      if(missing===0){revealSetupStep(1);$('#new-run-form').elements.model.focus();}else $('#config-editor').focus();
      throw new Error(`Enter a model for target "${payload.config.targets[missing].name}" before running or copying a CLI command. You can still apply or export this draft.`);
    }
  }
  try{const localErrors=localSettingErrors(payload.config);if(localErrors.length)throw Object.assign(new Error(localErrors[0].msg),{errors:localErrors});const result=await api(draft?'/api/config/draft':'/api/config/validate',{method:'POST',body:JSON.stringify(payload.config)});payload.config=result.config;}
  catch(error){if(version===state.routeVersion&&revision===state.configRevision&&error.errors?.length){state.requestPreview={status:'error',revision,route:version,error:error.message,errors:error.errors};renderRequestPreview();focusFirstSettingError(error);}throw error;}
  if(version!==state.routeVersion||revision!==state.configRevision)throw new Error('Configuration changed during validation. Try again with the current settings.');
  assertAppliedConfig();if(!draft&&!tokenizerSetupReady())throw new Error(currentTokenizerSelection()?.message || 'Wait for the Token ID check on the connection page before continuing.');
  return payload;
}
async function exportConfig() {
  configError();
  try{
    const payload=await validatedSnapshot({draft:true}),blob=new Blob([JSON.stringify(portableConfig(payload),null,2)+'\n'],{type:'application/json'});
    const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='giraffe-config.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    toast('Configuration exported.');
  }catch(error){configError(error);}
}
async function copyCli() {
  configError();$('#cli-fallback').hidden=true;
  const version=state.routeVersion,revision=state.configRevision;
  try{
    const payload=await validatedSnapshot(),result=await api('/api/config/cli',{method:'POST',body:JSON.stringify(payload)});
    if(version!==state.routeVersion||revision!==state.configRevision)throw new Error('Configuration changed. Copy the command again.');
    try{await navigator.clipboard.writeText(result.command);toast('CLI command copied.');}
    catch{$('#cli-fallback').hidden=false;$('#cli-command').value=result.command;$('#cli-command').focus();$('#cli-command').select();}
  }catch(error){if(version===state.routeVersion)configError(error);}
}

document.addEventListener('click',async(event)=>{
  const heroAction=event.target.closest('[data-action]')?.dataset.action,guard=state.heroActionGuard;
  if(heroAction==='reconnect'){if(!state.accessExpired)location.reload();return;}
  if(guard&&guard.id===state.detail?.id&&Date.now()<guard.until&&['rerun','choose-next-checks','baseline-dialog','compare-run','show-failing','show-inconclusive'].includes(heroAction)){event.preventDefault?.();return;}
  if(event.target.closest('.skip-link')){event.preventDefault();const main=$('#main');main.setAttribute('tabindex','-1');main.focus({preventScroll:true});main.scrollIntoView({block:'start'});return;}
  if(handleConditionClick(event))return;
  if(handlePerformanceClick(event))return;
  if(handleReportNavigationClick(event))return;

  const newRun=event.target.closest('a[href="#new"]');if(newRun&&!event.metaKey&&!event.ctrlKey&&!event.shiftKey){event.preventDefault();startNewRun();return;}
  const liveSpot=event.target.closest('[data-live-slot]');if(liveSpot){openLiveRequest(Number(liveSpot.dataset.liveSlot));return;}
  const runFilter=event.target.closest('[data-run-filter]');if(runFilter){state.filter=runFilter.dataset.runFilter;renderRuns();$(`[data-run-filter="${state.filter}"]`)?.focus();return;}
  const command=event.target.closest('[data-command]');if(command){$('#command-dialog').close();commandList[Number(command.dataset.command)]?.action();return;}
  const shellAction=event.target.closest('[data-action]')?.dataset.action;
  if(shellAction==='theme'){setTheme(document.documentElement.dataset.theme==='light'?'dark':'light');return;}
  if(shellAction==='commands'){openCommands();return;}
  if(shellAction==='shortcuts'){openCommands(true);return;}
  if(shellAction==='toggle-rail'){toggleRail();return;}
  if(shellAction==='close-commands'){$('#command-dialog').close();return;}
  if(handleMosaicAction(shellAction))return;
  const configTab=event.target.closest('[data-config-tab]');if(configTab){switchConfigView(configTab.dataset.configTab);return;}
  const setupStep=event.target.closest('[data-setup-step]');if(setupStep){state.returnToReview=Boolean(setupStep.dataset.reviewEdit);navigateSetup(Number(setupStep.dataset.setupStep));return;}
  if(handleReportSelectionClick(event))return;
  const action=event.target.closest('[data-action]')?.dataset.action;
  if(action==='view-builtin-examples'){openBuiltinExamples();return;}
  if(action==='manage-questions'){openQuestionManager();return;}
  if(action==='setup-workspace-back'){
    if(state.setupWorkspace?.view==='evaluator')finishEvaluator();
    else if(event.target.closest('[data-workspace-back]')?.dataset.workspaceBack==='questions')openQuestionManager();
    else closeSetupWorkspace();
    return;
  }
  if(action==='cancel-evaluator'){finishEvaluator();return;}
  if(action==='save-evaluator'){event.preventDefault();saveEvaluator(event);return;}
  if(action==='mark-scale-down'){await markScaleDown();return;}
  {const handled=handleReportAction(action,event);if(handled){await handled;return;}}
  if(handleSavedAnalysisClick(action,event))return;
  if(action==='back-to-test'){closeRequestEvidence();return;}
  if(action==='storage-dialog'){openStorageDialog();return;}
  if(action==='close-storage'){$('#storage-dialog').close();state.cleanup=null;return;}
  if(action==='cleanup-confirm'){await confirmCleanup();return;}
  if(action==='edit-setting'){try{focusSetting(event.target.closest('[data-setting-path]').dataset.settingPath,{explicit:true});}catch(error){configError(error);}return;}
  if(action==='load-select-grid'){selectLoadShapes(event.target.closest('[data-load-grid]').dataset.loadGrid);return;}
  const loadCollapse=event.target.closest('[data-load-collapse]');if(loadCollapse){const type=loadCollapse.dataset.loadCollapse;setLoadPanel(type,$(`#load-panel-${type}`).hidden);return;}
  if(action==='check-intent'){browseCheckIntent(event.target.closest('[data-category]').dataset.category);return;}
  if(action==='runtime-shortcut'){useRuntimeShortcut(event.target.closest('[data-runtime]').dataset.runtime);return;}
  if(action==='recent-endpoint'){const chip=event.target.closest('[data-url]');useRecentEndpoint(chip.dataset.url,chip.dataset.model);return;}
  if(action==='catalogue-category'){state.catalogueCategory=event.target.closest('[data-category]').dataset.category;syncTestControls();return;}
  if(action==='catalogue-filter'){state.catalogueFilter=event.target.closest('[data-catalogue-filter]').dataset.catalogueFilter;syncTestControls();return;}
  if(action==='reset-profile'){try{assertAppliedConfig();const key=event.target.closest('[data-profile]').dataset.profile;captureFormDraft();state.config[key]=null;configChanged();renderNew('custom');$(`[data-profile="${key}"]`)?.focus();}catch(error){configError(error);}return;}
  if(action==='reset-knee'){
    const form=$('#new-run-form');
    const restore=state.bootstrap.browser_default_run_limits&&!state.config.checks.includes('knee');
    for(const name of kneeLimits)setKneeLimit(form,name,restore?String(state.bootstrap.config[name]):'');
    state.browserLimits=state.bootstrap.browser_default_run_limits?kneeLimits:[];
    for(const check of state.bootstrap.checks)refreshInheritedFields(check.id,true);
    configChanged();updateBounds();return;
  }
  if(action==='quick-checks'){try{assertAppliedConfig();captureFormDraft();state.config.checks=clone(state.bootstrap.config.checks);applyBrowserLimits(state.config);state.config.structured_json=false;state.config.metrics=false;state.config.tool_calling=false;state.catalogueFilter='selected';state.catalogueCategory='all';state.catalogueSearch='';state.openTest=null;configChanged();renderNew('custom');$('[data-catalogue-filter="selected"]')?.focus();}catch(error){configError(error);}return;}
  if(action==='setup-next'){navigateSetup(state.configView==='json'?state.setupStep:state.returnToReview?3:state.setupStep+1);return;}
  if(action==='setup-back'){navigateSetup(state.setupStep-1);return;}
  if(action==='test-connection'){await testConnection();return;}
  if(action==='clear-api-key'){clearAPIKey();invalidateModelDiscovery();captureFormDraft();configChanged();renderNew();$('#connection-auth').open=true;$('#new-run-form').elements.api_key.focus();return;}
  const configure=event.target.closest('[data-configure-test]')?.dataset.configureTest;
  if(configure){toggleTestEditor(configure);return;}
  if(state.openTest&&event.target.id==='new-run-form'&&(state.openTest==='knee'||window.matchMedia?.('(min-width: 1180px)').matches)){toggleTestEditor(state.openTest,true);return;}
  const closeTest=event.target.closest('[data-close-test]')?.dataset.closeTest;
  if(closeTest){toggleTestEditor(closeTest,true);return;}
  const done=event.target.closest('[data-done-test]')?.dataset.doneTest;
  if(done){toggleTestEditor(done,true);return;}
  const resetSetting=event.target.closest('[data-reset-check-setting]');
  if(resetSetting){try{resetCheckSetting(resetSetting);}catch(error){configError(error);}return;}
  const reset=event.target.closest('[data-reset-test]')?.dataset.resetTest;
  if(reset==='multi_user'){captureFormDraft();delete state.config.multi_user;delete state.config.test_options?.multi_user;resetJsonDraft();configChanged();renderNew();return;}
  if(reset==='load'){captureFormDraft();delete state.config.load_test;state.loadPanels={};delete state.config.test_options?.load;resetJsonDraft();configChanged();renderNew();return;}
  if(reset){configChanged();if(state.config.test_options)delete state.config.test_options[reset];const form=$('#new-run-form');form.elements[`test_mode_${reset}`].value='default';refreshInheritedFields(reset);syncTestControls();updateBounds();return;}
  if(action==='use-check-concurrency'){
    try{
      assertAppliedConfig();
      const button=event.target.closest('[data-concurrency-check]'),check=button?.dataset.concurrencyCheck,value=Number(button?.dataset.concurrency);
      const offered=(currentRequestPlan()?.concurrency_warnings||[]).find(issue=>inheritedConcurrencyNotice(issue)&&issue.check===check&&issue.effective_concurrency===value);
      if(!offered)throw new Error('The request plan changed. Review the updated concurrency before applying it.');
      if(check==='correctness'&&state.config.request_source==='request_pack')throw new Error('Request-pack correctness uses default_concurrency; per-check overrides are unavailable.');
      captureFormDraft();const path=concurrencySetting(check),parts=path.split('.');let target=state.config;
      const setting=check==='consistency'?profileDefaults('consistency',state.config).levels:check==='load'?loadSettings(state.config).patterns.concurrent.levels:value;
      for(const part of parts.slice(0,-1))target=target[part] ||= {};
      target[parts.at(-1)]=clone(setting);
      resetJsonDraft();configChanged();renderNew();focusSetting(path);
    }catch(error){configError(error);}return;
  }
  if(action==='use-setting-correction'){
    try{
      const correction=event.target.closest('[data-setting-value]');
      if(!correction?.dataset.settingPath?.startsWith('load_test.'))throw new Error('The request plan changed. Review the updated correction before applying it.');
      assertAppliedConfig();
      const field=correction.dataset.settingPath,value=Number(correction.dataset.settingValue);
      const issue=currentRequestPlan()?.load_warnings?.find(warning=>warning.actions?.some(item=>item.field===field&&item.value===value));
      if(!issue)throw new Error('The request plan changed. Review the updated correction before applying it.');
      captureFormDraft();
      const parts=field.split('.');let target=state.config;
      for(const part of parts.slice(0,-1))target=target[part] ||= {};
      target[parts.at(-1)]=value;
      resetJsonDraft();configChanged();renderNew();focusSetting(field,{explicit:true});return;
    }catch(error){configError(error);}
    return;
  }
  if(action==='use-request-budget'||action==='use-time-budget'){
    try{
      assertAppliedConfig();
      const plan=currentRequestPlan();
      if(!plan)throw new Error('Wait for the current request plan before changing the budget.');
      const field=action==='use-request-budget'?'max_requests':'max_duration_seconds';
      const budget=Number(event.target.closest('[data-budget]').dataset.budget),form=$('#new-run-form'),input=form.elements[field];
      const offered=[...(plan.request_warnings||[]),...(plan.time_warnings||[])].some(warning=>warning.actions?.some(item=>item.field===field&&item.value===budget));
      const factor=field==='max_duration_seconds'?({s:1,min:60,h:3600}[form.elements.max_duration_unit?.value||'s']):1;
      const current=Number(input.value)*factor;
      if(!offered||current!==Number(field==='max_requests'?plan.request_limit:(state.requestPreview?.config||state.config).max_duration_seconds))throw new Error('The request plan changed. Review the updated budget before applying it.');
      if(Number.isFinite(budget)&&budget>current){
        markLimitEdited(field);input.value=budget/factor;input.disabled=false;input.required=true;
        state.limitValues ||= {};state.limitValues[field]=input.value;
        const enabled=form.elements[`${field}_enabled`];if(enabled)enabled.checked=true;
        configChanged();updateBounds();
        if(state.configView==='json'){
          state.jsonDraft=JSON.stringify(portableConfig(readForm(true)),null,2);state.jsonBase=state.jsonDraft;
          $('#config-editor').value=state.jsonDraft;
        }
      }
    }catch(error){configError(error);}
    return;
  }
  if(action==='edit-output-cap'){
    try{assertAppliedConfig();focusSetting('max_output_tokens');}catch(error){configError(error);}
    return;
  }
  if(action==='edit-run-limits'){
    try{assertAppliedConfig();state.returnToReview=state.setupStep===3;captureFormDraft();revealSetupStep(2);updateBounds();$('#shared-settings').open=true;($('#new-run-form').elements.max_requests_enabled||$('#new-run-form').elements.max_requests).focus();}catch(error){configError(error);}
    return;
  }
  if(action==='edit-load'){
    try{
      assertAppliedConfig();revealSetupStep(2);
      const checks=readForm(true).config.checks,id=checks.includes('load')?'load':null;
      if(id){revealCatalogueCheck(id);$(`[data-test-card="${id}"]`)?.scrollIntoView({block:'start'});$(`[data-configure-test="${id}"]`)?.focus();}
      else{state.catalogueFilter='selected';state.catalogueCategory='all';state.catalogueSearch='';state.openTest=null;const search=$('#check-search');if(search)search.value='';syncTestControls();$('[data-catalogue-filter="selected"]')?.focus();}
    }catch(error){configError(error);}return;
  }
  if(action==='user-add-recall-turn'||action==='user-remove-recall-turn'){editUserRecall(action);return;}
  if(['user-add-task','user-remove-task','user-add-turn','user-remove-turn'].includes(action)){editUserConversation(action,Number(event.target.closest('[data-task-index]')?.dataset.taskIndex));return;}
  if(['add-session-workload','remove-session-workload','add-session-turn','remove-session-turn'].includes(action)){editSessionWorkload(action,event.target.closest('[data-session-index]')?.dataset.sessionIndex);return;}
  if(action==='toggle-available-tests'){state.showAvailableTests=!state.showAvailableTests;syncTestControls();return;}
  if(action==='select-group'){
    configChanged();const category=event.target.closest('[data-category]').dataset.category;
    const inputs=$$(`[data-catalogue-group="${category}"] input[name="check"]`),select=!inputs.every(input=>input.checked);
    for(const input of inputs)input.checked=select;captureFormDraft();renderNew('custom');
    $(`[data-action="select-group"][data-category="${category}"]`)?.focus({preventScroll:true});return;
  }
  if(action==='select-tests'||action==='clear-tests'){configChanged();for(const input of $$('#new-run-form input[name="check"]'))input.checked=action==='select-tests';captureFormDraft();renderNew('custom');$(`[data-action="${action}"]`)?.focus({preventScroll:true});return;}
  if(action==='choose-baseline'){const options=$('#execution-settings');if(options){options.open=true;const select=$('#field-baseline_id');select?.focus();select?.scrollIntoView?.({block:'center'});}return;}
  if(action==='retry')route();if(action==='clear-filter'){state.filter='all';state.historySearch='';renderRuns();}
  if(action==='stop')await confirmStop();
  if(action==='close-dialog'){if(event.target.closest('dialog')?.id==='request-dialog')closeRequestEvidence();else event.target.closest('dialog').close();}if(action==='apply-config')await applyConfig();
  if(action==='discard-config')discardConfig();
  if(action==='import-config'){try{assertAppliedConfig();$('#config-file').click();}catch(error){configError(error);}}
  if(action==='import-pack')openQuestionImport();
  if(action==='choose-question-file')$('#request-pack-file')?.click();
  if(action==='cancel-question-edit'||action==='cancel-question-import')openQuestionManager();
  if(action==='clear-question-selection'){state.datasetSelection=[];updateQuestionManagerList();}
  if(action==='download-dataset-sample')downloadDatasetSample(event.target.closest('[data-format]')?.dataset.format);
  if(action==='remove-pack')changeRequestSource('builtin',{remove:true});
  const caseIndex=Number(event.target.closest('[data-case-index]')?.dataset.caseIndex);
  if(action==='add-example')openExampleEditor();
  if(action==='edit-example')openExampleEditor(caseIndex);
  if(action==='remove-example')await removeExample(caseIndex);
  if(action==='sample-dataset')await sampleDataset();
  if(action==='apply-answer-check')await applyAnswerCheck();
  if(action==='preview-dataset-mapping')await previewDatasetMapping();
  if(action==='try-example')openTryExample(caseIndex,event.target.closest('[data-try-target]')?.dataset.tryTarget);
  if(action==='close-dataset')closeDatasetDialog();
  if(['add-message','remove-message','add-tool-call','remove-tool-call','add-offered-tool','remove-offered-tool'].includes(action))editExampleStack(action,event.target);
  if(action==='configure-evaluator')configureEvaluator();
  if(action==='add-judge')changeJudge('add');
  if(action==='remove-judge')changeJudge('remove',Number(event.target.closest('[data-judge-index]').dataset.judgeIndex));
  if(action==='preview-pack'){try{await refreshRequestPreview();}catch(error){configError(error);}}
  if(action==='select-pack-tests'){revealSetupStep(2);revealCatalogueCheck('correctness');$('[data-test-card="correctness"]')?.scrollIntoView({block:'start'});$('#test-selection input[value="correctness"]').focus();}
  if(action==='export-config')await exportConfig();
  if(action==='copy-cli')await copyCli();
});
document.addEventListener('submit',event=>{if(event.target.id==='saved-analysis-form')submitSavedAnalysis(event);if(event.target.id==='cleanup-form')previewCleanup(event);if(event.target.id==='new-run-form')startRun(event);if(event.target.id==='baseline-form')saveBaseline(event);if(event.target.id==='comparison-form')compareSavedRun(event);if(event.target.id==='evaluator-form')saveEvaluator(event);if(event.target.id==='dataset-example-form')saveExample(event);if(event.target.id==='dataset-import-form')useImportedDataset(event);if(event.target.id==='dataset-try-form')tryDatasetExample(event);});
document.addEventListener('input',event=>{if(handleSavedAnalysisEdit(event))return;
  if(handleQuestionWorkspaceInput(event))return;
  if(event.target.closest?.('#setup-workspace'))return;
  if(state.cleanup&&event.target.closest('#cleanup-form')){invalidateCleanup();return;}
  if(event.target.id==='command-search'){const query=event.target.value.toLowerCase();for(const item of $$('.command-item'))item.hidden=!item.textContent.toLowerCase().includes(query);for(const group of $$('.command-group'))group.hidden=!$$('.command-item',group).some(item=>!item.hidden);return;}

  if(event.target.id==='run-search'){state.historySearch=event.target.value;renderRuns();return;}
  if(event.target.id==='check-search'){state.catalogueSearch=event.target.value;syncTestControls();return;}
  if(!event.target.closest('#new-run-form')||event.target.matches('[data-dataset-select], #dataset-select-all, #dataset-bulk-scorer'))return;
  event.target.removeAttribute?.('data-setting-highlight');
  if(['url','model','name'].includes(event.target.name))event.target.setCustomValidity?.('');
  if(['url','api_key_env'].includes(event.target.name))clearAPIKey();
  if(event.target.name==='api_key'){
    const form=$('#new-run-form'),key=event.target.value.trim();
    sessionAPIKey=key?{url:form.elements.url.value.trim(),key}:null;
    if(key&&form.elements.api_key_env)form.elements.api_key_env.value='';
  }
  if(['url','api_key_env','api_key'].includes(event.target.name))updateAPIKeySummary();
  if(['url','api_key_env','api_key'].includes(event.target.name)&&state.autoModel&&$('#new-run-form').elements.model.value===state.autoModel){$('#new-run-form').elements.model.value='';state.autoModel=null;}
  if(event.target.name==='model')state.autoModel=null;
  if(['url','model','api_key_env','api_key','max_starting_gpu_memory_mib','gpu_devices','runtime_discovery'].includes(event.target.name))invalidateModelDiscovery();
  if(event.target.name==='tokenizer_custom')scheduleTokenizerSelection();
  if(event.target.name?.startsWith('knee_')){
    setKneeLimit(event.target.form,event.target.name.slice(5),event.target.value);
    for(const check of state.bootstrap.checks)refreshInheritedFields(check.id,true);
    configChanged();updateBounds();return;
  }
  if(['max_requests','max_duration_seconds','concurrency','max_memory_mb'].includes(event.target.name)){markLimitEdited(event.target.name);state.limitValues ||= {};state.limitValues[event.target.name]=event.target.value;}
  if(event.target.id==='config-editor')state.jsonDraft=event.target.value;
  if(event.target.name==='load_patterns_concurrent_levels')event.target.dataset.inherited='false';
  configChanged();$('#cli-fallback').hidden=true;
  if(event.target.id==='config-editor'){syncConfigView();return;}
  if(event.target.closest('[data-profile-settings]'))editProfileField(event.target);
  else if(event.target.closest('[data-test-settings]'))editTestField(event.target);
  if(event.target.name==='session_pause_mode'||/^session_(sample|weights)_/.test(event.target.name))syncTestControls();
  if(numericFields.some(([name])=>name===event.target.name)||event.target.name==='samples'||event.target.name.startsWith('limit_'))for(const check of state.bootstrap.checks)refreshInheritedFields(check.id,true);
  updateBounds();
});
document.addEventListener('change',event=>{if(handleSavedAnalysisEdit(event))return;
  if(handleQuestionWorkspaceChange(event))return;
  if(event.target.closest?.('#setup-workspace'))return;
  if(event.target.name==='session_pause_mode'){syncTestControls();updateBounds();}
  if(handleReportChange(event))return;

  if(event.target.dataset?.limitToggle){markLimitEdited(event.target.dataset.limitToggle);toggleRunLimit(event.target.dataset.limitToggle,event.target.checked);configChanged();for(const check of state.bootstrap.checks)refreshInheritedFields(check.id,true);updateBounds();return;}
  if(event.target.name==='max_duration_unit'){markLimitEdited('max_duration_seconds');state.timeUnit=event.target.value;const input=$('#new-run-form').elements.max_duration_seconds,bounds=settingBounds('max_duration_seconds'),factor=event.target.value==='min'?60:event.target.value==='h'?3600:1;if(bounds.exclusiveMinimum!=null)input.min=String(bounds.exclusiveMinimum/factor);configChanged();updateBounds();return;}
  if(event.target.id==='connection-model-choice'){
    const input=$('#new-run-form').elements.model,value=event.target.value;
    input.value=value==='__manual__'?'':value;input.setCustomValidity('');state.autoModel=value==='__manual__'?null:value;
    // Keep the discovered choices while invalidating any earlier verification.
    const models=state.modelDiscovery?.models || [];
    state.modelDiscoverySequence++;state.modelDiscovery={key:modelDiscoveryKey(),route:state.routeVersion,status:DISCOVERY.NEEDS_MODEL,models,message:'Model selected. Test the connection, or continue to choose checks.'};
    renderModelDiscovery();scheduleTokenizerSelection({immediate:true});if(value==='__manual__'){$('#manual-model-field').hidden=false;input.focus();}
    configChanged();updateBounds();return;
  }
  if(event.target.name==='tokenizer'){$('#tokenizer-custom-field').hidden=event.target.value!=='custom';if(event.target.value==='custom')$('#new-run-form').elements.tokenizer_custom.focus();scheduleTokenizerSelection({immediate:true});configChanged();updateBounds();return;}
  if(event.target.id==='dataset-bulk-scorer')return;
  if(event.target.matches('[data-load-enable]')){setLoadPanel(event.target.dataset.loadEnable,event.target.checked);configChanged();updateBounds();return;}
  if(event.target.name?.startsWith('load_')){configChanged();updateBounds();return;}
  if(event.target.id==='request-pack-file'){const file=event.target.files[0];event.target.value='';importRequestPack(file);return;}if(event.target.name==='request_source'){changeRequestSource(event.target.value);return;}if(event.target.id==='config-file'){const file=event.target.files[0];event.target.value='';importConfig(file);return;}if(event.target.closest('#new-run-form')){configChanged();scheduleRequestPlan();}if(event.target.closest('[data-test-editor]')&&event.target.tagName==='SELECT'){if(event.target.closest('[data-profile-settings]'))editProfileField(event.target);else editTestField(event.target);updateBounds();}if(event.target.name==='check'){const id=event.target.value;captureFormDraft();renderNew('custom');const control=$(`[name="check"][value="${id}"]`);if(control?.closest('[data-test-card]')?.hidden)$('[data-catalogue-filter="all"]')?.focus();else control?.focus();return;}if(event.target.id==='run-filter'){state.filter=event.target.value;renderRuns();$('#run-filter').focus();}if(['mode','restart_target'].includes(event.target.name)){updateRestart();if(state.configView==='json'&&!hasJsonChanges()){state.jsonDraft=JSON.stringify(portableConfig(readForm(true)),null,2);state.jsonBase=state.jsonDraft;$('#config-editor').value=state.jsonDraft;}}if(event.target.name==='replace')$('#save-baseline').textContent=event.target.checked?'Replace baseline':'Save baseline';});
let navigationPrefix=0;
document.addEventListener('keydown',event=>{
  if(event.isComposing)return;
  if(state.setupWorkspace){
    const editing=event.target.closest?.('input,textarea,select,[contenteditable="true"]');
    const command=(event.metaKey||event.ctrlKey)&&['Enter','k'].includes(event.key);
    const navigation=!editing&&['n','g','r'].includes(event.key.toLowerCase());
    if(command||navigation)event.preventDefault();
    navigationPrefix=0;return;
  }
  if(handleReportKeydown(event))return;

  if(event.key==='Escape')hideSpotTip();
  if((event.metaKey||event.ctrlKey)&&event.key.toLowerCase()==='k'){event.preventDefault();openCommands();return;}
  const palette=$('#command-dialog');
  if(palette?.open&&['ArrowDown','ArrowUp','Enter'].includes(event.key)){
    const items=$$('.command-item',palette).filter(el=>!el.hidden),current=items.indexOf(document.activeElement);
    event.preventDefault();if(event.key==='Enter'){(items[current] || items[0])?.click();return;}
    items[(current+(event.key==='ArrowDown'?1:-1)+items.length)%items.length]?.focus();return;
  }
  if(document.querySelector('dialog[open]'))return;
  if(event.key==='Enter'&&!event.metaKey&&!event.ctrlKey&&!event.altKey&&['url','model'].includes(event.target.name)&&event.target.closest('#new-run-form')){
    event.preventDefault();const button=$('[data-action="test-connection"]');
    if(button&&!button.disabled&&!event.repeat)button.click();return;
  }
  if(event.key==='Escape'&&state.openTest&&event.target.closest?.('[data-test-editor]')&&!document.querySelector?.(':popover-open')){toggleTestEditor(state.openTest,true);return;}
  if(handleSpotKeydown(event))return;
  if((event.metaKey||event.ctrlKey)&&event.key==='Enter'){event.preventDefault();primaryAction();return;}
  if(!event.metaKey&&!event.ctrlKey&&!event.altKey&&!event.target.closest('input,textarea,select,[contenteditable="true"]')){
    const key=event.key.toLowerCase();
    if(key==='n'){event.preventDefault();startNewRun();return;}
    if(key==='g'){navigationPrefix=Date.now();return;}
    if(key==='r'&&Date.now()-navigationPrefix<1200){event.preventDefault();navigationPrefix=0;location.hash='#runs';return;}
    if(key==='?'){event.preventDefault();openCommands(true);return;}
    if(event.key==='['){event.preventDefault();toggleRail();return;}
  }
  const configTab=event.target.closest('[data-config-tab]');if(configTab&&['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){event.preventDefault();switchConfigView(event.key==='Home'?'form':event.key==='End'?'json':state.configView==='form'?'json':'form');return;}});
document.addEventListener('toggle',event=>{
  if(event.target.matches('.all-requests'))cancelLandings(event.target);
  handleToggle(event);
  if(event.target.matches('.judge-configuration'))state.judgeEditorOpen=event.target.open;
},true);
window.addEventListener('resize',handleResize);
document.addEventListener('scroll',handleScroll,true);
document.addEventListener('close',handleDialogClose,true);
document.addEventListener('cancel',event=>{if(handleDialogCancel(event))return;if(event.target.id==='saved-analysis-dialog'){event.preventDefault();closeSavedAnalysis();}if(event.target.id==='storage-dialog')state.cleanup=null;if(event.target.id==='dataset-dialog')closeDatasetDialog();},true);
document.addEventListener('focusout',handleFocusOut);
document.addEventListener('pointerout',handlePointerOut);
document.addEventListener('pointerover',handlePointerOver);
document.addEventListener('focusin',handleFocusIn);
document.addEventListener('pointermove',event=>{
  if(handlePointerMove(event))return;
  const coat=document.querySelector?.('.hero-coat');if(!coat)return;
  const bounds=coat.getBoundingClientRect();
  coat.style.setProperty('--mx',`${event.clientX-bounds.left}px`);coat.style.setProperty('--my',`${event.clientY-bounds.top}px`);
},{passive:true});
window.addEventListener('hashchange',()=>{if(state.bootstrap)return route();});
window.addEventListener('pagehide',saveDraft);
document.addEventListener('visibilitychange',()=>applyPollMode());
async function init(){initReticulate();try{const [bootstrap,baselines]=await Promise.all([api('/api/bootstrap'),api('/api/baselines')]);state.bootstrap=bootstrap;connectionError();state.baselines=baselines.baselines || [];state.config=clone(bootstrap.config);state.browserLimits=bootstrap.browser_default_run_limits?kneeLimits:[];rememberMetricsProfiles(state.config.targets);state.loadPanels={};await restoreDraft();state.config.restart_target=null;state.diskActive=bootstrap.disk_active_id || null;setActive(bootstrap.active_run_id);$('#suite-version').textContent=`suite ${bootstrap.suite_version || 'unknown'}`;$('#runner-location').textContent=bootstrap.hostname || 'UI server connected';const detailLink=location.hash.startsWith('#runs/');if(!detailLink)await refreshRuns().catch(()=>{});await route();if(detailLink)refreshRuns().catch(()=>{});}catch(error){if(state.accessExpired){$('#main').innerHTML='<div class="page-heading"><h1>Access expired</h1></div>';return;}if(document.body)document.body.dataset.runner='unavailable';$('#main').innerHTML=`<div class="page-heading"><h1>Local runner unavailable</h1></div>${notice(error.message,'error')}<button class="button" data-action="reconnect">Reconnect</button>`;}}
init();
