// Page controller for the exported run report: the UI run view without the app shell.
// Data comes from the embedded payload; server-only actions become copyable CLI commands.
import {createRunView, createRunViewState, patchMarkup, escape, date, checkGroups, checkGuide, infoHelp, linkRun, RUN} from 'giraffe:run-view';

const brand='<svg class="brand-mark" viewBox="0 0 32 32" width="28" height="28" aria-hidden="true"><defs><linearGradient id="brand-gradient" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F7C25A"/><stop offset="1" stop-color="#E07A2C"/></linearGradient></defs><rect width="32" height="32" rx="8" fill="url(#brand-gradient)"/><g fill="#2A1806" stroke="#2A1806" stroke-width="2.4" stroke-linejoin="round"><path d="M6.5 7.2 13.6 6l1.3 6.3-6.2 2.6-2.9-3.4z"/><path d="m17.9 6.1 7.6 1.3.2 5.8-6.9.9z"/><path d="m6.2 18.6 4.3-1 5 2-1.6 6.4-7.4-.4z"/><path d="m19 17.2 6.7-.9-.4 9.4-8 .4z"/></g></svg>';
const check='<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m5 10.5 3 3 7-7"/></svg>';

// Condition request pages from each condition's complete list, with the server's paging and
// status rules (the aliases and filters come from the payload, as the server defines them).
export function conditionPage(conditions,{conditionId,target,status,page=1,pageSize=10}) {
  const matches=conditions.pages.filter(item=>item.condition_id===conditionId&&(target==null||item.target===target));
  if(!matches.length)throw new Error('Unknown condition');
  if(matches.length!==1)throw new Error('Condition IDs are target-local; select a target with ?target=.');
  const whole=matches[0],wanted=conditions.status_aliases[status]||status;
  if(wanted&&!conditions.status_filters.includes(wanted))throw new Error('Unknown request status');
  const rows=!wanted||wanted==='all'?whole.rows:whole.rows.filter(row=>row.status===wanted);
  const total=rows.length,pages=Math.max(1,Math.ceil(total/pageSize)),current=Math.min(Math.max(1,page),pages),start=(current-1)*pageSize;
  const shown=rows.slice(start,start+pageSize);
  return {condition_id:whole.condition_id,target:whole.target,page:current,page_size:pageSize,total,pages,range_start:total?start+1:0,
    range_end:Math.min(start+shown.length,total),rows:shown,totals:whole.totals,number_width:whole.number_width,placeholder_rows:whole.placeholder_rows,aggregate:whole.aggregate};
}

// The commands each export action offers. `checks` replaces the run's checks; null keeps them.
export function nextRunCommand(next,{checks=null,portable=false,extra=''}={}) {
  if(!portable)return `${next.from}${checks?` --checks ${checks.join(',')}`:''}${extra}`;
  const command=next.portable;if(!command)return null;
  if(command.kind==='flags')return `${command.command}${checks?` --checks ${checks.join(',')}`:` --checks ${next.checks.join(',')}`}${extra}`;
  if(command.kind==='powershell-config')return command.before+command.command+(checks?' --checks '+checks.join(','):'')+extra+command.after;
  const config={...command.config,...(checks?{checks}:{})};
  return `${command.command}${extra} <<'${command.delimiter}'\n${JSON.stringify(config,null,2)}\n${command.delimiter}\n`;
}

// The embedded payload: JSON, or gzip + base64 JSON in a small wrapper.
export async function readPayload(text) {
  const value=JSON.parse(text);
  if(value?.encoding!=='gzip+base64')return value;
  const bytes=Uint8Array.from(atob(value.data),character=>character.charCodeAt(0));
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return JSON.parse(await new Response(stream).text());
}

export function mountReport(payload,{document:doc=document,window:win=window}={}) {
  const detail=payload.detail,next=payload.next_run,catalog=payload.catalog||{},meta=payload.meta||{};
  const runDir=next?.run_dir_shell||'<run-dir>';
  // The report file this page was exported from: the run folder's report.json, or a named report file.
  const reportFile=meta.report_file||'report.json',sourceShell=next?.source_shell||runDir;
  const body=doc.body;
  body.innerHTML=`<a class="skip-link" href="#main">Skip to content</a><header class="export-topbar"><span class="brand">${brand}<span class="brand-word">giraffe</span></span><span class="export-generated">Exported report · ${escape(date(meta.generated_at))}</span></header><main id="main" tabindex="-1"></main><p class="hint export-json-note">Keep ${escape(reportFile)} next to this file.</p><dialog id="test-dialog" aria-labelledby="test-title"></dialog><dialog id="request-dialog" aria-labelledby="request-title"></dialog><dialog id="command-dialog" class="export-command-dialog" aria-labelledby="command-title"></dialog><div id="run-announcement" class="sr-only" aria-live="polite" aria-atomic="true"></div><div id="command-announcement" class="sr-only" aria-live="polite" aria-atomic="true"></div><div id="performance-chart-tooltip" class="performance-chart-tooltip" role="tooltip" hidden></div><div id="spot-tip" class="spot-tip" aria-hidden="true" hidden></div>`;
  const records=payload.requests||{},performance=payload.performance||{values:[],keys:{},series:{}};
  const settle=value=>Promise.resolve(value);
  const missing=id=>Promise.reject(new Error(`Full record is in ${reportFile} next to this file (request ${id}).`));
  const data={
    loadPerformance:(target,window)=>{
      // Without a target the server selects the default one, as the default selection records.
      const fallback=performance.values[performance.keys['|']]?.selected_target;
      const index=performance.keys[`${target??''}|${window??''}`]??(target==null&&fallback!=null?performance.keys[`${fallback}|${window??''}`]:undefined);
      if(index==null)return Promise.reject(new Error(performance.errors?.[`${target??''}|${window??''}`]||'This selection was not embedded in the exported report.'));
      const value=structuredClone(performance.values[index]);
      for(const entry of value.targets||[])entry.request_series=performance.series[entry.target]||[];
      return settle(value);
    },
    loadRequest:id=>Object.hasOwn(records,id)?settle(structuredClone(records[id])):missing(id),
    loadConditionRequests:query=>{try{return settle(conditionPage(payload.conditions,query));}catch(error){return Promise.reject(error);}},
    loadFindingEvidence:ids=>ids.map(id=>data.loadRequest(id))};
  const jsonData=value=>`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(value,null,2))}`;
  const commandNote=(note='')=>[note,next.needs_questions?'Replace <questions-file> with the original request pack. Saved runs do not keep image data.':''].filter(Boolean).join(' ');
  const actions={
    saveBaseline:()=>openCommand({title:'Save this run as a baseline',sentence:'Saves this report to the named baseline store.',command:`giraffe baseline save ${sourceShell} --name before-upgrade`,note:'Choose a name. Add --runs-dir PATH to save it in a Runs directory other than ./runs.'}),
    runAgain:(options={})=>options.baseline
      ?openCommand({title:'Run again',sentence:'Runs the same checks against the same endpoint and model.',command:nextRunCommand(next,{extra:' --baseline <baseline-file>'}),note:commandNote('Replace <baseline-file> with the saved baseline file.')})
      :openCommand({title:'Run again',sentence:'Runs the same checks against the same endpoint and model.',command:nextRunCommand(next),portable:nextRunCommand(next,{portable:true}),note:commandNote()}),
    compareWithBaseline:()=>openCommand({title:'Compare with a baseline',sentence:'Compares the two saved reports without sending model requests.',command:`giraffe compare ${sourceShell} --baseline before-upgrade`,note:'Use a baseline name, report file or run folder. For names outside ./runs, add --runs-dir PATH.'}),
    // The export carries no keep state (it can change after the report is saved), so the dialog offers both.
    // Keeping applies to run folders, so a page exported from a report file on its own offers no Keep run.
    ...(next?.source_kind==='file'?{}:{keepRun:()=>openCommand({title:'Keep or release this run',sentence:'Kept runs are skipped by automatic cleanup.',command:`giraffe runs keep ${runDir}`,
      also:{label:'To release it',command:`giraffe runs keep ${runDir} --off`}})}),
    chooseNextChecks:()=>openChooser(),
    download:kind=>kind==='json'?{href:encodeURIComponent(reportFile),label:reportFile}:kind==='config'?{href:jsonData(detail.report?.manifest?.config||{})}:kind==='reproduction'?{href:jsonData(payload.reproduction||{})}:null};
  const source={detail,bootstrap:{checks:catalog.checks||[]},baselines:catalog.baselines||[],runs:[],
    routeVersion:0,reportRouteActive:true,plannedRequests:()=>null,keepPending:()=>false};
  const env={document:doc,window:win,location:win.location,history:win.history,ResizeObserver:win.ResizeObserver,setTimeout:(...args)=>win.setTimeout(...args),now:()=>Date.now(),
    patch:(parent,html)=>patchMarkup(parent,html,{document:doc}),rerender:()=>render(),openLiveRequest:()=>{},guardHeroActions:()=>{}};
  const state=createRunViewState();
  const view=createRunView({source,view:state,env,data,actions});
  const $=selector=>doc.querySelector(selector);
  function render() {
    view.syncReportView();view.renderReport();
    const heading=$('#main h1')?.textContent?.trim(),models=[...new Set((detail.config?.targets||detail.report?.manifest?.config?.targets||[]).map(target=>target.model).filter(Boolean))].join(', ');
    doc.title=heading?`${heading}${models?` · ${models}`:''} · Giraffe`:'Giraffe run report';
  }
  function enter({initial=false}={}) {
    let route=view.reportRoute();
    // This page shows one run: a link that names another run id keeps only its tab and section.
    if(route&&route.id!==detail.id){
      win.history.replaceState(null,'',(win.location.hash||'').replace(/^#runs\/[^/]*/,linkRun(detail.id)));
      route=view.reportRoute();
    }
    if(route?.tab&&route.tab!==state.reportView.tab){state.reportView.tab=route.tab;state.reportView.explicit=true;}
    render();
    if(state.reportView.tab==='performance'&&(initial||!state.reportView.performance))view.loadPerformance({force:true});
    if(route?.section)view.revealReportSection(route.section);
    if(route?.requestId)view.openRequest(route.requestId);
  }
  let trigger=null,copiedTimer=null,commandState=null;
  const sourceLabel=next?.source_kind==='file'?'This report file':'This run folder';
  const formHelp=`${sourceLabel}: reuses the saved settings in ${next?.run_dir_name||'the run folder'}. Portable: the full configuration inline, for use on another machine. Secrets stay as environment variable names.`;
  function commandBlock(text) {return text==null?'<p class="hint" data-command-empty>Select at least one check.</p>':`<pre class="command-block"><code>${escape(text)}</code></pre>`;}
  function dialogShell({eyebrow,title,body,copyDisabled=false}) {
    return `<div class="dialog-head"><div><div class="eyebrow">${escape(eyebrow)}</div><h2 id="command-title">${escape(title)}</h2></div><button type="button" class="button ghost" data-command-action="close" aria-label="Close ${escape(title.toLowerCase())}">✕</button></div><div class="dialog-body">${body}</div><div class="dialog-footer"><span class="hint" data-copy-fallback hidden>Press ⌘C / Ctrl+C to copy</span><button type="button" class="button" data-command-action="close">Close</button><button type="button" class="button primary" data-command-action="copy" ${copyDisabled?'disabled':''}>Copy command</button></div>`;
  }
  function currentCommand() {
    if(!commandState)return null;
    if(commandState.kind==='chooser'){
      const checks=[...doc.querySelectorAll('#command-dialog input[data-next-check]')].filter(input=>input.checked).map(input=>input.getAttribute('value'));
      return checks.length?nextRunCommand(next,{checks,portable:commandState.portable}):null;
    }
    return commandState.portable?commandState.options.portable:commandState.options.command;
  }
  // The command region stays above the footer; the form tabs choose this run folder or a portable command.
  function commandRegion({forms,note='',also=null}) {
    const tab=(form,label)=>{const selected=(form==='portable')===commandState.portable;return `<button type="button" role="tab" id="command-form-${form}" aria-selected="${selected}" tabindex="${selected?0:-1}" aria-controls="command-output" class="${selected?'selected':''}" data-command-form="${form}">${label}</button>`;};
    const tabs=forms?`<div class="export-command-form"><div class="result-tabs command-form-tabs" role="tablist" aria-label="Command form">${tab('folder',sourceLabel)}${tab('portable','Portable')}</div>${infoHelp('command_form','Command form',formHelp)}</div>`:'';
    const panel=forms?` role="tabpanel" aria-labelledby="command-form-${commandState.portable?'portable':'folder'}"`:'';
    return `<div class="export-command-region">${tabs}<div id="command-output"${panel} data-command-output></div>${also?`<p class="hint">${escape(also.label)}</p><pre class="command-block" data-command-also><code>${escape(also.command)}</code></pre>`:''}${note?`<p class="hint">${escape(note)}</p>`:''}</div>`;
  }
  function refreshCommand() {
    const dialog=$('#command-dialog'),text=currentCommand(),holder=dialog.querySelector('[data-command-output]');
    holder.innerHTML=commandBlock(text);
    const copy=dialog.querySelector('[data-command-action="copy"]');if(text==null)copy.setAttribute('disabled','');else copy.removeAttribute('disabled');copy.innerHTML='Copy command';
    dialog.querySelector('[data-copy-fallback]').hidden=true;
    for(const tab of dialog.querySelectorAll('[data-command-form]')){
      const selected=(tab.dataset.commandForm==='portable')===commandState.portable;
      tab.setAttribute('aria-selected',String(selected));tab.setAttribute('tabindex',selected?'0':'-1');
      if(selected)tab.classList.add('selected');else tab.classList.remove('selected');
    }
    if(dialog.querySelector('[data-command-form]'))holder.setAttribute('aria-labelledby',`command-form-${commandState.portable?'portable':'folder'}`);
  }
  function chooseCommandForm(form,{focus=false}={}) {
    commandState.portable=form==='portable';refreshCommand();
    if(focus)$(`#command-form-${form}`)?.focus({preventScroll:true});
  }
  function show(dialog,focus) {
    trigger=doc.activeElement;
    if(!dialog.open)dialog.showModal?.();
    (focus||dialog.querySelector('[data-command-action="copy"]'))?.focus({preventScroll:true});
  }
  function openCommand(options) {
    const dialog=$('#command-dialog');commandState={kind:'command',options,portable:false};
    const forms=options.portable!=null&&options.portable!==options.command;
    dialog.innerHTML=dialogShell({eyebrow:'Command line',title:options.title,body:`<p>${escape(options.sentence)}</p>${commandRegion({forms,note:options.note,also:options.also})}`});
    refreshCommand();
    show(dialog);
  }
  function openChooser() {
    const dialog=$('#command-dialog'),configured=new Set(next.checks||detail.report?.manifest?.config?.checks||[]);
    const available=new Set((catalog.checks||[]).map(item=>item.id)),describe=Object.fromEntries((catalog.checks||[]).map(item=>[item.id,item.description]));
    const blocked=next.needs_settings||{};
    commandState={kind:'chooser',portable:false};
    const targets=detail.config?.targets||detail.report?.manifest?.config?.targets||[];
    const scope=targets.length>1?`${targets.length} targets`:`${targets[0]?.model||''} · ${targets[0]?.url||''}`;
    const row=id=>{
      const reason=configured.has(id)?null:blocked[id],name=checkGuide[id]?.name||id;
      const tag=configured.has(id)?'<span class="export-in-run">In this run</span>':reason?`<span class="export-in-run">Needs settings</span>${infoHelp(`next_check_${id}`,name,reason,'<p>Add it in giraffe ui → Choose checks, or in a config file.</p>')}`:'';
      return `<div class="export-check-row${reason?' is-disabled':''}"><label class="test-selection"><input type="checkbox" data-next-check value="${escape(id)}" ${configured.has(id)?'checked':''} ${reason?'disabled':''}><span>${escape(name)}</span></label>${tag}${describe[id]?`<p class="test-description">${escape(describe[id])}</p>`:''}</div>`;
    };
    const groups=checkGroups.map(group=>{
      const ids=group.checks.filter(id=>available.has(id));if(!ids.length)return '';
      return `<fieldset class="export-check-group"><legend>${escape(group.title)}</legend>${ids.map(row).join('')}</fieldset>`;
    }).join('');
    dialog.innerHTML=dialogShell({eyebrow:'Next run',title:'Choose checks for next run',body:`<p class="mono hint">${escape(scope)}</p><div class="export-check-list"><div class="export-check-groups">${groups}</div></div>${commandRegion({forms:Boolean(next.portable),note:commandNote()})}`});
    refreshCommand();
    const boxes=[...dialog.querySelectorAll('input[data-next-check]')];
    show(dialog,boxes.find(box=>!box.checked&&!box.hasAttribute('disabled'))||boxes[0]);
  }
  function closeCommand() {
    const dialog=$('#command-dialog');if(dialog.open)dialog.close();
    if(copiedTimer){win.clearTimeout(copiedTimer);copiedTimer=null;}
    commandState=null;const back=trigger;trigger=null;back?.focus?.({preventScroll:true});
  }
  async function copyCommand() {
    const dialog=$('#command-dialog'),text=currentCommand(),button=dialog.querySelector('[data-command-action="copy"]');if(text==null)return;
    try{
      await win.navigator.clipboard.writeText(text);
      button.innerHTML=`${check} Copied`;$('#command-announcement').textContent='Command copied';
      if(copiedTimer)win.clearTimeout(copiedTimer);
      copiedTimer=win.setTimeout(()=>{copiedTimer=null;if(button.isConnected)button.innerHTML='Copy command';$('#command-announcement').textContent='';},2000);
    }catch{
      const code=dialog.querySelector('.command-block code'),range=doc.createRange?.(),selection=win.getSelection?.();
      if(code&&range&&selection){range.selectNodeContents(code);selection.removeAllRanges();selection.addRange(range);}
      dialog.querySelector('[data-copy-fallback]').hidden=false;
    }
  }

  // Event wiring mirrors the UI's document listeners for the run report; each handler is run-view's own.
  doc.addEventListener('click',async event=>{
    const command=event.target.closest?.('[data-command-action]')?.dataset.commandAction;
    if(command==='close'){closeCommand();return;}
    if(command==='copy'){await copyCommand();return;}
    const form=event.target.closest?.('[data-command-form]')?.dataset.commandForm;
    if(form){chooseCommandForm(form);return;}
    if(event.target.closest('.skip-link')){event.preventDefault();const main=$('#main');main.focus({preventScroll:true});main.scrollIntoView({block:'start'});return;}
    if(view.handleConditionClick(event))return;
    if(view.handlePerformanceClick(event))return;
    if(view.handleReportNavigationClick(event))return;
    const action=event.target.closest('[data-action]')?.dataset.action;
    if(view.handleMosaicAction(action))return;
    if(view.handleReportSelectionClick(event))return;
    {const handled=view.handleReportAction(action,event);if(handled){await handled;return;}}
    if(action==='back-to-test'){view.closeRequestEvidence();return;}
    if(action==='close-dialog'){if(event.target.closest('dialog')?.id==='request-dialog')view.closeRequestEvidence();else event.target.closest('dialog')?.close();}
  });
  doc.addEventListener('change',event=>{
    if(event.target.matches?.('input[data-next-check]')){refreshCommand();return;}
    view.handleReportChange(event);
  });
  doc.addEventListener('keydown',event=>{
    if(event.isComposing)return;
    const formTab=event.target.closest?.('[data-command-form]');
    if(formTab&&['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){
      event.preventDefault();
      chooseCommandForm(event.key==='Home'?'folder':event.key==='End'?'portable':commandState.portable?'folder':'portable',{focus:true});return;
    }
    if(view.handleReportKeydown(event))return;
    if(event.key==='Escape')view.hideSpotTip();
    if(doc.querySelector('dialog[open]'))return;
    view.handleSpotKeydown(event);
  });
  doc.addEventListener('toggle',view.handleToggle,true);
  win.addEventListener('resize',view.handleResize);
  doc.addEventListener('scroll',view.handleScroll,true);
  doc.addEventListener('close',event=>{
    view.handleDialogClose(event);
    if(event.target.id==='command-dialog'&&commandState)closeCommand();
  },true);
  doc.addEventListener('cancel',event=>{
    if(view.handleDialogCancel(event))return;
    if(event.target.id==='command-dialog'){event.preventDefault();closeCommand();}
  },true);
  doc.addEventListener('focusout',view.handleFocusOut);
  doc.addEventListener('pointerout',view.handlePointerOut);
  doc.addEventListener('pointerover',view.handlePointerOver);
  doc.addEventListener('focusin',view.handleFocusIn);
  doc.addEventListener('pointermove',view.handlePointerMove,{passive:true});
  win.addEventListener('hashchange',()=>enter());
  // Print with the light theme tokens; the page itself stays dark.
  win.addEventListener('beforeprint',()=>{doc.documentElement.dataset.theme='light';for(const details of doc.querySelectorAll('#main details'))details.dataset.printClosed=details.open?'':'1',details.open=true;});
  win.addEventListener('afterprint',()=>{doc.documentElement.dataset.theme='dark';for(const details of doc.querySelectorAll('#main details[data-print-closed="1"]'))details.open=false;});
  if(detail.state!==RUN.COMPLETED&&!detail.report)$('#main').innerHTML='<div class="page-heading"><h1>Run could not finish</h1><p>No report was saved.</p></div>';
  else enter({initial:true});
  return {view,state,render};
}
