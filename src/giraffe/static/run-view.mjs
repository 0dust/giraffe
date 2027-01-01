// The completed-run report view shared by the live UI and exported reports.
// No imports: it must load standalone. app.js injects data, actions and environment.
export const escape = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const order = {fail:0,blocked:1,inconclusive:2,pass:3,skipped:4};
export const icon = (name) => ({plus:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v12M4 10h12"/></svg>',arrow:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h12m-5-5 5 5-5 5"/></svg>',repeat:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M15 6A6 6 0 1 0 16 12M15 2v5h-5"/></svg>',stop:'<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="5" y="5" width="10" height="10"/></svg>'}[name] || '');
export const number = (value, digits=0) => value == null ? '—' : Number(value).toLocaleString(undefined,{maximumFractionDigits:digits});
export const counted = (value, label) => `${number(value)} ${label}${Number(value)===1?'':'s'}`;
export const ms = (value) => value == null ? '—' : `${number(value,1)} ms`;
export const date = (value) => value ? new Date(value).toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}) : '—';
export const elapsed = (seconds) => seconds == null ? '—' : seconds < 60 ? `${number(seconds,1)}s` : `${Math.floor(seconds/60)}m ${Math.floor(seconds%60)}s`;
// Configured limits need the original precision even when elapsed time is rounded.
export const kneeTimeLimit = (seconds) => Number.isFinite(seconds) ? `${seconds} s` : 'Not set';
export const duration = (run) => run.started_at && run.finished_at ? elapsed((new Date(run.finished_at)-new Date(run.started_at))/1000) : '—';
export const human = (name) => String(name).replaceAll('_',' ').replace(/\b\w/, c=>c.toUpperCase());
export const runPath = (id) => `/api/runs/${encodeURIComponent(id)}`;
export const linkRun = (id) => `#runs/${encodeURIComponent(id)}`;
export const notice = (message, kind='') => `<div class="notice ${kind}">${escape(message)}</div>`;
export function performanceNumber(value) {
  if(!finitePerformance(value))return '—';
  const magnitude=Math.abs(value);
  if(magnitude>0&&magnitude<.000001)return value.toExponential(1);
  const digits=magnitude>0&&magnitude<1?Math.max(2,1-Math.floor(Math.log10(magnitude))):2;
  return number(value,digits);
}
export const finitePerformance=value=>typeof value==='number'&&Number.isFinite(value);
export function minMaxDecimate(points,buckets=160) {
  if(points.length<=2*buckets+2)return points;
  const first=points[0],last=points.at(-1),span=last.x-first.x||1,groups=new Map();
  points.forEach((point,index)=>{
    const bucket=Math.min(buckets-1,Math.floor((point.x-first.x)/span*buckets));
    const group=groups.get(bucket)||{min:index,max:index};
    if(point.y<points[group.min].y)group.min=index;
    if(point.y>points[group.max].y)group.max=index;
    groups.set(bucket,group);
  });
  const indices=new Set([0,points.length-1]);
  for(const group of groups.values()){indices.add(group.min);indices.add(group.max);}
  return [...indices].sort((a,b)=>a-b).map(index=>points[index]);
}
// Presentation only: retain recorded fields, with bounded previews for large ledgers.
export function performanceEvidenceLabel(key) {
  return ({first_output_ms:'First useful output limit',first_token_ms:'Client TTFT limit',elapsed_ms:'Elapsed time',
    local_drops:'Local drops',dropped_local:'Local drops',late_drops:'Late',dropped_late:'Late',
    not_offered:'Not offered',timing_violations:'Timing violations',missing_timing:'Missing timing'})[key]||human(key);
}
export function performanceStructuredValue(metric) {
  const rows=[],limit=40;
  let truncated=false;
  const text=(value,key='')=>{
    if(key==='acceptance_ratio'&&finitePerformance(value))return performanceNumber(value*100)+'%';
    let result=value==null?'Unknown':typeof value==='boolean'?(value?'Yes':'No'):finitePerformance(value)?performanceNumber(value)+(key.endsWith('_ms')?' ms':''):(['first_output_ms','first_token_ms'].includes(value)?performanceEvidenceLabel(value):/^[a-z]+(?:_[a-z0-9]+)+$/.test(String(value))?human(String(value)):String(value));
    if(result.length>240){result=result.slice(0,240)+'…';truncated=true;}
    return result;
  };
  const visit=(value,path='',key='',depth=0)=>{
    if(rows.length>=limit){truncated=true;return;}
    if(depth>6){rows.push([path,'Nested values (preview depth limit)']);truncated=true;return;}
    if(Array.isArray(value)){
      if(value.every(item=>item==null||typeof item!=='object')){
        rows.push([path||'Values',value.length?value.slice(0,12).map(item=>text(item)).join(', '):'None']);
        if(value.length>12)truncated=true;
      }else for(let i=0;i<Math.min(value.length,limit+1);i++)visit(value[i],path?`${path} · ${i+1}`:`Measurement ${i+1}`,'',depth+1);
      if(value.length>limit+1)truncated=true;
    }else if(value&&typeof value==='object'){
      const entries=Object.entries(value);
      if(!entries.length)rows.push([path||'Values','None']);
      for(const [field,item] of entries.slice(0,limit+1))visit(item,path?`${path} · ${performanceEvidenceLabel(field)}`:performanceEvidenceLabel(field),field,depth+1);
      if(entries.length>limit+1)truncated=true;
    }else rows.push([path||'Value',text(value,key)]);
  };
  visit(metric.value);
  let summary=rows.slice(0,3).map(([key,value])=>`${key}: ${value}`).join(' · ');
  if(metric.id==='drops'){
    const values=Array.isArray(metric.value)?metric.value:[metric.value];
    summary=values.slice(0,3).map((item,index)=>{
      const counts=[['Local drops',item.local_drops??item.dropped_local],['Late',item.late_drops??item.dropped_late],['Not offered',item.not_offered]];
      return (values.length>1?`Measurement ${index+1}: `:'')+counts.map(([label,value])=>`${label} ${text(value)}`).join(' · ');
    }).join('; ')+(values.length>3?` · ${values.length} entries`:'');
  }
  return `<span class="performance-structured-summary">${escape(summary)}</span><details class="performance-evidence"><summary>Underlying values</summary><table><thead><tr><th>Recorded field</th><th>Value</th></tr></thead><tbody>${rows.map(([key,value])=>`<tr><th scope="row">${escape(key.slice(0,160))}</th><td>${escape(value)}</td></tr>`).join('')}</tbody></table>${truncated?'<p>Preview limited to 40 fields, 12 items per list and 240 characters per value. Complete values are included in the JSON export.</p>':''}</details>`;
}
export function performanceDisplay(metric,{seconds=false}={}) {
  if(metric?.value==null)return '—';
  let value=metric.value,unit=metric.unit||'';
  if(finitePerformance(value)){
    if(seconds&&unit==='ms'){value/=1000;unit='s';}
    if(['ratio','fraction'].includes(unit)){value*=100;unit='%';}
    return `${performanceNumber(value)}${unit?' <small class="performance-unit">'+escape(unit)+'</small>':''}`;
  }
  if(typeof value==='object')return performanceStructuredValue(metric);
  return escape(value);
}
export function performanceInfo(metric,key,{availability=null}={}) {
  const shared=performanceSharesAvailability(metric,availability);
  const id=`performance-info-${key}`;
  const reason=metric.full_reason||metric.reason,action=metric.full_action||metric.action;
  const detail=metric.detail!==metric.reason&&metric.detail!==reason&&metric.detail;
  return `<span class="performance-info-wrap"><button type="button" class="performance-info" data-performance-info="${escape(key)}" aria-label="Definition of ${escape(metric.label)}" aria-describedby="${id}" aria-expanded="false">i</button><span id="${id}" class="performance-info-popover" role="tooltip"><b>${escape(metric.label)}</b><span>${escape(metric.source||'Origin not recorded.')}</span><span>Unit: ${escape(metric.unit||'not specified')} · ${escape(!shared&&metric.display_note||`${number(metric.sample_count)} / ${number(metric.eligible_count)} eligible ${metric.sample_unit||'samples'}`)}.</span><span>${escape(metricStateLabel(metric.state||'not_measured'))}${!shared&&reason?': '+escape(reason):''}</span>${!shared&&action?`<span>Next step: ${escape(action)}</span>`:''}${!shared&&detail?`<span>${escape(detail)}</span>`:''}<span>Window: ${escape(metric.window||'selected window')} · Target: ${escape(metric.target||'selected target')}</span></span></span>`;
}
export function performanceCard(metric,key,{seconds=false,note='',emptyLabel='',availability=null}={}) {
  if(!metric)return '';
  const available=metric.value!=null,shared=performanceSharesAvailability(metric,availability),subtext=!available?[metric.reason||'',metric.display_note].filter(Boolean).join(' '):note||metric.display_note||(metric.p95!=null?`Median · P95 ${performanceNumber(metric.p95*(seconds&&metric.unit==='ms'?.001:1))} ${seconds&&metric.unit==='ms'?'s':metric.unit||''}`:available?`${number(metric.sample_count)} / ${number(metric.eligible_count)} eligible ${metric.sample_unit||'observations'}`:metric.reason||'');
  const overflow=!available&&!shared&&(metric.full_reason||metric.full_action);
  const more=overflow?`<details class="performance-evidence"><summary>All reasons and next steps</summary><p>${escape(metric.full_reason||metric.reason||'')}</p>${metric.action?`<p class="performance-collect">${escape(metric.full_action||metric.action)}</p>`:''}</details>`:'';
  return `<article class="performance-kpi ${available?'':'unavailable'}" data-live-key="kpi-${escape(key)}"><div class="performance-card-label"><h3>${escape(metric.label)}</h3>${performanceInfo(metric,key,{availability})}</div><strong>${emptyLabel&&!available?escape(emptyLabel):performanceDisplay(metric,{seconds})}</strong>${metric.state==='estimated'?'<span class="performance-estimate">ESTIMATE</span>':''}<span class="metric-state ${escape(metric.state)}">${escape(metricStateLabel(metric.state))}</span>${shared?'':`<p>${escape(subtext)}</p>`}${!shared&&!available&&metric.action?`<p class="performance-collect">${escape(metric.action)}</p>`:''}${more}${!shared&&metric.partial?'<p class="performance-coverage">Partial usage / measurement coverage; known observations only.</p>':''}</article>`;
}
export function performanceSharesAvailability(metric,availability) {
  return !!availability&&!!metric&&metric.value==null&&['cause','reason','full_reason','action','full_action'].every(key=>metric[key]===availability[key]);
}
export function performanceAvailabilityNote(rows,availability) {
  return rows.some(metric=>performanceSharesAvailability(metric,availability))?`<p class="hint">${escape(availability.full_reason||availability.reason||'')} ${escape(availability.full_action||availability.action||'')}</p>`:'';
}
export function performanceMetricTable(rows,title='',availability=null,{showNote=true}={}) {
  rows=rows||[];
  return `${title?`<h3 class="performance-table-heading">${escape(title)}</h3>`:''}${showNote?performanceAvailabilityNote(rows,availability):''}<div class="metric-table performance-metric-table"><table><thead><tr><th>Metric</th><th>Value</th><th>Definition / availability</th></tr></thead><tbody>${rows.map(metric=>{const shared=performanceSharesAvailability(metric,availability);return `<tr class="${metric.value==null?'missing':''}"><th scope="row">${escape(metric.label)}</th><td class="performance-metric-value">${performanceDisplay(metric)}${metric.state==='estimated'?'<small class="performance-estimate">ESTIMATE</small>':''}<small class="availability">${escape(metricStateLabel(metric.state))}</small></td><td>${shared?'':`${escape(metric.full_reason||metric.reason||metric.source)}${metric.reason&&metric.source?`<small>${escape(metric.source)}</small>`:''}${metric.action?`<small>Next step: ${escape(metric.full_action||metric.action)}</small>`:''}`}<small>${escape(metric.display_note||`${number(metric.sample_count)} / ${number(metric.eligible_count)} eligible ${metric.sample_unit||'samples'}`)}${metric.partial?' · partial coverage':''}</small></td></tr>`;}).join('')}</tbody></table></div>`;
}
export function promptSourceTable(rows,title,caption) {
  if(!rows?.length)return '';
  const heading=`<h3 class="performance-table-heading">${escape(title)} · server-wide</h3>`;
  const missing=rows.find(row=>row.value==null);
  if(missing){
    return heading+`<p class="hint">Breakdown unavailable. ${escape(missing.reason||'')} ${escape(missing.action||'')}</p>`;
  }
  return heading+`<div class="metric-table"><table aria-label="${escape(title)}">
    <thead><tr>${rows.map(row=>`<th scope="col">${escape(row.label)}</th>`).join('')}</tr></thead>
    <tbody><tr>${rows.map(row=>`<td class="performance-metric-value">${performanceDisplay(row)}</td>`).join('')}</tr></tbody>
    </table></div><p class="performance-caption">${escape(rows[0].display_note||'')} Counts may include other traffic.
    ${escape(caption)}</p>`;
}
export function performanceIntegerTicks(min,max,divisions=4) {
  if(min===max)return [min];
  const span=max-min,step=Math.max(1,Math.round((span+(min>0?1:0))/divisions)),ticks=[min];
  for(let value=min+step;value<max&&ticks.length<divisions;value+=step)ticks.push(value);
  if(ticks.at(-1)!==max)ticks.push(max);
  return ticks;
}
export function performanceNiceTicks(min,max,divisions=4,integer=false) {
  const raw=(max-min||Math.abs(max)||1)/divisions,power=10**Math.floor(Math.log10(raw));
  const choices=integer&&raw<1?[1]:[1,2,2.5,5,10].map(value=>value*power).filter(value=>!integer||Number.isInteger(value));
  const step=choices.reduce((best,value)=>Math.abs(value-raw)<Math.abs(best-raw)?value:best);
  const first=Math.ceil(min/step-1e-10),last=Math.max(first+Number(max===min),Math.ceil(max/step-1e-10));
  const ticks=Array.from({length:last-first+1},(_,index)=>Number(((first+index)*step).toPrecision(12)));
  return {min,max:ticks.at(-1),step,ticks};
}
export function performanceAxes(xmin,xmax,ymax,{xlabel='Request number · dispatch order',ylabel='seconds',width=900,integerX=false,integerY=false}={}) {
  const divisions=width<500?2:4,xaxis=integerX?{min:xmin,max:xmax,ticks:performanceIntegerTicks(xmin,xmax,divisions)}:performanceNiceTicks(xmin,xmax,divisions),yaxis=performanceNiceTicks(0,ymax,4,integerY);
  const left=58,right=width-20,bottom=238,sx=x=>xaxis.min===xaxis.max?(left+right)/2:left+(x-xaxis.min)/(xaxis.max-xaxis.min)*(right-left),sy=y=>bottom-y/yaxis.max*204;
  const ticks=xaxis.ticks,yticks=yaxis.ticks;
  const grid=yticks.map(y=>`<line x1="${left}" x2="${right}" y1="${sy(y)}" y2="${sy(y)}" class="performance-gridline"/><text data-axis-tick="y" x="${left-9}" y="${sy(y)+4}" text-anchor="end">${integerY?number(y):performanceNumber(y)}</text>`).join('');
  return {sx,sy,width,left,right,bottom,xmin:xaxis.min,xmax:xaxis.max,ymax:yaxis.max,xticks:ticks,yticks,html:`${grid}<line x1="${left}" x2="${right}" y1="238" y2="238" class="performance-axis"/>${ticks.map(x=>`<text data-axis-tick="x" x="${sx(x)}" y="257" text-anchor="middle">${integerX?number(x):performanceNumber(x)}</text>`).join('')}<text x="${(left+right)/2}" y="282" text-anchor="middle">${escape(xlabel)}</text><text x="${left}" y="17">${escape(ylabel)}</text>`};
}
export function performanceStepValue(series,x) {
  const points=series.points||[];let low=0,high=points.length;
  while(low<high){const middle=Math.floor((low+high)/2);if(points[middle].x<=x)low=middle+1;else high=middle;}
  return low?points[low-1].y:null;
}
export function measurementLabel(window) {
  const bounds=window.start_ms==null?'bounds unavailable':`${number(window.start_ms/1000,2)}–${number(window.end_ms/1000,2)} s`;
  return window.selection_label||`${window.label||'Full request window'} · ${bounds} · ${number(window.request_count)} requests`;
}
export function performanceWindowOptions(target,selected) {
  const groups=new Map();
  for(const item of target?.windows||[]){const cohort=target.cohorts?.find(cohort=>cohort.id===item.cohort_id);if(cohort?.measurement_scope===false&&![target.default_window,target.selected_window,selected?.id].includes(item.id))continue;const label=item.workload_label||cohort?.label||'Recorded workload';if(!groups.has(label))groups.set(label,[]);groups.get(label).push(item);}
  return [...groups].map(([label,windows])=>`<optgroup label="${escape(label)}">${windows.map(item=>`<option value="${escape(item.id)}" ${selected?.id===item.id?'selected':''}>${escape(measurementLabel(item))}</option>`).join('')}</optgroup>`).join('')||'<option>Full request window · not yet measured</option>';
}
export function answerExcerpt(value) {
  const text=value===undefined?'Not recorded':typeof value==='string'?value:JSON.stringify(value);
  return text.length>130?`<details class="answer-excerpt"><summary>${escape(text.slice(0,130))}…</summary><pre>${escape(text)}</pre></details>`:escape(text);
}
// The difference the scorer recorded for a failed exact answer: UTF-16 offsets into the saved
// expected text and output, so every view marks exactly what the terminal reports. Null when the
// texts were not saved or no longer match the recorded lengths.
export function storedAnswerDiff(record) {
  const diff=record.answer_diff,expected=record.evaluation?.expected,output=record.output;
  if(!diff||typeof expected!=='string'||typeof output!=='string')return null;
  // Saved evidence may be edited or come from another version: any doubt falls back to the plain view.
  const offset=(text,value)=>Number.isSafeInteger(value)&&value>=0&&value<=text.length
    &&!(value>0&&value<text.length&&/[\uD800-\uDBFF]/.test(text[value-1])&&/[\uDC00-\uDFFF]/.test(text[value]));
  const side=(value,text)=>value&&value.length===text.length&&['start','end','context_start','context_end'].every(key=>offset(text,value[key]))
    &&value.context_start<=value.start&&value.start<=value.end&&value.start<=value.context_end;
  const spans=Array.isArray(diff.received_spans)?diff.received_spans:[];
  const spansOk=spans.every((span,index)=>Array.isArray(span)&&span.length===2&&offset(output,span[0])&&offset(output,span[1])&&span[0]<=span[1]&&(!index||spans[index-1][1]<=span[0]));
  if(!['stopped','continued','changed','empty'].includes(diff.kind)||typeof diff.summary!=='string'||!side(diff.expected,expected)||!side(diff.received,output)||!spansOk)return null;
  return {diff,expected,output,spans};
}
const answerDiffGap=(diff,side)=>side==='Expected'?(diff.kind==='continued'?'Expected ends here':'Expected has nothing here'):diff.kind==='empty'?'Empty answer':diff.kind==='stopped'?'Received ends here':'Received has nothing here';
// One side with its difference marked. `spans` are the parts of the text the scorer compared:
// the preview shows only those, and text between them (reasoning) is never marked. Marker words
// come from CSS generated content, which screen readers announce but copying leaves out.
export function markedAnswer(text,side,label,diff,{preview=false,spans=null}={}) {
  const from=preview?side.context_start:0,until=preview?side.context_end:text.length,pieces=[];
  let at=from;
  for(const [a,b] of spans?.length?spans:[[0,text.length]]){
    const start=Math.max(a,from),end=Math.min(b,until);if(end<=start)continue;
    if(!preview&&start>at)pieces.push([at,start,false]);
    pieces.push([start,end,true]);at=end;
  }
  if(!preview&&at<until)pieces.push([at,until,false]);
  const gap=`<mark class="answer-diff-mark answer-diff-gap" data-gap="${escape(answerDiffGap(diff,label))}"></mark>`;
  let html='',gapShown=side.end>side.start;
  for(const [start,end,compared] of pieces){
    if(!gapShown&&compared&&side.start<end){
      const at=Math.max(start,side.start);html+=escape(text.slice(start,at))+gap;gapShown=true;html+=escape(text.slice(at,end));continue;
    }
    const markStart=Math.max(start,side.start),markEnd=Math.min(end,side.end);
    html+=compared&&markStart<markEnd?`${escape(text.slice(start,markStart))}<mark class="answer-diff-mark" data-side="${escape(label)}">${escape(text.slice(markStart,markEnd))}</mark>${escape(text.slice(markEnd,end))}`:escape(text.slice(start,end));
  }
  if(!gapShown)html+=gap;
  return `${preview&&side.more_before?'…':''}${html}${preview&&(side.more_after||side.end>until)?'…':''}`;
}
export function metric(label,value,detail=''){return `<div class="metric"><dt>${escape(label)}</dt><dd>${escape(value)}</dd>${detail?`<small>${escape(detail)}</small>`:''}</div>`;}
export function renderGpuSnapshots(snapshots) {
  const row=(sample,value,freshness)=>{
    const labels=Object.entries(sample.labels || {}).map(([key,val])=>`${key}=${val}`).join(' · ');
    return `<tr><td>${escape(sample.name)}${labels?`<small>${escape(labels)}</small>`:''}</td><td class="mono">${escape(value)}</td><td>${escape(freshness)}</td></tr>`;
  };
  return snapshots.map(snapshot=>{
    const phase=human(snapshot.phase);
    const measurements=(snapshot.samples || []).map(sample=>row(sample,
      sample.invalid_value?'Unavailable':[sample.value ?? '—',sample.unit].filter(part=>part!=null&&part!=='').join(' '),
      sample.stale?'Stale':sample.age_seconds==null?'Scrape only':`${number(sample.age_seconds,1)} s old`));
    const counts=(snapshot.gpu_clock_counts || []).map(sample=>{
      const period=Number(sample.labels?.window_size_in_ms)/1000;
      const window=Number.isFinite(period)&&period>0?` over ${number(period,3)} s`:'';
      const source=sample.stale?'Stale · ':'';
      return sample.labels?.clock_event
        ?row(sample,sample.invalid_value?'Count unavailable':counted(sample.value,'sample'),`${source}Rolling count${window}`)
        :row(sample,'Count unavailable',`${source}Exporter placeholder`);
    });
    const rows=[...measurements,...counts].join('');
    return `<div class="metric-table" tabindex="0" role="region" aria-label="${escape(phase)} GPU telemetry">
      <h3>${escape(phase)} <span class="hint">${date(snapshot.collected_at)}</span></h3>
      ${snapshot.reason?`<p class="hint" style="margin:12px 0">${escape(snapshot.reason)}</p>`:''}
      ${snapshot.unavailable?.length?`<p class="hint" style="margin:12px 0">Unavailable: ${snapshot.unavailable.map(human).map(escape).join(', ')}</p>`:''}
      ${rows?`<table><thead><tr><th>Metric</th><th>Value</th><th>Freshness</th></tr></thead><tbody>${rows}</tbody></table>`:''}
    </div>`;
  }).join('');
}
export function loadAcceptanceChangeLabel(change, status) {
  if(change===undefined)return `Recorded: ${human(status||'inconclusive')}`;
  return ({gained:'Newly accepted',lost:'Lost',unchanged_accepted:'Still accepted',unchanged_not_accepted:'Still not accepted',not_established_in_baseline:'Not established in baseline',accepted_baseline_not_established:'Accepted now; not established in baseline',not_established_in_current:'Not established in current',not_established:'Not established',not_tested_in_baseline:'Not tested in baseline',not_tested_in_current:'Not tested in current',work_changed:'Requested work changed'})[change]||human(change||'inconclusive');
}
export function isProbe(r){return ['client_cancel','client_deadline','deadline_probe'].includes(r.scenario)||r.error_code==='intentional_cancellation';}
export function comparisonOutputs(target) {
  if(target.observed_outputs)return target.observed_outputs;
  const seen=new Set(),rows=[];
  const recordedWork=work=>work&&typeof work==='object'&&!Array.isArray(work)&&Object.keys(work).length>0;
  for(const row of target.comparisons||[]){
    const key=JSON.stringify([row.check,comparisonCohort(row)]),work=row.output_work;
    if(seen.has(key)||!recordedWork(work?.current)||!recordedWork(work?.baseline))continue;
    seen.add(key);
    for(const [metric,valueKey,countKey] of [['output_tokens','reported_output_tokens_p50','reported_token_samples'],['output_chars','output_chars_p50','valid_completions']])rows.push({metric,check:row.check,scenario:row.scenario,load_point:row.load_point,baseline:work.baseline[valueKey],current:work.current[valueKey],baseline_samples:work.baseline[countKey],current_samples:work.current[countKey],descriptive:true,aggregation:'median'});
  }
  return rows;
}
export function comparisonChange(row) {
  if(row.change_withheld)return 'Not comparable';
  if(row.metric==='attribution_outcome'||(row.metric==='policy_acceptance'&&row.check==='gateway_access')){
    return row.status==='inconclusive'?'Not comparable':row.current===row.baseline?'Same outcome':'Outcome changed';
  }
  if(row.metric==='policy_acceptance')return row.current===row.baseline?'Same qualification':'Qualification changed';
  if(row.current==null||row.baseline==null)return 'Not measured';
  const delta=row.current-row.baseline;
  if(delta===0)return 'No change';
  if(row.metric.endsWith('_rate'))return `${delta>0?'+':''}${number(delta*100,1)} percentage points`;
  if(row.baseline===0)return `${delta>0?'+':''}${comparisonValue(row,delta)} · from zero`;
  const percent=delta*100/row.baseline;
  return `${percent>0?'+':''}${number(percent,1)}%`;
}
export function comparisonMetricLabel(row) {
  return ({attribution_outcome:'Attribution outcome',correctness_rate:'Correct answers',valid_completion_rate:'Completed valid responses',error_rate:'Request errors',latency_ms:'Full response time',latency_p95_ms:'Full response time · p95',first_output_ms:'First useful output',first_output_p95_ms:'First useful output · p95',first_output_uncached_ms:'First useful output · mostly uncached prompt',first_output_cached_ms:'First useful output · mostly cached prompt',max_stream_gap_ms:'Longest pause per response',max_stream_gap_p95_ms:'Longest pause per response · p95',output_tokens_per_second:'Output rate, including initial wait',generation_tokens_per_second:'Generation pace',output_tokens:'Answer length · tokens',output_chars:'Answer length · characters'})[row.metric]||human(row.metric);
}
export function comparisonWarnings(row) {
  return row.warnings?.length?row.warnings.map(w=>w.message):row.status==='inconclusive'?[row.reason||'Insufficient evidence to interpret this change.']:[];
}
export function comparisonCategory(row){if(row.metric==='attribution_outcome')return 'gateway-attribution-outcomes';if(row.check==='gateway_access')return 'gateway-access-decisions';if(row.check==='gateway_policy'&&row.metric==='policy_acceptance')return 'gateway-policy-outcomes';return ['correctness_rate','output_tokens','output_chars'].includes(row.metric)?'answers':['valid_completion_rate','error_rate'].includes(row.metric)?'delivery':'timing';}
export function comparisonWarningSummary(row) {
  const notes=[];
  for(const warning of row.warnings||[]){
    if(warning.code==='output_work_changed'){
      const key=row.aggregation==='p95'?'reported_output_tokens_p95':'reported_output_tokens_p50';
      const before=row.output_work?.baseline?.[key],after=row.output_work?.current?.[key];
      notes.push(before!=null&&after!=null&&before!==after?`Answer length changed${row.aggregation==='p95'?' (p95)':''}: ${number(before)} → ${number(after)} tokens.`:'Answer lengths differ.');
    }else if(warning.code==='client_delayed'){
      for(const [name,q] of Object.entries(row.timing_quality||{}))if(q.status==='client_delayed')notes.push(q.scope==='legacy_run_maximum'?`${name} recorded a run-wide Giraffe delay; request-level overlap was not recorded.`:`Giraffe delays affected ${q.affected_requests}/${q.total_requests} ${name.toLowerCase()} requests.`);
    }else if(warning.code==='sample_uncertainty')notes.push('Sample uncertainty limits this assessment.');
    else if(warning.code==='input_work_changed')notes.push('Input workload differs.');
    else if(warning.code==='missing_timing')notes.push('Some response timings are missing.');
    else if(warning.code==='timing_version')notes.push('Timing measurement methods differ.');
    else if(warning.code==='cache_evidence_missing')notes.push('Some responses lack prompt-cache evidence.');
    else if(warning.code==='cache_share_changed')notes.push('Share of mostly cached requests changed between runs.');
    else notes.push(warning.message);
  }
  return [...new Set(notes.length?notes:comparisonWarnings(row))];
}
export function comparisonPolicyOutcomes(outcomes) {
  if(!Array.isArray(outcomes))return '';
  return outcomes.map(user=>`<div><small>${escape(user.identity)} · ${number(user.admitted)} admitted · ${number(user.rejected)} rejected</small></div>`).join('');
}
export function comparisonTable(rows) {
  return `<div class="comparison-values">${rows.map(row=>{
    const warnings=comparisonWarnings(row),shortWarnings=comparisonWarningSummary(row),commonWindow=row.aggregation==='common_window';
    const showReason=row.check==='gateway_policy'&&row.metric==='policy_acceptance'&&['fail','inconclusive'].includes(row.status)&&typeof row.reason==='string'&&row.reason.trim()&&!warnings.some(warning=>typeof warning==='string'&&warning.trim()===row.reason.trim());
    const aggregation=commonWindow?'Common window':row.aggregation==='observed'?(row.metric==='attribution_outcome'?'Observed outcome':'Policy evidence'):({mean:'Rate',p95:'P95'}[row.aggregation]||'Median');
    let label;
    if(row.aggregation==='observed')label=row.status==='fail'?'Observed failure':warnings.length?'Unverified':'Observed';
    else if(commonWindow)label=row.status==='fail'?'Observed decrease':warnings.length?'Warning':'Observed';
    else if(row.descriptive)label='Observed';
    else label=row.status==='fail'?'Regression detected':warnings.length?'Warning':row.improved?'Improvement detected':'No material regression';
    return `<article class="comparison-measurement"${row.evidenceId?` id="${escape(row.evidenceId)}" tabindex="-1"`:''} data-metric="${escape(row.metric)}"><div class="comparison-measurement-heading"><h4>${escape(comparisonMetricLabel(row))}</h4><small>${aggregation} · ${escape(label)}</small></div><dl class="comparison-value-grid"><div><dt>Baseline</dt><dd>${comparisonValue(row,row.baseline)}</dd><small>n=${number(row.baseline_samples)}${row.cache_unknown_samples?.baseline?` · ${number(row.cache_unknown_samples.baseline)} unknown cache`:''}</small>${row.metric==='policy_acceptance'?comparisonPolicyOutcomes(row.baseline_outcomes):''}</div><div><dt>Current</dt><dd>${comparisonValue(row,row.current)}</dd><small>n=${number(row.current_samples)}${row.cache_unknown_samples?.current?` · ${number(row.cache_unknown_samples.current)} unknown cache`:''}</small>${row.metric==='policy_acceptance'?comparisonPolicyOutcomes(row.current_outcomes):''}</div><div><dt>Change</dt><dd>${comparisonChange(row)}</dd></div></dl>${showReason?`<p class="hint">${escape(row.reason)}</p>`:''}${commonWindow&&row.method?`<p class="hint">${escape(row.method)}</p>`:''}${warnings.length?`<div class="comparison-brief-warning">${shortWarnings.map(w=>`<p>${escape(w)}</p>`).join('')}<details class="comparison-support"><summary>Why this warning?</summary><ul>${warnings.map(w=>`<li>${escape(w)}</li>`).join('')}</ul></details></div>`:''}${row.worsening_interval_95?`<details class="comparison-statistics"><summary>Statistical details</summary><p>95% interval for worsening: ${row.worsening_interval_95.map(v=>number(v,1)).join(' to ')} ${row.change_unit==='percentage_points'?'percentage points':'%'}. Threshold: ${number(row.threshold,1)} ${row.change_unit==='percentage_points'?'percentage points':'%'}. Warnings still apply.</p></details>`:''}</article>`;
  }).join('')}</div>`;
}
export function comparisonCohort(row){return row.load_point?['source','type','workload','shape','pattern','level','rate','bursts','phase','role'].map(name=>row.load_point[name]):row.scenario;}
export function comparisonValue(row,value){if(value==null)return '—';if(typeof value!=='number')return escape(typeof value==='string'?value:JSON.stringify(value));if(row.metric==='accepted_arrival_rate')return `${number(value,2)} req/s`;if(row.metric.endsWith('_rate'))return `${number(value*100,1)}%`;if(row.metric.endsWith('_ms'))return ms(value);return `${number(value,2)}${row.metric.endsWith('tokens_per_second')?' tok/s':row.metric==='output_tokens'?' tokens':row.metric==='output_chars'?' chars':''}`;}
export function renderDeploymentChange(diff) {
  if(!diff)return '';
  const changed=(diff.fields||[]).filter(row=>row.change!=='no_observed_change').map(row=>row.field),intended=diff.intended_change;
  let summary=changed.length?`Deployment change: ${changed.join(', ')}`:'No observed deployment changes.';
  const launch=diff.launch_comparison||{},warnings=[...(launch.warnings||[])];
  if(changed.length&&intended&&!diff.confounded&&launch.status!=='unverified')summary+=' (one intended change)';
  const fields=Array.isArray(intended)?intended:[intended];
  const wholeFieldWarning='The whole serving.launch_arguments field was declared intended; additional changes within that field are not checked separately.';
  if(fields.includes('serving.launch_arguments')&&!warnings.includes(wholeFieldWarning))warnings.push(wholeFieldWarning);
  const settings=(launch.settings||[]).map(row=>`<li>${escape(`${row.flag} (${row.source}): ${JSON.stringify(row.baseline)} → ${JSON.stringify(row.current)} (${row.change}; ${row.change==='unverified'?'equivalence unverified':row.intended?'intended':'additional change'})`)}</li>`).join('');
  return `<p class="deployment-change">${escape(summary)}</p>${launch.status==='unverified'?'<p><strong>Launch setting comparison unverified.</strong></p>':''}${warnings.map(warning=>`<p class="hint">${escape(warning)}</p>`).join('')}${settings?`<ul>${settings}</ul>`:''}${diff.confounded?`<p><strong>Confounded: multiple unrelated changes.</strong></p>${intended?`<p class="hint">Intended change: ${escape(fields.join(', '))}</p>`:''}`:''}${diff.unknown_baseline?'<p class="hint">Baseline deployment configuration was not recorded.</p>':''}${diff.interpretation?`<p class="hint">${escape(diff.interpretation)}</p>`:''}`;
}
const placementMeasures={total_allocation:'Total allocation',gpu_allocation:'GPU memory (VRAM)',weights:'Weights',context_cache:'Context cache',compute_buffers:'Compute buffers',weight_load_delta:'Weight load memory',kv_cache_pool:'KV cache pool'};
const placementScope='Observed once after the first successful inference request, beside the workload, and collected when the run’s requests are finished, so it never shortens any check or target; read at the configured endpoint; other replicas unverified. llama.cpp can keep part of the weights in host memory even when every layer is offloaded; compare the GPU share between runs.';
const scopeHelp=(...records)=>[...new Set(records.map(record=>record?.scope).filter(Boolean))].map(scope=>`Scope: ${scope}.`).concat(placementScope).join(' ');
// Same rule as placement_visible in deployment.py.
export const placementVisible=record=>!!record&&typeof record==='object'&&(record.state==='observed'||(record.runtime!==null&&record.runtime!==undefined));
export function placementText(record) {
  if(!record||typeof record!=='object')return 'Unavailable · Not recorded.';
  const share=record.gpu_share;let label;
  if(record.state==='partial')label=`Memory only · ${record.reason||'Not recorded.'}`;
  else if(record.state!=='observed'||!['cpu','gpu','mixed'].includes(record.placement))label=`Unavailable · ${record.reason||'Not recorded.'}`;
  else if(record.placement==='mixed'&&typeof share==='number'){const cpu=Math.round((1-share)*100);label=`Mixed · ${cpu}% CPU / ${100-cpu}% GPU${record.share_basis==='weights'?' of weights':''}`;}
  else label=record.placement==='mixed'?'Mixed':record.placement.toUpperCase();
  return [label,record.source,record.collected_at&&Number.isFinite(new Date(record.collected_at).getTime())?date(record.collected_at):''].filter(Boolean).join(' · ');
}
const memoryLabel=row=>`${placementMeasures[row.measure]||row.measure}${row.device?` (${row.device})`:''}`;
export const placementMemory=record=>(Array.isArray(record?.memory)?record.memory:[]).filter(row=>row&&Number.isInteger(row.bytes)).map(row=>`${memoryLabel(row)} ${memorySize(row.bytes)}`).join(' · ');
export function renderPlacement(record,name='placement') {
  if(!placementVisible(record))return '';
  const memory=placementMemory(record);
  return `<p class="deployment-placement"><strong>Model placement</strong> ${escape(placementText(record))}${infoHelp(`placement-${name}`,'Model placement',scopeHelp(record))}</p>${memory?`<p class="hint">${escape(memory)}</p>`:''}`;
}
export function renderPlacementComparison(placement,name='placement') {
  if(!placement)return '';
  const signed=value=>`${value<0?'-':'+'}${memorySize(Math.abs(value))}`;
  const memory=(placement.memory||[]).map(row=>`<p class="hint">${escape(`${memoryLabel(row)}: ${memorySize(row.baseline)} → ${memorySize(row.current)} (${signed(row.difference)})`)}</p>`).join('');
  return `<p class="deployment-placement">${escape(`Baseline model placement: ${placementText(placement.baseline)}`)}${infoHelp(`placement-comparison-${name}`,'Model placement',`${placement.interpretation||''} ${scopeHelp(placement.baseline,placement.current)}`.trim())}</p><p class="deployment-placement">${escape(`Current model placement: ${placementText(placement.current)}`)}</p>${memory}${placement.memory_note?`<p class="hint">${escape(placement.memory_note)}</p>`:''}`;
}
// Same words as host_memory_comparison_lines in summary_text.py.
const hostMemoryLabels={ram:'Host RAM used',swap:'Host swap used'},hostMemorySources={'giraffe-local-sampler':"Giraffe's local sampler",node_exporter:'node_exporter'};
const hostMemoryHelp='Host-wide RAM and swap cover every process on the serving host. Peak memory (RAM) elsewhere in the report covers only Giraffe. Each side shows the first reading and peak, the capacity at that peak, growth, and reading coverage. Giraffe uses node_exporter when targets[].host_metrics_url is configured, including on forwarded local ports. Otherwise, Giraffe samples loopback targets locally about once per second while requests are in flight. Each peak difference requires matching measurement definitions, sampling and workload coverage, complete readings, and comparable overlapping traffic.';
export function renderHostMemoryComparison(comparison,name='host-memory') {
  if(!comparison)return '';
  const signed=value=>`${value<0?'-':'+'}${memorySize(Math.abs(value))}`,rows=comparison.metrics||{};
  const help=infoHelp(`host-memory-comparison-${name}`,'Host memory',`${hostMemoryHelp} ${comparison.interpretation||''}`.trim());
  const lower=reason=>reason[0].toLowerCase()+reason.slice(1);
  const side=(row,recorded)=>{
    const value=row?`${memorySize(row.start_used_bytes)} → ${memorySize(row.peak_used_bytes)} of ${memorySize(row.peak_total_bytes)} (${signed(row.peak_used_bytes-row.start_used_bytes)})`:'not measured';
    const {samples,attempted}=row||recorded||{};
    if(!Number.isInteger(samples))return value;
    const incomplete=Number.isInteger(attempted)&&samples!==attempted;
    const count=incomplete?`${number(samples)} of ${number(attempted)}`:number(samples);
    const plural=(incomplete?attempted:samples)===1?'':'s';
    return `${value}, ${count} reading${plural}`;
  };
  const reasons=new Set();
  let hasReadings=false;
  const lines=Object.entries(hostMemoryLabels).map(([metric,label],index)=>{
    const row=rows[metric]||{},reason=row.reason||'not recorded';
    const [old,newer]=[comparison.baseline?.[metric],comparison.current?.[metric]];
    hasReadings ||= Boolean(row.baseline||row.current||old?.attempted||newer?.attempted);
    reasons.add(row.reason);
    const result=typeof row.difference_bytes==='number'?`peak difference ${signed(row.difference_bytes)}`:`comparison unavailable: ${lower(reason)}`;
    return `<p class="host-memory">${escape(`${label} (host-wide, start → peak): baseline ${side(row.baseline,old)}, current ${side(row.current,newer)}; ${result}`)}${index?'':help}</p>${row.note?`<p class="hint">${escape(row.note)}</p>`:''}`;
  }).join('');
  const [reason]=reasons;
  if(!hasReadings&&reasons.size===1&&reason)return `<p class="host-memory">${escape(`Host memory comparison unavailable: ${lower(reason).replace(/\.+$/,'')}.`)}${help}</p>`;
  const source=record=>{
    if(!record||!Object.keys(hostMemoryLabels).some(metric=>record[metric]&&'peak_used_bytes' in record[metric]))return null;
    const host=record.host||{},window=record.window||{};
    const label=`${host.label||'unknown host'}${host.os?` (${host.os})`:''}`;
    const every=typeof window.interval_seconds==='number'?`, every ${number(window.interval_seconds,1)} s`:'';
    const overlapped=window.overlapping_targets?'; targets overlapped':'';
    return `measured on ${label} by ${hostMemorySources[record.source]||record.source}; window: ${window.definition||'not recorded'}${every}${overlapped}.`;
  };
  const [baseline,current]=[source(comparison.baseline),source(comparison.current)];
  const sources=baseline&&baseline===current?[baseline[0].toUpperCase()+baseline.slice(1)]:[['Baseline',baseline],['Current',current]].filter(([,text])=>text).map(([side,text])=>`${side}: ${text}`);
  return lines+sources.map(text=>`<p class="hint">${escape(text)}</p>`).join('');
}
export function renderLogprobEvidence(record) {
  return record.logprob_evidence?`<h3>Token log probabilities</h3><pre>${escape(JSON.stringify(record.logprob_evidence,null,2))}</pre>`:'';
}
export const TOOL_CALL_REPLY='Answered with a tool call';
// The client marks these replies. The mark stays when the calls themselves were not kept.
export const toolCallReply=record=>record?.tool_call_reply===true;
export const toolCallsText=calls=>(calls || []).map(call=>`${call?.function?.name || call?.name || 'unnamed tool'}(${call?.function?.arguments ?? call?.arguments ?? ''})`).join('\n');
export const serverRejected=record=>record?.error_code==='server_rejected';
const errorWithServerMessage=record=>[record.error,record.server_message&&`Server message: ${record.server_message}`].filter(Boolean).join(' · ');
// The editor's message-type names (form-config MESSAGE_TYPE_LABELS); this module cannot import it.
export const INPUT_MESSAGE_LABELS={system:'System',developer:'Developer',user:'User',assistant:'Assistant',assistant_tool_call:'Assistant tool call',tool:'Tool result'};
function renderInputMessage(message) {
  const calls=Array.isArray(message?.tool_calls)?message.tool_calls:[];
  const type=message?.role==='assistant'&&calls.length?'assistant_tool_call':message?.role;
  const heading=`${escape(INPUT_MESSAGE_LABELS[type] || message?.role)}${message?.role==='tool'?` · answers ${message.tool_call_id?`<code>${escape(message.tool_call_id)}</code>`:'no call'}`:''}`;
  const content=Array.isArray(message?.content)?message.content.map(part=>part.type==='text'?part.text:`[Image · ${part.image_url.url}]`).join('\n'):message?.content;
  const text=typeof content==='string'||!calls.length?`<div class="body-output"><pre>${escape(content)}</pre></div>`:'';
  return `<h4 class="input-message">${heading}</h4>${text}${calls.length?`<div class="body-output"><pre>${escape(toolCallsText(calls))}</pre></div>`:''}`;
}
export function renderActualToolCalls(record) {
  if(!record.tool_evaluation&&!record.evaluation?.tool_expectation&&!record.tool_calls?.length)return '';
  return `<h3>Actual tool calls</h3>${record.tool_calls?.length?`<div class="body-output"><pre>${escape(JSON.stringify(record.tool_calls,null,2))}</pre></div>`:'<p class="body-not-retained">No tool-call body retained or recorded. See the tool-call outcome for what was checked.</p>'}`;
}
export function renderResponseEvents(record) {
  if(!record.response_events?.length&&!record.response_events_truncated)return '';
  return `<details class="response-events"><summary>Response event sequence</summary><p class="hint">Bounded protocol metadata in arrival order. Text and arguments are not included.${record.response_events_truncated?' The event list was truncated.':''}</p><pre>${escape(JSON.stringify(record.response_events || [],null,2))}</pre></details>`;
}
export function memorySize(value,resources={}) {
  if(typeof value!=='number')return ['unavailable','not measured on this platform'].includes(resources.memory_measurement)||resources.measurement_available===false?'not measured on this platform':'not recorded';
  return value>=1024**3?`${number(value/1024**3,2)} GiB`:`${number(value/1024**2,1)} MiB`;
}
const responseWarningLabels={
  repeated_tail:'Repeated text at the end of the answer',
  excessive_whitespace:'Excessive whitespace after the answer (many line breaks)'
};
const hasResponseWarning=record=>record?.response_warnings?.length>0;
function responseWarningText(record) {
  return record.response_warnings.map(code=>responseWarningLabels[code] || 'Response warning').join(' · ');
}
function renderResponseWarnings(summary) {
  if(!summary)return '';
  return `<section class="notice warning" role="status"><strong>${number(summary.count)} request${summary.count===1?'':'s'} with response warnings across this run</strong>
    <ul>${summary.observed.map(code=>`<li>${responseWarningLabels[code]}</li>`).join('')}</ul>
    <p>Throughput still counts reported output tokens. ${summary.observed.includes('repeated_tail')?'A reply that repeated text until the output cap can count as a wrong answer.':'These warnings do not change answer scores.'}</p>
    <button type="button" class="text-button" data-action="show-response-warnings">Show flagged requests</button></section>`;
}
export function requestFilterStatus(record) {
  if(['timeout','timed_out'].includes(record.status))return 'timed_out';
  if(['running','cancelled','failed'].includes(record.status))return record.status;
  if(['queued','reserved','skipped'].includes(record.status))return 'not_started';
  if(record.score===false||record.valid===false)return 'failed';
  return record.score===true?'passed':'unscored';
}
export const conditionStatusClass=status=>({passed:'pass',failed:'fail',waiting:'idle',stopped:'cancelled',timed_out:'timeout',not_started:'idle',unscored:'inconclusive'}[status] || status);
// Sites start on a staggered grid, are jittered, then relaxed once so spots are even.
export function coatPolygons(sites,width,height,inset=0,reach=Infinity) {
  return sites.map(([x,y],index)=>{
    let polygon=[[inset,inset],[width-inset,inset],[width-inset,height-inset],[inset,height-inset]];
    for(let j=0;j<sites.length&&polygon.length;j++){
      if(j===index)continue;
      const [px,py]=sites[j],a=px-x,b=py-y;
      if(Math.abs(a)>reach||Math.abs(b)>reach)continue;
      const c=(px*px+py*py-x*x-y*y)/2-inset*Math.hypot(a,b),clipped=[];
      for(let k=0;k<polygon.length;k++){
        const p=polygon[k],q=polygon[(k+1)%polygon.length],dp=a*p[0]+b*p[1]-c,dq=a*q[0]+b*q[1]-c;
        if(dp<=0)clipped.push(p);
        if((dp<0&&dq>0)||(dp>0&&dq<0)){const t=dp/(dp-dq);clipped.push([p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])]);}
      }
      polygon=clipped;
    }
    return polygon;
  });
}
export function coatGeometry(count,width,height,{seed=count,columns,inset=4.5,jitter=.55,relax=true,stagger=.25}={}) {
  let state32=(seed*2654435761)>>>0;
  const random=()=>{state32=(state32+0x6D2B79F5)>>>0;let t=state32;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return ((t^t>>>14)>>>0)/4294967296;};
  columns ||= Math.max(1,Math.round(Math.sqrt(count*width/height)));
  const rows=Math.ceil(count/columns),dx=width/columns,dy=height/rows;
  // Spread sites evenly across rows so a short final row never stretches into slabs.
  const perRow=Array.from({length:rows},(_,row)=>Math.floor(count/rows)+(row<count%rows?1:0));
  let sites=perRow.flatMap((n,row)=>Array.from({length:n},(_,column)=>{
    const step=width/n,shift=row%2?stagger:-stagger;
    return [Math.min(width-1,Math.max(1,(column+.5+shift+(random()-.5)*jitter)*step)),Math.min(height-1,Math.max(1,(row+.5+(random()-.5)*jitter)*dy))];
  }));
  // One Lloyd step: move each site to its cell centroid.
  const reach=4*Math.max(dx,dy);
  if(relax)sites=coatPolygons(sites,width,height,0,reach).map((polygon,i)=>{
    if(polygon.length<3)return sites[i];
    let area=0,cx=0,cy=0;
    for(let k=0;k<polygon.length;k++){const [x0,y0]=polygon[k],[x1,y1]=polygon[(k+1)%polygon.length],cross=x0*y1-x1*y0;area+=cross;cx+=(x0+x1)*cross;cy+=(y0+y1)*cross;}
    return area?[cx/(3*area),cy/(3*area)]:sites[i];
  });
  const outlines=coatPolygons(sites,width,height,0,reach),inner=coatPolygons(sites,width,height,inset,reach);
  return sites.map((site,i)=>({site,points:(inner[i].length>2?inner[i]:outlines[i]).map(([x,y])=>`${x.toFixed(2)},${y.toFixed(2)}`).join(' ')}));
}
// Source: src/giraffe/states.py.
export const RUN={QUEUED:'queued',RUNNING:'running',STOPPING:'stopping',COMPLETED:'completed',INTERRUPTED:'interrupted',ERROR:'error'};
export const RUN_IN_PROGRESS_STATES = [RUN.RUNNING,RUN.QUEUED,RUN.STOPPING];
export const RUN_TERMINAL_STATES = [RUN.COMPLETED,RUN.INTERRUPTED,RUN.ERROR];
export const activeState = (run) => run && RUN_IN_PROGRESS_STATES.includes(run.state);
// Every measurement state (giraffe.states.METRIC_STATES) has its own label.
export const metricStateLabels = {measured:'Measured',estimated:'Estimated',not_measured:'Not measured',not_collected:'Not collected',not_applicable:'Not applicable',insufficient_evidence:'Insufficient evidence',not_supported:'Not supported',not_observed:'Not observed',no_baseline:'No baseline'};
const metricStateLabel = state => metricStateLabels[state] || human(state);
export const statusLabels = {not_applicable:'Not applicable',measured:'Measured',warmup:'Warmup',pass:'Passed',fail:'Failed',failed:'Failed',timeout:'Timed out',inconclusive:'Inconclusive',skipped:'Not run',idle:'Unused',blocked:'Blocked',suspended:'Suspended',no_recent_activity:'No recent activity',running:'Running',queued:'Queued',reserved:'Reserved',stopping:'Stopping',error:'Runner error',completed:'Finished',stopped:'Stopped',cancelled:'Cancelled',interrupted:'Interrupted'};
export const statusIcons = {pass:'✓',fail:'×',failed:'×',timeout:'◷',inconclusive:'?',skipped:'–',idle:'○',blocked:'!',suspended:'Ⅱ',no_recent_activity:'◷',running:'·',queued:'○',reserved:'○',stopping:'·',error:'×',completed:'✓',stopped:'⊘',cancelled:'⊘',interrupted:'!'};
export function spotGlyph(points,status) {
  const vertices=points.split(' ').map(point=>point.split(',').map(Number)),x=vertices.reduce((sum,p)=>sum+p[0],0)/vertices.length,y=vertices.reduce((sum,p)=>sum+p[1],0)/vertices.length;
  return `<text class="spot-glyph" x="${x.toFixed(2)}" y="${y.toFixed(2)}" aria-hidden="true">${statusIcons[status] || '?'}</text>`;
}

// Renderers that read the injected run source (and later view state and adapters).
// The body is not indented so moved template literals keep their exact markup.
export const inProgress=status=>[RUN.RUNNING,RUN.QUEUED,'reserved',RUN.STOPPING].includes(status);
export function orderedRequests(report) {
  return [...report.requests].sort((a,b)=>{
    if(Number.isFinite(a.dispatch_ms)&&Number.isFinite(b.dispatch_ms))return a.dispatch_ms-b.dispatch_ms;
    return (Date.parse(a.started_at)||0)-(Date.parse(b.started_at)||0);
  });
}
export const conditionStatusNames={passed:'Passed',failed:'Failed',inconclusive:'Inconclusive',running:'Running',waiting:'Waiting',skipped:'Not run',stopped:'Stopped',cancelled:'Cancelled',timed_out:'Timed out',not_started:'Not started',unscored:'Unscored'};
export const conditionStatusGlyphs={passed:'✓',failed:'✕',inconclusive:'!',running:'·',waiting:'○',skipped:'–',stopped:'■',cancelled:'■',timed_out:'◷',not_started:'○',unscored:'!'};
export function requestFilterOptions(filter,statuses=[]) {
  const values=[...new Set(['running','passed','failed','timed_out','not_started',...statuses,...(filter!=='all'?[filter]:[])])];
  return `<option value="all"${filter==='all'?' selected':''}>All statuses</option>${values.map(status=>`<option value="${escape(status)}"${filter===status?' selected':''}>${escape(conditionStatusNames[status] || human(status))}</option>`).join('')}`;
}
export function conditionProgress(view) {
  const {summary:s}=view,total=s.planned,done=s.completed||0,active=s.running||0;
  return `${number(done)}${total==null?'':` of ${s.planned_kind==='upper_bound'?'up to ':''}${number(total)}`} requests finished · ${number(active)} active${s.not_started>0?` · ${number(s.not_started)} not started`:''}`;
}
export function conditionIdentity(view) {
  return `Condition #${String(view.number).padStart(2,'0')}${view.summary.planned_condition===false?' · Additional recorded condition':''}`;
}
export function conditionDescription(condition,summary) {
  const point=loadPointIdentity(condition.id || '');
  if(point){
    const level=condition.parameters?.concurrency ?? condition.level ?? point.level,rate=condition.parameters?.rate_rps ?? condition.rate_rps ?? point.rate;
    const pattern={constant:'Constant arrivals',poisson:'Poisson arrivals',bursts:'Bursts',interference:'Short-answer comparison'}[point.pattern];
    const delivery=rate!=null?`${number(rate,2)} requests/s`:level!=null?`${number(level)} at once`:'';
    return [pattern,delivery,point.bursts&&point.pattern!=='bursts'?'with bursts':''].filter(Boolean).join(' · ') || 'Concurrency not recorded';
  }
  if(summary.concurrency_description)return summary.concurrency_description;
  const p=condition.parameters || {},rate=p.rate_rps ?? condition.rate_rps,recordedLevel=String(condition.id||'').match(/(?:^|_)c(\d+)(?:_|\.|$)/),level=p.concurrency ?? condition.level ?? (recordedLevel?Number(recordedLevel[1]):null);
  return rate!=null?`${number(rate,2)} requests/s`:level!=null?`${number(level)} at once`:'Concurrency not recorded';
}
export function isSetupCondition(condition) {
  const id=String(condition.id || ''),p=condition.parameters || {};
  return [condition.load_type,condition.kind,condition.phase,condition.cohort,p.cohort,p.phase].some(value=>/^(setup|preparation|priming|calibration|warmup|warm_up|warm-up)$/i.test(String(value || '')))
    || /^(?:warm|warmup|warm_up|warm-up|recovery_prime)$|^(?:setup|warmup|warm_up)(?:_|$)|(?:^|_)calibration(?:_|$)/.test(id);
}
function prefillScenarioName(id) {
  const match=/^prefill_(cold|cache_hit)_(\d+)$/.exec(id);
  return match?`${match[1]==='cold'?'Unique prompt':'Exact repeat'} · ${number(Number(match[2]))} tokens`:'';
}
export function conditionDisplayName(condition,summary) {
  const point=loadPointIdentity(condition.id || ''),p=condition.parameters || {};
  if(point?.shape)return loadShapeLabel(point.shape).replace(' → ',' / ').replace(/\/ ([A-Z])/,(_,letter)=>'/ '+letter.toLowerCase());
  if(point?.type==='mixed')return 'Mixed traffic';
  if(point?.type==='stress')return {input:'Large-input stress',output:'Large-output stress',large_input:'Large-input stress',large_output:'Large-output stress'}[point.workload] || 'Token stress';
  if(point?.type==='interference')return /\.baseline(?:\.|$)/.test(condition.id)?'Short answers alone':'Short answers with a long request';
  const input=condition.input || p.input_shape,output=condition.output || p.output_shape;
  if(input&&output)return `${human(input)} input / ${String(output).toLowerCase()} output`;
  const name=prefillScenarioName(condition.id) || summary.name || condition.label || phaseName(condition.id);
  return name.replace(/\s*[·→]?\s*(?:at )?[\d,]+ (?:at once|concurrent requests?)$/i,'').replace(/\s*·\s*$/,'');
}
export const phaseNames={"knee":"Knee discovery","gateway_access":"Gateway access policy","scale_down_baseline":"Scale-down baseline","scale_down_long":"Active answers during removal","scale_down_followup":"Traffic during and after removal","initial":"First request","readiness":"Readiness","warm":"Warm-up","short":"Short requests","long":"Long requests","generation":"Generation speed","context":"Long-context recall","correctness":"Answer correctness","json":"Structured JSON","sustained":"Sustained load","recovery":"Recovery check","recovery_baseline":"Recovery baseline","recovery_prime":"Recovery preparation","limits":"Output limits","stop_control":"Stop-sequence baseline","client_cancel":"Client cancellation","client_deadline":"Client deadline","backend_cancel":"Server cancellation","backend_cancel_control":"Server cancellation baseline","backend_cancel_followup":"Server cancellation follow-up","cancellation_probe":"Cancellation probes","cancellation_baseline":"Cancellation baseline","pack_control":"One request at a time","pack_loaded":"Repeat requests","request_pack":"Your questions","prefix_shared":"Shared prefix","prefix_independent":"Independent prefixes","prefix_history":"Growing conversation history","consistency":"Repeated-request consistency","judging":"AI evaluation","connection":"Connection","deadline_probe":"Client deadline","gateway_attribution":"Gateway usage attribution"};
export const phasePurposes={"access":"Checks that the server is reachable and can answer a request.","serving":"Checks that the server returns valid answers reliably.","generation":"Measures how quickly the server generates an answer.","context":"Checks whether the model can recall facts from a long input.","correctness":"Checks answers against the expected answers for different questions.","json":"Checks whether answers follow the required JSON structure.","recovery":"Checks whether normal answers return after sustained heavy traffic.","cancellation":"Checks request limits, cancellation, and the server's ability to keep serving afterwards.","prefix":"Compares serving behavior when requests share an input prefix or use independent prefixes.","prefill":"Measures the engine-reported prompt processing rate at each prompt length, with a fresh opening line and with an exact repeat.","consistency":"Checks whether repeated copies of each prompt produce consistent answers under load.","sessions":"Checks whether answers stay correct as conversation history grows across turns.","tools":"Checks whether the model selects tools and uses their results correctly.","judging":"Asks an AI evaluator to check a recorded answer against its expected answer."};
export const phaseChecks={"knee":"knee","initial":"access","readiness":"access","warm":"serving","short":"serving","long":"serving","generation":"generation","context":"context","correctness":"correctness","json":"json","sustained":"recovery","recovery":"recovery","recovery_baseline":"recovery","recovery_prime":"recovery","limits":"cancellation","stop_control":"cancellation","client_cancel":"cancellation","client_deadline":"cancellation","backend_cancel":"cancellation","backend_cancel_control":"cancellation","backend_cancel_followup":"cancellation","cancellation_probe":"cancellation","cancellation_baseline":"cancellation","pack_control":"correctness","pack_loaded":"correctness","request_pack":"correctness","prefix_shared":"prefix","prefix_independent":"prefix","prefix_history":"prefix","consistency":"consistency","judging":"judging","connection":"access","deadline_probe":"cancellation"};
export const plainName=value=>String(value).replaceAll('_',' ').replaceAll('-',' ').toLowerCase().replace(/^./,c=>c.toUpperCase());
export function phaseName(id,workload={}) {
  const comparison=/^load_primary_interference_c(\d+)\.(baseline|probe)(?:\.|$)/.exec(String(id));
  if(comparison)return `${comparison[2]==='baseline'?'Short answers alone':'Short answers with a long request'} at ${counted(Number(comparison[1]),'concurrent request')}`;
  id=String(id || 'requests');let m;
  if(m=/^consistency_c(\d+)_(.+?)(?:_p\d+)?$/.exec(id))return `${plainName(m[2])} input consistency · ${Number(m[1])} at once`;
  if(m=/^session_(.+?)(?:_turn\d+)?$/.exec(id))return `${plainName(m[1])} sessions`;
  if(m=/^tools(?:_(.+))?_(auto|forced|required|none|named)_(complete|stream)$/.exec(id))return `${m[1]?plainName(m[1])+' tool calls':'Tool calls'} · ${{auto:'automatic',forced:'forced',required:'required',none:'no tools',named:'named tool'}[m[2]]} · ${m[3]==='stream'?'streaming':'non-streaming'}`;
  if(m=/^tools_(.+)_(complete|stream)(?:_turn\d+)?$/.exec(id))return `${plainName(m[1])} conversation · ${m[2]==='stream'?'streaming':'non-streaming'}`;
  if(m=/^(correctness|json)_c(\d+)$/.exec(id))return `${phaseNames[m[1]]} · ${Number(m[2])} at once`;
  return prefillScenarioName(id) || phaseNames[id] || plainName(id);
}
export function fallbackConditionId(scenario) {
  return String(scenario || 'requests').replace(/^(consistency_c\d+_.+?)_p\d+$/,'$1').replace(/^(session_.+)_turn\d+$/,'$1').replace(/^(tools_.+_(?:complete|stream))_turn\d+$/,'$1');
}
export function fallbackCheck(scenario) {
  if(scenario.startsWith('load_'))return 'load';
  if(phaseChecks[scenario])return phaseChecks[scenario];
  if(scenario.startsWith('session_'))return 'sessions';
  return ['consistency','tools','prefix','prefill','context','correctness','json'].find(key=>scenario.startsWith(key+'_')) || 'serving';
}
export function requestPositions(records) {
  const groups=new Map(),positions=new Map();
  for(const record of records){const key=JSON.stringify([record.target,record.condition_id || fallbackConditionId(record.scenario)]);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(record);}
  for(const peers of groups.values()){
    peers.sort((a,b)=>Number.isFinite(a.slot)&&Number.isFinite(b.slot)?a.slot-b.slot:Number.isFinite(a.dispatch_ms)&&Number.isFinite(b.dispatch_ms)?a.dispatch_ms-b.dispatch_ms:(Date.parse(a.started_at)||0)-(Date.parse(b.started_at)||0));
    peers.forEach((record,index)=>positions.set(record,{index:index+1,total:peers.length}));
  }
  return positions;
}
function requestMilliseconds(value) {
  if(!finitePerformance(value))return 'Unavailable';
  return `${Math.abs(value)<.001?performanceNumber(value):number(value,3)} ms`;
}
// Same names as PREFILL_SOURCES in models.py.
const prefillSources={'llamacpp.timings':'llama.cpp','ollama.timings':'Ollama'};
function requestTimingChange(measurement) {
  if(!measurement||![measurement.baseline,measurement.current,measurement.delta].every(finitePerformance))return 'Unavailable';
  const {baseline,current,delta}=measurement;
  return `${requestMilliseconds(baseline)} → ${requestMilliseconds(current)} (${delta>0?'+':''}${requestMilliseconds(delta)})`;
}
export function renderRequestTimings(record,baseline) {
  const evidence=record.prefill;
  const engine=evidence?.scope==='per_request'?prefillSources[evidence.source]:undefined;
  const duration=engine&&finitePerformance(evidence.duration_ms)&&evidence.duration_ms>0?evidence.duration_ms:null;
  const source=[];
  if(duration!=null){
    source.push(engine);
    for(const [count,label] of [[evidence.processed_tokens,'new'],[evidence.cached_tokens,'cached']]){
      if(Number.isSafeInteger(count)&&count>=0)source.push(`${number(count)} ${label} ${count===1?'token':'tokens'}`);
    }
  }
  const target=baseline?.targets?.find(item=>item.target===record.target);
  const match=duration!=null&&Array.isArray(target?.request_timings)&&target.request_timings.find(item=>item?.request_id===record.id);
  const hint=(description,measurement)=>[description,baseline&&`Baseline comparison · ${requestTimingChange(measurement)}`].filter(Boolean).join(' · ');
  const pair=record.service_timing;
  const services=pair?.source==='litellm.openai_headers'&&pair.scope==='non_streaming_response'
    &&[pair.gateway_overhead_ms,pair.provider_processing_ms].every(value=>finitePerformance(value)&&value>=0)
    ?metric('Gateway overhead',requestMilliseconds(pair.gateway_overhead_ms),'Reported by LiteLLM for this response')
      +metric('Model server processing',requestMilliseconds(pair.provider_processing_ms),'Provider API time. Any remaining wait is unattributed.')
    :'';
  return metric('Time to first answer',requestMilliseconds(record.first_output_ms),hint('First answer observed by the client',match?.first_output_ms))
    +metric('Server prefill time',requestMilliseconds(duration),hint(source.join(' · '),match?.prefill_ms))
    +services;
}
export function renderRequestTermination(record) {
  const labels={request_timeout:'Request timeout reached',user_stop:'Stopped by user',server_shutdown:'Stopped by shutdown',run_duration_limit:'Run traffic duration limit reached',memory_limit:'Memory guardrail reached',error_threshold:'Error threshold reached',rate_limit_threshold:'HTTP 429 rate limit threshold',intentional_deadline:'Intentional deadline probe'};
  const reason=record.termination_reason,limit=record.termination_limit_seconds,timeout=record.request_timeout_seconds;
  if(reason==null&&limit==null&&timeout==null)return '';
  return `<section class="request-termination"><h3>Request limits &amp; stop reason</h3><dl class="metrics-grid">${metric('Configured request timeout',timeout==null?'Not recorded':elapsed(timeout))}${reason?metric('Stop reason',labels[reason] || human(reason)):''}${limit!=null?metric('Effective deadline',elapsed(limit),'May be shortened by the remaining run duration or an intentional probe'):''}</dl>${record.error?`<p class="hint">${escape(record.error)}</p>`:''}</section>`;
}
export const checkGroups=[
  {id:'answers',title:'Answers',blurb:'Is the output right?',checks:['access','serving','correctness','json','context','tools']},
  {id:'speed',title:'Speed & load',blurb:'How fast, and under how much load?',checks:['first_output','generation','prefill','load','knee','multi_user']},
  {id:'reliability',title:'Reliability',blurb:'Does it hold up over time?',checks:['recovery','sessions','consistency','scale_down']},
  {id:'server',title:'Diagnostics',blurb:'Evidence from the server itself.',checks:['cancellation','prefix','gpu','gateway_access','gateway_attribution','gateway_policy']},
];
export const checkGuide={
  gateway_access:{name:'Gateway access policy',purpose:'Check declared allow and deny behavior for existing test identities.',sends:'One bounded chat-completion request per case, using environment references.',shows:'Expected and observed decisions; incomplete or unsupported evidence remains unverified.',needs:'LiteLLM endpoint and existing test identities'},
  gateway_policy:{name:'Gateway quotas & priorities',purpose:'Exercise a declared admission policy for separate test identities.',sends:'Bounded identical requests per identity through LiteLLM; no gateway configuration changes.',shows:'Affected-user rejections, continued peer service, actual work and evidence qualifications.'},
  gateway_attribution:{name:'Gateway usage attribution',purpose:'Compare each test identity’s final usage with gateway request logs.',sends:'Bounded marked requests using selected identities, followed by read-only evidence requests.',shows:'Matched, mismatched or unverified identity and token counts. Missing evidence stays inconclusive.',needs:'LiteLLM spend logs and identity environment-variable references'},
  multi_user:{name:'Multi-user',purpose:'See which users become slow or fail while sharing one endpoint.',sends:'Repeated user work, matched noisy neighbors or selected-user cancellation; all share the request limits.',shows:'Per-user delivery and qualified interference or cancellation observations.'},
  scale_down:{name:'Scale-down continuity',purpose:'Observe active answers during an external replica removal.',sends:'A long streaming cohort and bounded follow-up traffic.',shows:'Client-visible continuity, backend drain semantics and remaining capacity separately.',needs:'Streaming, at least two replicas, and read-only lifecycle evidence'},
  load:{name:'Load test',purpose:'Workloads, request rates and bursts in one place.',sends:'Selected workloads under maintained concurrency, arrivals and bursts.',shows:'Delivery, per-response criteria and highest tested accepted load.'},
  knee:{name:'Knee discovery',purpose:'Automatically find where more concurrent requests stop improving throughput.',sends:'The same workload at concurrency levels chosen from earlier measurements.',shows:'Throughput, latency and errors at each level, with a knee estimate when the measurements support one.'},
  access:{name:'Endpoint response',purpose:'Can this endpoint return an answer?',sends:'One short generated request, shared with timing checks.',shows:'Whether the endpoint, authentication and model produce a valid answer.'},
  serving:{name:'Response validity',purpose:'Look for errors, empty answers and broken streams.',help:'Checks for errors, empty answers and broken streams. Wrong answers are checked separately. Some failures from other tests also count.'},
  correctness:{name:'Answer correctness',purpose:'Compare model answers with the answers you expect.',help:'Built-in mode repeats known questions. My questions runs an individual-question pass and the applicable repeated traffic. Missing scores can make the result inconclusive.'},
  json:{name:'JSON correctness',purpose:'Check that JSON answers have the right fields, types and values.',sends:'Generated questions requesting a defined JSON structure.',shows:'Valid JSON, required fields, expected types and known values.'},
  context:{name:'Context recall',purpose:'Find out whether facts survive inside long questions.',sends:'Known facts placed at different positions and lengths in generated questions.',shows:'Recall at the exercised lengths. Use your server’s configured context limit.',needs:'Check the server context limit'},
  tools:{name:'Tool-call correctness',purpose:'Check tool calls and any required assistant text. Nothing is run.',sends:'Configured fixtures can require none, auto, required or a named tool. The built-in weather check uses automatic selection. Optional legacy forced-choice diagnostics run separately.',shows:'Separate protocol, choice compliance, argument schema, task and assistant text outcomes against configured expectations.',needs:'Tool-capable model and endpoint'},
  first_output:{name:'First answer',purpose:'Measure how long users wait before useful answer text arrives.',sends:'One initial request and repeated short requests, shared with response-health checks.',shows:'Initial and subsequent answer delays, separate from reasoning text.',needs:'Streaming enabled'},
  generation:{name:'Generation',purpose:'Measure completion speed and interruptions in streamed answers.',sends:'Repeated requests to reproduce a generated passage.',shows:'Response time, stream pauses and client-observed generation pace when streamed token counts support it.',needs:'Streaming for pauses; compatible cumulative usage for generation pace'},
  recovery:{name:'Recovery after load',purpose:'Check whether normal responses return after sustained traffic.',sends:'Sustained traffic followed by bounded health-check requests.',shows:'Post-load errors, correctness and response timing. Shared limits can shorten the load period.'},
  sessions:{name:'Concurrent conversations',purpose:'Check several multi-turn conversations at the same time.',sends:'Conversation turns with prepared history, earlier model replies, or both.',shows:'Completion and turn behavior across concurrent conversations.'},
  consistency:{name:'Answer consistency',purpose:'Check that repeated questions get matching answers under load.',sends:'Repeated generated questions at the chosen sizes and loads.',shows:'Whether these answers agree under exact or whitespace-normalized comparison.'},
  cancellation:{name:'Cancellation & timeouts',purpose:'Check stopped requests, output limits and service health afterward.',sends:'Output/stop controls, intentional cancellation, short deadlines and follow-up health requests.',shows:'Client behavior and recovery. Server-side proof needs supported logs or traces.'},
  prefill:{name:'Prompt processing speed',purpose:'See how fast the engine reads prompts of each length.',sends:'Prompts of each length with a fresh opening line, one at a time, then one exact repeat.',shows:'The engine\'s own prompt processing rate per length, when it reports one.'},
  prefix:{name:'Prompt cache evidence',purpose:'See if the server reuses work when prompts start the same way.',sends:'Requests with shared opening text and conversation history, plus comparisons.',shows:'Cache evidence when available. Faster responses alone do not prove cache reuse.'},
  gpu:{name:'GPU metrics',purpose:'Read GPU stats your server already publishes.',sends:'Reads your metrics URL; adds no inference requests.',shows:'Available GPU measurements and their freshness. Missing data remains unknown.',needs:'Existing metrics endpoint'},
};
export function catalogTitle(id) {return checkGuide[id]?.name || human(id);}
export const scaleDownLabels={continuity:'Client-visible continuity',drain:'Backend drain semantics',capacity:'Remaining capacity'};
export const loadSizes=['short','medium','long'];
export const loadShapes=loadSizes.flatMap(input=>loadSizes.map(output=>`${input}_${output}`));
export const loadTitles={combinations:'Input → output combinations',mixed:'Mixed traffic',interference:'Long input during an active short stream',stress:'Token stress · large input and output'};
export function loadInterferenceTitle(mode) {return mode==='short_during_long'?'Short request during an active long answer':loadTitles.interference;}
export function loadShapeLabel(shape) {const [input,output]=shape.split('_');return `${human(input)} input → ${human(output)} output`;}
export function loadElapsed(seconds) {return `${Math.floor(seconds/60)}m ${Math.round(seconds%60)}s`;}
export function loadPointIdentity(id) {
  const match=/^load_primary_(combinations|mixed|stress)_([a-z_]+?)_(concurrent|constant|poisson|bursts)(_bursts)?_(?:c([0-9]+)|r([0-9.e+-]+)|only)(?:\.|$)/.exec(id);
  if(match)return {id,type:match[1],workload:match[2],shape:loadShapes.includes(match[2])?match[2]:null,pattern:match[3],bursts:Boolean(match[4])||match[3]==='bursts',level:match[5]?Number(match[5]):null,rate:match[6]?Number(match[6]):null};
  const comparison=/^load_primary_interference_c([0-9]+)(?:\.|$)/.exec(id);
  return comparison?{id,type:'interference',workload:'interference',pattern:'interference',level:Number(comparison[1])}:null;
}
export function loadWorkloadTitle(point) {return point.type==='interference'?loadInterferenceTitle(point.interference_mode||point.interference?.mode):loadTitles[point.type]||human(point.type);}
// A condition within its workload's section: shape · traffic · level, without the workload's name.
export function loadPointResultLabel(point) {
  const traffic={concurrent:'Maintain concurrent requests',constant:'Constant',poisson:'Poisson',bursts:'Bursts only',interference:'Short-answer comparison'}[point.pattern]||human(point.pattern);
  return `${point.shape?loadShapeLabel(point.shape)+' · ':''}${traffic}${point.bursts&&point.pattern!=='bursts'?' + bursts':''}${point.level!=null?' · '+counted(point.level,'concurrent request'):point.rate!=null?' · '+point.rate+' requests/second':''}${point.source&&point.source!=='primary'?' · '+human(point.source):''}`;
}
export function loadPointLabel(point) {return `${loadWorkloadTitle(point)} · ${loadPointResultLabel(point)}`;}
export function loadOutputCoverage(coverage) {
  if(!coverage)return 'not required';
  const thresholds=[...new Set(Object.values(coverage.threshold_tokens_by_request||{}))].sort((a,b)=>a-b);
  const threshold=coverage.threshold_tokens!=null?`at least ${number(coverage.threshold_tokens)} tokens`:`per-request sent-cap thresholds (${thresholds.map(n=>number(n)).join(', ')} tokens)`;
  const configured=coverage.profile_output_cap!=null&&coverage.threshold_tokens!=null?` (${number(coverage.min_output_percent)}% of Long output cap ${number(coverage.profile_output_cap)}); actual sent budgets: ${(coverage.sent_budgets||[]).map(n=>number(n)).join(', ')} tokens`:'';
  return `${number(coverage.output_covered)} / ${number(coverage.required)} ${threshold}${configured}; ${number(coverage.input_verified)} input verified`;
}
export function renderLoadGroupQualification(group) {
  const q=group.input_qualification,budgets=group.saved_question_budgets||[];
  if(!q&&!budgets.length)return '';
  return `<section class="load-group-qualification" data-live-key="qualification:${escape(group.id)}"><h5>${escape(loadShapeLabel(group.shape))}</h5>${q?`<p>Input shape qualification: ${number(q.in_class)} / ${number(q.known_valid)} known-length valid responses in ${escape(human(q.size))} class; ${number(q.out_of_class)} outside; ${number(q.unknown_valid)} unknown-length valid responses.</p><p>${escape(q.reason||'Input class exercised.')}</p>`:''}${budgets.map(row=>`<p>${escape(row.note)}</p>`).join('')}</section>`;
}
export function renderGatewayPolicyResults(data) {
  return `<section class="multi-user-results"><h3>Gateway policy · ${escape(data.qualification)}</h3><p>${escape(data.interpretation)}</p><div class="metric-table" tabindex="0" role="region" aria-label="Gateway policy identity outcomes"><table><thead><tr><th>Identity / tier</th><th>RPM</th><th>Admitted</th><th>Rejected</th><th>Completed / cap</th><th>Actual input tokens</th><th>Actual output tokens (including reasoning)</th></tr></thead><tbody>${data.users.map(u=>`<tr><td>${escape(u.identity)}<small>${escape(u.priority||'')}</small></td><td>${number(u.declared_rpm)}</td><td>${number(u.admitted)}</td><td>${number(u.rejected)}</td><td>${number(u.completed)} / ${number(u.planned)}</td><td>${escape(u.input_tokens.map(v=>v??'unknown').join(', '))}</td><td>${escape((u.completion_tokens||u.output_tokens).map(v=>v??'unknown').join(', '))}</td></tr>`).join('')}</tbody></table></div><p>Peer continuation: ${data.peer_continuation?'observed':'unverified'} · Overlap: ${data.overlap_observed?'observed':'unverified'} · Comparable work: ${data.comparable_actual_work?'observed':'unverified'}</p><details><summary>Policy settings and qualification</summary><pre>${escape(JSON.stringify(data,null,2))}</pre></details></section>`;
}
export function renderSessionResults(performance) {
  const rate=value=>value==null?'Unmeasured':`${number(value,1)} tok/s`;
  const columns=row=>`<td>${row.completed ?? 0} / ${row.attempted ?? 0}</td><td>${rate(row.generation_tokens_per_second_mean)}</td><td>${rate(row.generation_tokens_per_second_p50)}</td><td>${rate(row.generation_tokens_per_second_p10)}</td><td>${ms(row.first_output_p95_ms)}</td><td>${ms(row.p95_ms)}</td><td>${ms(row.max_stream_gap_ms)}</td><td>${row.unmeasured_generation_requests ?? 0}</td><td>${row.capped_responses ?? 0}</td>`;
  const header='<th>Completed / sent</th><th>Mean tok/s</th><th>Median tok/s</th><th>p10 tok/s</th><th>First output p95</th><th>Response p95</th><th>Longest pause</th><th>Unmeasured rate</th><th>Capped replies</th>';
  return `<section class="check-observations"><h3>Conversation performance</h3><dl class="metrics-grid">${metric('Average generation speed per user',rate(performance.mean_user_generation_tokens_per_second),`Equal weight for ${performance.users_with_measured_generation} measured users; excludes first-output waiting and inter-turn pauses`)}${metric('Conversation completion',`${performance.completed_conversations} / ${performance.planned_conversations}`,'All planned turns completed; output caps and answer quality are reported separately')}${metric('Concurrent requests observed',`${performance.achieved_request_overlap} / ${performance.configured_concurrency}`,'Observed client overlap / configured conversation concurrency; users may pause between turns')}${metric('Total output throughput',rate(performance.aggregate_output_tokens_per_second),'All measured users combined over the recorded workload window, including pauses')}</dl><p class="hint">Raw client-observed estimates; see client timing quality above. p10 describes slower responses. Capped replies are not quality-certified.</p>
  ${performance.sampling?`<details><summary>Sampled pauses and lengths · seed ${number(performance.sampling.seed)}</summary><p class="hint">${number(performance.attempted)} sent / ${number(performance.planned_turns)} planned turns. Input target and locally prepared tokens cover only the new user message; server input usage covers the whole conversation. Inputs are prepared before traffic; pauses include dispatch wait. Output caps do not guarantee answer lengths.</p><div class="metric-table"><table><thead><tr><th>Conversation / turn</th><th>Pause requested / actual (s)</th><th>Input target / local new message</th><th>Server input / output tokens</th><th>Output cap</th></tr></thead><tbody>${(performance.sampled_requests||[]).map(row=>`<tr><td>${escape(row.session_id)} · ${number(row.turn)}</td><td>${number(row.requested_pause_seconds,3)} / ${number(row.actual_pause_seconds,3)}</td><td>${number(row.input_target_tokens)} / ${number(row.input_preparation?.input_tokens)}</td><td>${number(row.actual_input_tokens)} / ${number(row.actual_output_tokens)}</td><td>${number(row.output_cap_tokens)}</td></tr>`).join('')}</tbody></table></div></details>`:''}
  <h3>By task type</h3><div class="metric-table"><table><thead><tr><th>Task</th>${header}</tr></thead><tbody>${performance.tasks.map(row=>`<tr><td>${escape(row.task_type)}<small>${escape(row.mode)}</small></td>${columns(row)}</tr>`).join('')}</tbody></table></div>
  <details><summary>By conversation turn</summary><div class="metric-table"><table><thead><tr><th>Task / turn</th>${header}</tr></thead><tbody>${performance.turns.map(row=>`<tr><td>${escape(row.task_type)} · turn ${row.turn}<small>${escape(row.mode)}</small></td>${columns(row)}</tr>`).join('')}</tbody></table></div></details>
  <details><summary>Each user's results</summary><div class="metric-table"><table><thead><tr><th>User / task</th>${header}<th>Conversation</th></tr></thead><tbody>${performance.users.map(row=>`<tr><td>${escape(row.session_id)}<small>${escape(row.task_type)}</small></td>${columns(row)}<td>${row.conversation_completed?'Completed':escape(row.stop_reason || 'Incomplete')}</td></tr>`).join('')}</tbody></table></div></details></section>`;
}
export function summaryReport(detail){return {checks:detail.summary?.checks||[],requests:detail.live_requests||[],abort_reason:detail.abort_reason};}
export function reportSummary(report){const summary=report.observations?.summary;return typeof summary==='string'?summary.trim():'';}
export function knownCounts(value) {
  const object=value=>value!==null&&typeof value==='object'&&!Array.isArray(value);
  const count=value=>Number.isSafeInteger(value)&&value>=0;
  const validTarget=value=>object(value)&&['sent','budget_counted','budget_counted_unsent','budget_exempt','saved_observations'].every(key=>count(value[key]))&&object(value.budget_exempt_by_reason)&&Object.entries(value.budget_exempt_by_reason).every(([reason,value])=>['preflight','restart_readiness'].includes(reason)&&count(value));
  return object(value)&&value.available===true&&typeof value.complete==='boolean'&&validTarget(value)&&object(value.targets)&&Object.values(value.targets).every(validTarget)?value:null;
}
export function shortReason(reason) {
  const text=String(reason || '').replace(/To conclude,\s*/gi,'').trim();
  const sentences=(text.match(/[\s\S]+?(?:[.!?]+(?=\s|$)|$)/g)||[text])
    .map(sentence=>sentence.replace(/^(\s*["'“‘(\[{]*)(\p{L})/u,(_,prefix,letter)=>prefix+letter.toUpperCase()));
  const summary=sentences.slice(0,2).join('').trim();
  return {summary,rest:sentences.slice(2).join('').trim()};
}
export function storageOmission(report) {
  const storage=report.manifest?.storage;if(!storage||!storage.response_bodies_omitted&&!storage.limit_exceeded)return '';
  return notice(`Storage limit on disk: ${number(storage.response_bodies_omitted)} response ${storage.response_bodies_omitted===1?'body':'bodies'} omitted. ${storage.reason || 'Request metadata, scores and timing were preserved.'}${storage.limit_exceeded?' Request metadata alone exceeds the configured limit on disk.':''}`,'warning');
}
export function checkViolationIds(check,report) {
  const ids=new Set();
  const visit=value=>{
    if(!value||typeof value!=='object')return;
    for(const [key,items] of Object.entries(value)){
      if(key==='timing_violations'){
        // Load groups partition qualified IDs from unattributed IDs before reporting.
        const qualifiedLoad=check.id==='load'&&Array.isArray(value.unattributed_timing_violations);
        const clientDelayed=value.timing_quality?.status==='client_delayed'||check.metrics?.timing_quality?.status==='client_delayed';
        if(Array.isArray(value.qualified_timing_violations)||(!qualifiedLoad&&clientDelayed))continue;
      }
      if(['violations','timing_violations','qualified_timing_violations'].includes(key)&&Array.isArray(items)){
        for(const item of items){const id=typeof item==='string'?item:item?.request_id||item?.id;if(id)ids.add(id);}
      }else if(typeof items==='object')visit(items);
    }
  };
  visit(check.metrics);
  const conditions=report.conditions||Object.values(report.observations?.targets||{}).flatMap(target=>target.conditions||[]);
  for(const condition of conditions)if((!condition.target||condition.target===check.target)&&(condition.check_id===check.id||condition.check_ids?.includes(check.id)))visit(condition);
  return ids;
}
export function isFailingRequest(record,violations=null) {
  if(record.evaluation_error||record.status==='evaluation_error'||violations?.has(record.id))return true;
  return !record.intentional&&!isProbe(record)&&(record.score===false||record.valid===false||['failed','timeout','timed_out'].includes(record.status));
}
export function requestPriority(record,violations=null) {return record.score===false?-2:isFailingRequest(record,violations)?-1:0;}
export function findingRequests(check,report) {
  const violations=checkViolationIds(check,report),ids=new Set([...(check.evidence_ids||[]),...violations]);
  const records=report.requests.filter(r=>ids.has(r.id));
  return check.status==='pass'?records:records.sort((a,b)=>requestPriority(a,violations)-requestPriority(b,violations));
}
export function checkHasFailingRequests(check,report) {
  const violations=checkViolationIds(check,report);
  return findingRequests(check,report).some(record=>isFailingRequest(record,violations));
}
export function renderGatewayAttributionResults(metrics){
  if(!metrics.identities?.length)return '';
  return `<div class="metric-table"><h3>Per-identity attribution</h3><p class="hint">Missing, delayed or incomplete evidence remains unverified. Token totals include matched requests only.</p><table><thead><tr><th>Identity</th><th>Matched</th><th>Mismatched</th><th>Unverified</th><th>Matched input / output tokens</th></tr></thead><tbody>${metrics.identities.map(row=>`<tr><td>${escape(row.identity)}</td><td>${number(row.matched_requests)}</td><td>${number(row.mismatched_requests)}</td><td>${number(row.unverified_requests)}</td><td>${number(row.prompt_tokens)} / ${number(row.completion_tokens)}</td></tr>`).join('')}</tbody></table></div>`;
}
function prefillRate(value) {
  const magnitude=Math.abs(value);
  const rendered=(magnitude>0&&magnitude<.01)||magnitude>=1e20?value.toExponential(2):number(value,2);
  return `${rendered} tok/s`;
}
// Presentation only. The report projection qualifies saved measurement provenance.
export function renderPrefillResults(p){
  if(!p)return '';
  if(p.notice)return `<div class="metric-table prefill-results"><p class="hint">${escape(p.notice)}</p></div>`;
  if(!Array.isArray(p.lengths)||!p.lengths.length)return '';
  const tokens=value=>`${number(value)} tokens`;
  const serverWide=entry=>{
    const row=entry?.server_wide,length=entry?.requested_input_tokens;
    if(!row)return [];
    const measured=row.state==='measured'&&Number.isFinite(row.tokens_per_second);
    const help=measured?`Pooled over ${number(row.requests)} unique prompts: ${number(row.computed_tokens)} new tokens in ${number(row.prefill_seconds,2)} s of vLLM prefill time. Unfinished requests from other traffic can slow it. It is not a sample and is never compared.`:row.reason||'No usable vLLM metrics.';
    return [`<tr><td>${tokens(length)}</td><td>Server-wide</td><td>${measured?`${prefillRate(row.tokens_per_second)} pooled`:'Unavailable'}${infoHelp(`prefill-${length}-server-wide`,`Server-wide · ${tokens(length)}`,help)}</td><td>—</td><td>—</td><td>${measured?`${number(row.computed_tokens)} / —`:'—'}</td><td>—</td><td>vLLM metrics · server-wide</td></tr>`];
  };
  const rows=p.lengths.flatMap(entry=>['cold','cache_hit'].map(condition=>{
    const length=entry?.requested_input_tokens;
    const row=entry?.conditions?.[condition]||{};
    const label=row.label||(condition==='cold'?'Unique prompt':'Exact repeat'),key=`prefill-${length}-${condition}`;
    const notes=Array.isArray(row.notes)?row.notes.join(' '):'';
    const first=row.first_output_n&&Number.isFinite(row.first_output_median_ms)?
      `${ms(row.first_output_median_ms)}${infoHelp(`${key}-first`,`Time to first answer · ${label} · ${tokens(length)}`,row.first_output_text)}`:'—';
    const samples=Number.isSafeInteger(row.n)&&Number.isSafeInteger(row.planned)?`${number(row.n)} of ${number(row.planned)}`:'—';
    const measured=row.state==='measured'&&Number.isFinite(row.median_tokens_per_second);
    const heading=`${label} · ${tokens(length)}`;
    const cells=`<td>${tokens(length)}</td><td>${escape(label)}</td>`;
    if(!measured)return `<tr>${cells}<td>Unavailable${infoHelp(key,heading,row.reason||'No qualified sample.',notes?`<p>${escape(notes)}</p>`:'')}</td><td>${samples}</td><td>—</td><td>—</td><td>${first}</td><td>—</td></tr>`;
    const rate=prefillRate(row.median_tokens_per_second);
    const repeat=condition==='cache_hit'?`Engine rate on the repeat: ${rate} for ${number(row.processed_tokens_median)} new tokens in ${number(row.prompt_ms_median,1)} ms.`:'';
    const engine=[prefillSources[row.source]||'Engine',row.engine_version].filter(Boolean).join(' ');
    return `<tr>${cells}<td>${condition==='cold'?`${rate} median`:'—'}${infoHelp(key,heading,[repeat,notes].filter(Boolean).join(' '))}</td><td>${samples}</td><td>${number(row.input_tokens_median)}</td><td>${number(row.processed_tokens_median)} / ${number(row.cached_tokens_median)}</td><td>${first}</td><td>${escape(engine)} timings · per request</td></tr>`;
  }).concat(serverWide(entry)));
  return `<div class="metric-table prefill-results"><h3>Prompt processing by length</h3><p class="hint">Median rates require request-attributed engine timing. Server-wide metrics may include other traffic. Latest-request readings need a verified request match.</p><table><thead><tr><th>Length</th><th>Prompt scenario</th><th>Prefill tok/s</th><th>Samples</th><th>Input tokens (engine)</th><th>New / cached tokens</th><th>Time to first answer</th><th>Source</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
}
export function comparisonLoadLabel(point) {
  const shape=point.shape||point.workload,shortDuringLong=point.interference_mode==='short_during_long';
  const workload=shortDuringLong?loadInterferenceTitle(point.interference_mode):loadShapes.includes(shape)?loadShapeLabel(shape):loadTitles[point.type]||human(shape||point.type);
  const traffic=point.pattern==='concurrent'?`maintained concurrency${point.level!=null?' '+number(point.level):''}`:({constant:'constant arrivals',poisson:'Poisson arrivals',bursts:'bursts',interference:'short-answer comparison'})[point.pattern]||human(point.pattern);
  const phase=point.pattern==='interference'?(shortDuringLong?(point.role==='long_stream'?'Long-answer background':({baseline:'Short-only control',probe:'During a long answer'})[point.phase]):(point.role==='probe'?'Long-input probe':({baseline:'Short-only control',probe:'During long-input probe'})[point.phase])):null;
  return `${workload} · ${traffic}${point.rate!=null?' · '+number(point.rate,2)+' requests/second':''}${point.bursts&&point.pattern!=='bursts'?' + bursts':''}${point.source&&point.source!=='primary'?' · '+human(point.source):''}${phase?' · '+phase:''}`;
}
export function infoHelp(name,label,help,details='') {
  if(!help)return '';
  const id=`field-${name}`;
  return `<button type="button" class="field-info" id="${escape(id)}-info" popovertarget="${escape(id)}-help" aria-label="About ${escape(label)}" aria-describedby="${escape(id)}-help-text"><span aria-hidden="true">i</span></button><div id="${escape(id)}-help" class="field-help" popover="auto" data-help-for="${escape(id)}-info" role="note"><strong>${escape(label)}</strong><p id="${escape(id)}-help-text">${escape(help)}</p>${details}</div>`;
}
// A limitation of the verdict, labelled and kept apart from it; the next step sits behind the info button.
// A check's detail layer: one fact per line, "- " lines as a list under their lead (detail_lines in summary_model.py).
export function detailBody(text) {
  const rows=String(text||'').split('\n').map(line=>line.replace(/\s+/g,' ').trim()).filter(Boolean);let html='',items=[];
  const flush=()=>{if(items.length)html+=`<ul>${items.map(item=>`<li>${escape(item)}</li>`).join('')}</ul>`;items=[];};
  for(const row of rows){if(row.startsWith('- '))items.push(row.slice(2));else{flush();html+=`<p>${escape(row)}</p>`;}}
  flush();return html;
}
export function renderCaveat(check,key) {
  const caveat=check.caveat;if(!caveat?.label)return '';
  return `<p class="hint finding-check-caveat"><strong>Caveat · ${escape(caveat.label)}</strong> ${escape(caveat.text||'')} ${infoHelp(`caveat-${encodeURIComponent(key)}`,caveat.label,caveat.next_step||'')}</p>`;
}
export function renderReplyOverlap(check,key) {
  const text=check.metrics?.reply_overlap?.text;if(!text)return '';
  return `<p class="hint finding-check-overlap">${escape(text)} ${infoHelp(`overlap-${encodeURIComponent(key)}`,'Overlapping answers','Counts scored answers arriving at the same moment, from first answer output to completion. Reasoning time and moments when Giraffe itself was delayed are not counted, nor are overlaps under 1 ms. Reaching the limit is not required to pass.')}</p>`;
}
export const comparisonSections=[['answers','Answers & correctness'],['timing','Response timing'],['delivery','Request completion'],['gateway-access-decisions','Gateway access decisions'],['gateway-attribution-outcomes','Gateway attribution outcomes'],['gateway-policy-outcomes','Gateway policy outcomes']];
export function resultActions(report,{completePass=false,savedBaseline=null}={}) {
  const failed=report.checks.filter(c=>c.id!=='baseline'&&['fail','blocked'].includes(c.status));
  if(savedBaseline&&completePass)return '<button class="button primary" data-action="compare-run">Compare a new run</button>';
  if(completePass)return '<button class="button primary" data-action="baseline-dialog">Save baseline</button>';
  if(failed.some(c=>checkHasFailingRequests(c,report)))return '<button class="button primary" data-action="show-failing">Show failing requests</button>';
  const gpuBlocked=Object.values(report.observations?.targets || {}).some(target=>target?.starting_gpu_memory?.status==='blocked');
  if(gpuBlocked&&failed.some(c=>c.status==='blocked'))return '<button class="button primary" data-action="show-inconclusive">Show blocked checks</button>';
  if(report.checks.some(c=>c.id!=='baseline'&&['inconclusive','blocked'].includes(c.status)))return '<button class="button primary" data-action="show-inconclusive">Show inconclusive checks</button>';
  return '';
}
export function renderDiagnostics(report,detail) {
  return `<details class="run-diagnostics"><summary>Run diagnostics</summary><p>Internal run ID: <code>${escape(report?.run_id || 'Not recorded')}</code></p>${renderResources(report,detail)}</details>`;
}
export function renderResources(report,detail={}) {
  const resources=report?.observations?.resources || {},saved=detail.resources || {},peaks=resources.sampled_peak_rss_bytes || {},growth=resources.sampled_peak_growth_bytes || {},exportPeak=saved.sampled_peak_rss_bytes?.export;
  const limit=resources.memory_limit_bytes,active=resources.guardrail_active,unavailable=['unavailable','not measured on this platform'].includes(resources.memory_measurement)||resources.measurement_available===false;
  const guard=resources.memory_limit_reached?(resources.memory_limit_stopped_run?'Memory limit exceeded; unfinished work stopped with partial results. Completed checks keep their results.':'Memory limit exceeded; completed checks keep their results. No work was stopped.') :limit===0?'Memory guardrail disabled (0 = off).':active===true?`Maximum memory (RAM growth during this run): ${memorySize(limit)}. Guardrail active.`:active===false&&unavailable?'Memory guardrail inactive: RAM growth was not measured on this platform.':active===false?'Memory guardrail inactive: RAM at run start was not recorded.':'Memory guardrail status not recorded.';
  return `<section class="panel resource-summary" aria-labelledby="memory-title"><h2 id="memory-title">Peak memory (RAM)</h2><p class="hint">Sampled process RSS and RAM growth since this run started, separate from saved runs on disk. Only growth triggers the guardrail. The report helper uses a separate process; its memory is not included in these values or the guardrail.</p><dl class="metrics-grid">${metric('At run start',memorySize(resources.rss_at_start_bytes,resources))}${metric('Traffic',memorySize(peaks.traffic,resources),'Process RSS')}${metric('Scoring / aggregation',memorySize(peaks.scoring,resources),'Process RSS')}${metric('Traffic RAM growth',memorySize(growth.traffic,resources))}${metric('Scoring / aggregation RAM growth',memorySize(growth.scoring,resources))}${metric('Export',memorySize(exportPeak,saved),'Process RSS')}${metric('Process lifetime peak',memorySize(resources.process_peak_rss_bytes,resources),'Includes earlier runs in the web server; never used for the memory guardrail.')}</dl><p class="${resources.memory_limit_reached?'notice warning':'hint'}">${escape(guard)}</p><p class="hint">${escape(resources.sampling || 'Sampled about once per second; short spikes between samples can be missed.')}</p></section>`;
}
export function renderComparisonDetails(targets) {
  if(!targets.length)return '';
  return `<details class="comparison-support comparison-deployment"><summary>Deployment and comparison details</summary><p class="hint">Changes provide investigation context, not proof of causality. Missing or stale fields do not establish unchanged configuration.</p>${targets.map(target=>`<section><h4>${escape(target.target||target.name||'Target')}</h4><p>${target.configuration_diff?.confounded?'Confounded experiment: other recorded settings changed alongside the intended change.':'Causality unverified.'}</p><pre>${escape(JSON.stringify({configuration_diff:target.configuration_diff,identity_changes:target.identity_changes,telemetry:target.telemetry,consistency:target.consistency_changes},null,2))}</pre></section>`).join('')}</details>`;
}

// Per-run view state. app.js keeps one instance and resets it where it resets the run route.
export function createRunViewState() {
  return {selectedCheck:null,failingRequestsOnly:false,comparisonFilter:null,comparisonCheck:'all',findingEvidence:{id:null,records:new Map(),pending:new Set(),errors:new Map()},
    mosaicFollow:true,mosaicPage:undefined,mosaicLivePage:undefined,mosaicAnimated:undefined,mosaicAutoFocus:undefined,allRequestsOpen:undefined,requestStatusFilter:undefined,
    tab:'checks',checkNavigatorOpen:false,enteredRun:undefined,preparationClocks:undefined,timeoutWarningExpansion:undefined,liveStopReasonState:undefined,
    conditionViews:new Map(),conditionLayouts:new Map(),conditionRun:null,conditionFocus:null,conditionHover:null,conditionDialog:null,conditionDialogSequence:0,
    // Report navigation is scoped to this visit. Polls never override an explicit tab choice.
    // loadPerformance owns pending, again and sequence. resetPerformance invalidates that work.
    reportView:{id:null,tab:null,explicit:false,wasLive:false,terminalSwitch:false,performance:null,target:null,window:null,error:'',pending:false,again:false,sequence:0,lastFetch:0},announcedRuns:new Set(),
    performanceCharts:new Map(),performancePlotViews:new Map(),performanceChartWidths:new Map(),performanceResizeObserver:null,performancePlotScope:null,
    pendingReportReveal:null,pendingComparisonFocus:null,answerChangePages:new Map(),requestEvidenceSequence:0,requestEvidenceFocus:null,requestEvidenceCache:new Map(),spotTipTarget:null,spotTipPosition:null};
}
export const mosaicPageSize=240;
// Coat geometry for recent request counts; pure, so a small shared memo is safe.
const mosaicGeometry=new Map();
export function reticulateCells(count,layout=count) {
  const key=`${count}:${layout}`;
  if(mosaicGeometry.has(key))return mosaicGeometry.get(key);
  const basis=Math.max(count,layout);
  // Spots stay a readable size: a handful of requests never stretch into slabs.
  const size=Math.max(34,Math.min(84,Math.sqrt(960*300/Math.max(1,basis))));
  // Keep the coat roughly 3:1 so small runs still read as spots, not slabs.
  const basisRows=Math.ceil(basis/Math.max(1,Math.min(basis,Math.round(960/size),Math.ceil(Math.sqrt(basis*3))))),columns=Math.ceil(basis/basisRows);
  const rows=Math.max(1,Math.ceil(count/columns)),sites=basis>count?rows*columns:count;
  const width=Math.round(columns*size),height=Math.round(rows*size*.86);
  // Inset each cell by half the channel plus the corner radius; the stroke adds the radius back as a rounded edge.
  const round=Math.max(1.6,size*.075),channel=Math.max(2.4,size*.05);
  // Unused sites on a partial page only bound their neighbours' cells; they are never drawn.
  const cells=coatGeometry(sites,width,height,{columns,inset:channel/2+round}).slice(0,count).map(cell=>cell.points);
  const geometry={cells,width,height,columns,round:Number((round*2).toFixed(2))};
  if(mosaicGeometry.size>8)mosaicGeometry.clear();
  mosaicGeometry.set(key,geometry);return geometry;
}
export function runActivity(run) {
  return activeState(run) && ['suspended', 'no_recent_activity'].includes(run.activity) ? run.activity : null;
}
export function runOutcome(run) {
  const activity=runActivity(run);
  if(activity)return activity;
  // Legacy saved runs can still have cancelled or failed lifecycle states.
  if(run.state==='cancelled'||run.state===RUN.COMPLETED&&(run.abort_reason||run.report?.abort_reason||run.summary?.abort_reason))return 'stopped';
  return activeState(run)||[RUN.ERROR,'failed','cancelled',RUN.INTERRUPTED].includes(run.state)?run.state:run.overall || run.state;
}
export const answerChecks={judge:'AI evaluator',exact:'Exact match',contains:'Contains text',choice:'Multiple choice',json:'JSON check',none:'No answer check'};
// A question with only a must-not-contain list is still checked.
export function answerCheckLabel(item){return item.scorer==='none'&&item.must_not_contain?.length?'Must not contain only':answerChecks[item.scorer] || item.scorer;}
const forbiddenTexts=texts=>texts.map(text=>JSON.stringify(text)).join(', ');

export function liveNodeKey(node) {
  if(node.nodeType!==1)return '#text';
  const identity=['data-live-key','data-condition-key','data-load-point','data-load-result','data-status-slot'].map(name=>node.getAttribute(name)).find(value=>value!==null) ?? node.id;
  return `${node.tagName}:${identity || node.getAttribute('class')?.split(' ')[0] || ''}`;
}
// Patch a subtree in place so focus, open disclosures and scroll positions survive a re-render.
// Returns the elements the caller may animate, or null when the subtree was empty.
export function patchMarkup(parent,html,{document,cancel=null,landing=null}={}) {
  if(!parent.firstChild){parent.innerHTML=html;return null;}
  const template=document.createElement('template');template.innerHTML=html;
  const pendingLandings=[];
  const patch=(parent,next,path)=>{
    const available=new Map();
    for(const child of parent.childNodes){const key=liveNodeKey(child);if(!available.has(key))available.set(key,[]);available.get(key).push(child);}
    const pairs=[...next.childNodes].map(wanted=>({wanted,current:available.get(liveNodeKey(wanted))?.shift()}));
    // Remove obsolete siblings before comparing positions, so a deletion never moves its survivors.
    for(const children of available.values())for(const child of children)parent.removeChild(child);
    let cursor=parent.firstChild;
    for(const {wanted,current} of pairs){
      const identity=`${path}/${liveNodeKey(wanted)}`;
      if(!current){parent.insertBefore(wanted,cursor);continue;}
      if(current!==cursor){
        if(parent.moveBefore)parent.moveBefore(current,cursor);
        else {const focused=current.contains(document.activeElement)?document.activeElement:null;parent.insertBefore(current,cursor);focused?.focus({preventScroll:true});}
      }
      cursor=current.nextSibling;
      if(current.nodeType!==1){if(current.nodeValue!==wanted.nodeValue)current.nodeValue=wanted.nodeValue;continue;}
      if(current.isEqualNode(wanted))continue;
      if(current.getAttribute('data-request-id')!==wanted.getAttribute('data-request-id'))cancel?.(current);
      const land=landing?.(current,wanted);
      for(const attr of [...current.attributes]){
        if(current.tagName==='DETAILS'&&attr.name==='open'||attr.name==='tabindex'&&current.classList.contains('request-spot'))continue;
        if(!wanted.hasAttribute(attr.name))current.removeAttribute(attr.name);
      }
      for(const attr of wanted.attributes){
        if(current.tagName==='DETAILS'&&attr.name==='open'||attr.name==='tabindex'&&current.classList.contains('request-spot'))continue;
        if(current.getAttribute(attr.name)!==attr.value)current.setAttribute(attr.name,attr.value);
      }
      patch(current,wanted,identity);
      if(land)pendingLandings.push([current,`${identity}:${current.closest('[data-request-id]')?.getAttribute('data-request-id') || ''}`]);
    }
  };
  patch(parent,template.content,liveNodeKey(parent));
  return pendingLandings;
}
export function createRunView(context) {
const {source,env,data,actions}=context,viewState=context.view;
const $=(selector,root=env.document)=>root.querySelector(selector);
const $$=(selector,root=env.document)=>[...root.querySelectorAll(selector)];
function displayStatus(status,run=source.detail) {
  // Legacy saved runs can still have the cancelled lifecycle state.
  if(run?.state&&!activeState(run)&&[RUN.RUNNING,RUN.QUEUED,'reserved',RUN.STOPPING].includes(status))return status===RUN.QUEUED?'skipped':['cancelled',RUN.INTERRUPTED].includes(run.state)?'cancelled':'inconclusive';
  return status;
}
const badge = (status, label, run=source.detail) => {const shown=displayStatus(status,run);return `<span class="status ${escape(shown)}" data-state="${escape(shown)}"><span class="status-icon" aria-hidden="true">${statusIcons[shown] || '·'}</span>${escape(shown===status&&label || statusLabels[shown] || shown)}</span>`;};
function probeCondition(record,report=source.detail?.report) {
  if(record.scenario!=='performance_evidence_probe')return null;
  const rows=[...(source.detail?.live_conditions || []),...(report?.conditions || []),...Object.entries(report?.observations?.targets || {}).flatMap(([target,obs])=>(obs.conditions || []).map(row=>({...row,target})))];
  return rows.find(row=>row.target===record.target&&(row.condition_id || row.condition?.id)==='performance_evidence_probe') || record.condition_summary || null;
}
function probePassed(record) {
  const row=probeCondition(record);
  return ['passed','pass'].includes(row?.aggregate_status || row?.condition_verdict || row?.status);
}
function renderProbeReason(record) {
  if(record.scenario!=='performance_evidence_probe')return '';
  const reason=probeCondition(record)?.reason || source.detail?.report?.observations?.targets?.[record.target]?.token_evidence?.reason;
  return reason?`<p class="${probePassed(record)?'hint':'notice warning'}">${escape(reason)}</p>`:'';
}
function requestStatus(record) {
  if(record.scenario==='performance_evidence_probe'&&record.status==='completed')return probePassed(record)?'pass':'inconclusive';
  return [RUN.RUNNING,RUN.QUEUED,'reserved',RUN.STOPPING,'timeout','cancelled','skipped'].includes(record.status)?displayStatus(record.status):requestOutcome(record);
}
// Request glyphs describe request evidence, not the parent check's verdict.
function requestOutcome(record) {
  if(record.scenario==='performance_evidence_probe'&&record.status==='completed')return probePassed(record)?'pass':'inconclusive';
  if(record.status==='running')return 'running';
  if(record.intentional||isProbe(record))return 'inconclusive';
  if(record.status==='cancelled')return 'inconclusive';
  if(['failed','timeout'].includes(record.status)||record.score===false||record.valid===false)return 'fail';
  if(record.status==='completed'&&record.valid===true&&record.score===true)return 'pass';
  return 'inconclusive';
}
function renderCancellationResults(metrics){
  const results=metrics.cancellation_results;
  if(!results)return notice('Separate cancellation results were not recorded.');
  const counts={
    client_cancelled:result=>`${result.cancelled} / ${result.attempted} cancelled after ${result.cancel_after_chunks} chunks`,
    output_limits:result=>`Output cap ${result.output_cap} · stop sequence ${result.stop_sequence}${result.failed_requests?` · ${counted(result.failed_requests,'request')} failed`:''}`,
    followup:result=>`${result.completed} / ${result.attempted} follow-ups completed`,
    server_stopped:result=>`${result.verified} / ${result.attempted} native aborts verified`,
    answer:result=>`${result.replies_received} / ${result.replies_attempted} replies received · ${result.copy_correct} / ${result.copy_scored} answers correct`,
  };
  const sections=Object.entries(counts);
  if(!sections.every(([key])=>results[key])||results.answer.grading_version!==2||!results.answer.label)return notice('Rerun Limits and cancellation to record all five cancellation verdicts with follow-up answer grading.');
  return sections.map(([key,format])=>{
    const result=results[key],answer=key==='answer';
    return `<section class="check-detail-head" aria-label="${escape(result.title)}"><div class="check-detail-heading${answer?' cancellation-followup-heading':''}"><h3>${escape(result.title)}</h3>${badge(result.status,answer?result.label:undefined)}</div><p>${escape(result.summary)}</p><p class="hint">${escape(format(result))}</p></section>`;
  }).join('');
}
function renderJudgement(judgement) {
  if(!judgement)return '';
  const votes=judgement.votes || [],yes=votes.filter(vote=>vote.verdict===true).length,no=votes.filter(vote=>vote.verdict===false).length;
  const incomplete=!votes.length||votes.some(vote=>vote.status!=='completed'||typeof vote.verdict!=='boolean');
  const explanation=incomplete?'Incomplete panel · answer unscored':yes===no?'Tie · answer unscored':`${yes} accept · ${no} reject`;
  return `<section class="judge-evidence"><h3>AI evaluation ${badge(judgement.status)}</h3><p class="hint">${explanation}${yes&&no?' · Disagreement among judges':''}</p>${votes.map(vote=>`<article class="judge-vote"><div class="statline"><strong>${escape(vote.judge)}</strong>${vote.verdict===true?badge('pass','Accept'):vote.verdict===false?badge('fail','Reject'):badge('inconclusive','No verdict')}</div><p class="hint">${escape(vote.model)}${vote.observed_model&&vote.observed_model!==vote.model?` · observed ${escape(vote.observed_model)}`:''} · ${escape(vote.url)}</p>${vote.error_category?`<p class="hint">Evaluation error: ${escape(vote.error_category)}${vote.http_status!=null?` · HTTP ${escape(vote.http_status)}`:''}</p>`:''}${vote.reason?`<p class="judge-reason">${escape(vote.reason)}</p>`:'<p class="hint">Reason not retained or unavailable.</p>'}</article>`).join('')}</section>`;
}
function renderToolEvaluation(record) {
  const evaluation=record.tool_evaluation;if(!evaluation)return '';
  const components=[['protocol','Response protocol'],['content','Assistant text'],...(evaluation.choice?[['choice','Tool choice'],['arguments','Argument schemas'],['task','Task expectations']]:[['calls','Tool calls']])];
  return `<section class="tool-evaluation"><h3>Tool response checks</h3>${evaluation.support?`<p class="hint">Support: ${escape(evaluation.support)}</p>`:''}${components.map(([key,label])=>{
    const result=evaluation[key];if(!result)return '';
    return `<div class="statline"><strong>${label}</strong>${badge(result.status,result.status==='not_checked'?'Not checked':undefined)}</div><p class="hint">${escape(result.message || '')}</p>`;
  }).join('')}${record.tool_conversation?`<h3>Tool-result conversation</h3><pre>${escape(JSON.stringify(record.tool_conversation,null,2))}</pre>`:''}</section>`;
}
function conditionStatus(summary,{live=false,failed=0,started=0,completed=0,passed=0,verdict}={}) {
  const aliases={pass:'passed',fail:'failed',blocked:'inconclusive',timeout:'timed_out',completed:'inconclusive',finished:'inconclusive'};
  let status=summary?.aggregate_status;
  if(!status&&conditionStatusNames[summary?.status])status=summary.status;
  if(!status){
    if(live&&(summary?.running>0||summary?.status==='running'))status='running';
    else if(live&&summary?.status==='waiting')status='waiting';
    else if(verdict)status=aliases[verdict] || verdict;
    else if(failed)status='failed';
    else if(summary?.reason)status=started?'stopped':'skipped';
    else if(completed&&passed===completed)status='passed';
    else status=live&&!started?'waiting':'inconclusive';
  }
  if(!live&&[RUN.RUNNING,'waiting'].includes(status))status=source.detail?.state==='cancelled'?'cancelled':'inconclusive';
  return aliases[status] || status;
}
function conditionLimits(view) {
  const p=view.condition.parameters || {},config=source.detail?.config || reportConfig(source.detail?.report || {});
  const timeout=p.request_timeout_seconds ?? view.summary.request_timeout_seconds;
  const duration=p.duration_seconds ?? p.window_seconds ?? view.summary.duration_seconds;
  return [timeout!=null?`Request timeout: ${elapsed(timeout)}`:'Request timeout: not recorded',duration!=null?`Send new requests for: ${elapsed(duration)}`:'',config.max_duration_seconds!=null?`Maximum duration: ${config.checks?.includes('knee')?kneeTimeLimit(config.max_duration_seconds):elapsed(config.max_duration_seconds)}`:''].filter(Boolean).join(' · ');
}
function conditionInfo(record,report=source.detail?.report,includeLive=true) {
  const scenario=record.scenario || record.condition_id || 'requests',workload={...record.workload};
  const id=record.condition_id || fallbackConditionId(scenario);
  const summaries=[...(includeLive?source.detail?.live_conditions || []:[]),...Object.entries(report?.observations?.targets || {}).flatMap(([target,obs])=>(obs.conditions || []).map(row=>({...row,target})))];
  const summary=scenario==='performance_evidence_probe'?probeCondition(record,report):record.condition_summary || summaries.find(row=>(record.target==null||row.target===record.target)&&row.condition?.id===id);
  const loadPoint=record.load_point||loadPointIdentity(id);
  const check=record.check_ids?.[0] || (loadPoint?'load':fallbackCheck(scenario));
  return {check,...summary?.condition,id,label:(loadPoint&&/\.(baseline|probe)(?:\.|$)/.test(scenario)?phaseName(scenario,workload):loadPoint?loadPointLabel(loadPoint):prefillScenarioName(id) || summary?.condition?.label || phaseName(scenario,workload)),purpose:summary?.condition?.purpose || phasePurposes[check],parameters:summary?.condition?.parameters || {},summary};
}
function testLabel(record,report){return conditionInfo(record,report).label;}
function scenarioLabel(record,report) {
  const label=testLabel(record,report),scenario=String(record.scenario || '');let detail='';
  const mixed=/^mixed_(short|heavy)_/.exec(scenario),turn=/_turn(\d+)$/.exec(scenario),prompt=/^consistency_.+_p(\d+)$/.exec(scenario);
  if(scenario==='knee'&&record.workload?.concurrency)detail=counted(record.workload.concurrency,'concurrent request');
  else if(mixed)detail=mixed[1]==='short'?'short request':'heavy partner';
  else if(turn&&/^(session|tools)_/.test(scenario))detail=`turn ${Number(turn[1])+1}`;
  else if(prompt)detail=`prompt ${Number(prompt[1])+1}`;
  return detail?`${label} · ${detail}`:label;
}
function requestIdentity(record,records=source.detail?.live_requests || source.detail?.report?.requests || [],condition=conditionInfo(record),positions=requestPositions(records)) {
  // Full request details and their compact rows are separate objects.
  const position=positions.get(record) || positions.get(records.find(row=>record.id&&row.id===record.id)) || {index:1,total:1};
  return `Request ${position.index} of ${condition.summary?.planned ?? position.total}`;
}
function requestTiming(record) {return record.elapsed_ms==null?(inProgress(requestStatus(record))?'Timing pending':'No timing recorded'):ms(record.elapsed_ms);}
function requestLabel(record,records,condition=conditionInfo(record),positions) {return `${condition.label}. ${requestIdentity(record,records,condition,positions)} · ${statusLabels[requestStatus(record)] || record.status} · ${requestTiming(record)}${hasResponseWarning(record)?` · ${responseWarningText(record)}`:''}`;}
function requestIdentityContent(record,records,condition,historical=false) {
  const workload=record.workload;
  let identity='';
  if(workload?.user_id){
    const {conversation_sequence:conversation,turn_id:turn}=workload;
    identity=`${escape(workload.user_id)} · ${number(workload.population)} users · `;
    if(Number.isInteger(conversation)&&conversation>0&&Number.isInteger(turn)&&turn>=0){
      identity+=`Conversation ${number(conversation)} · Turn ${number(turn+1)} · `;
    }
  }
  return `${identity}${historical?'':`${escape(requestIdentity(record,records,condition))} · `}<span class="mono">${escape(record.id || (inProgress(requestStatus(record))?'Request ID pending':'Request ID not recorded'))}</span> · ${escape(statusLabels[requestStatus(record)] || record.status)} · ${requestTiming(record)}`;
}
function renderRequestContext(record,records,report,historical=false) {
  const condition=conditionInfo(record,report,!historical),p=condition.parameters,value=v=>Array.isArray(v)?v.map(n=>number(n)).join('–'):v==null?'Not recorded':number(v),chars=record.input_chars>0?record.input_chars:(p.input_chars ?? record.input_chars),tokens=record.requested_input_tokens ?? record.workload?.requested_input_tokens ?? (typeof chars==='number'?Math.ceil(chars/4):p.input_tokens_approx),cap=record.requested_max_tokens || p.output_tokens,images=(record.evaluation?.messages || []).flatMap(message=>Array.isArray(message.content)?message.content:[]).filter(part=>part.type==='image_url').length;
  return `<p class="request-identity">${requestIdentityContent(record,records,condition,historical)}</p>${renderProbeReason(record)}<section class="request-sent"><h3>What was sent</h3><dl class="metrics-grid">${images?metric('Prompt size',`${number(record.input_chars)} characters · ${number(images)} ${images===1?'image':'images'}`,'Characters count text only. Image tokens are not estimated.'):metric('Prompt size',`${value(chars)} characters · ~${value(tokens)} tokens`,'Approximate tokens; not server-reported usage')}${metric('Output cap',`${value(cap)} tokens`)}${metric('Concurrency',p.concurrency==null?'Not recorded':`${value(p.concurrency)} at once`)}${metric('Same prompt',(condition.summary?.planned===1||(condition.summary?.planned==null&&condition.summary?.started===1))?'Single request':p.same_prompt===true?'Yes · repeated across this test':p.same_prompt===false?(p.repetitions_per_prompt?`Different prompts · each repeated ${value(p.repetitions_per_prompt)} times`:'No · inputs vary across this test'):'Not recorded in this legacy report')}</dl>${record.evaluation?.messages?.some(message=>Array.isArray(message.content)||typeof message.content==='string'&&message.content.trim())?'<p><button type="button" class="text-button" data-action="request-input">View input messages</button></p>':''}</section><p class="hint request-internal"><small>Internal ID: <span class="mono">${escape(record.scenario || '')}${record.fixture_id?` · ${escape(record.fixture_id)}`:''}</span></small></p>`;
}
function renderPhases(events) {
  const phases=[];
  for(const e of events){
    if(e.event==='scenario_started')phases.push({key:`${e.target}:${e.scenario}`,title:e.scenario,target:e.target,record:e,start:e.elapsed_seconds,end:null});
    if(e.event==='scenario_finished'){
      const phase=phases.findLast(p=>p.key===`${e.target}:${e.scenario}`&&p.end===null);
      if(phase)phase.end=e.elapsed_seconds;
      else phases.push({key:`${e.target}:${e.scenario}`,title:e.scenario,target:e.target,record:e,start:null,end:e.elapsed_seconds});
    }
  }
  // Back-to-back repeats of one phase (e.g. many sustained-load rounds) read as one line with a round count.
  const groups=[];
  for(const p of phases){
    const last=groups.at(-1);
    if(last&&last.key===p.key&&last.end!==null&&last.start!==null&&p.start!==null){last.rounds++;last.end=p.end;last.busy+=p.end===null?0:p.end-p.start;last.running=p.end===null;continue;}
    groups.push({...p,rounds:1,busy:p.end===null||p.start===null?0:p.end-p.start,running:p.end===null});
  }
  for(const phase of groups)phase.running=phase.running&&displayStatus('running')==='running';
  const row=p=>`<li data-live-key="${escape(JSON.stringify([p.key,p.start]))}" class="${p.running?'running':'finished'}" title="${escape(conditionInfo(p.record).purpose)}"><span class="phase-mark">${p.running?'·':'✓'}</span><div><strong>${escape(scenarioLabel(p.record))}</strong><small>${escape(p.target)}${p.rounds>1?` · ${number(p.rounds)} rounds`:''}</small></div><span class="mono">${p.start===null?'Start unavailable':p.running?'Running':elapsed(p.rounds>1?p.end-p.start:p.end-p.start)}</span></li>`;
  const visible=groups.slice(-6),earlier=groups.slice(0,-6);
  return `<section class="phase-timeline"><h2>Phases</h2>${groups.length?`${earlier.length?`<details class="phase-earlier"><summary>${number(earlier.length)} earlier ${earlier.length===1?'phase':'phases'}</summary><ol>${earlier.map(row).join('')}</ol></details>`:''}<ol>${visible.map(row).join('')}</ol>`:'<p class="hint">Waiting for scenario events.</p>'}</section>`;
}
function renderScaleDownResults(check,report) {
  const evidence=report.observations?.targets?.[check.target]?.scale_down||{},records=new Map((report.requests||[]).map(record=>[record.id,record])),links=ids=>(ids||[]).map(id=>records.has(id)?`<button type="button" class="text-button" data-request="${escape(id)}">${escape(id)}</button>`:`${escape(id)} (no client record)`).join(' ');
  const rows=Object.entries(scaleDownLabels).map(([key,label])=>{const result=check.metrics?.results?.[key]||{},summary=result.status==='pass'?(result.summary||'No result recorded.'):(result.limitations||[]).reduce((text,value)=>text.split(value).join(' '),result.summary||'No result recorded.').replace(/\s+/g,' ').trim();return `<section class="check-detail-head"><div class="check-detail-heading"><h3>${label}</h3>${badge(result.status||'inconclusive')}</div>${summary?`<p>${escape(summary)}</p>`:''}${result.status!=='pass'&&result.limitations?.length?`<p class="hint">${result.status==='inconclusive'?'Not established:':'Also unverified:'}</p><ul>${result.limitations.map(value=>`<li>${escape(value)}</li>`).join('')}</ul>`:''}<p>${links(result.request_ids)}</p>${result.evidence_ids?.length?`<p class="hint">Evidence IDs: ${escape(result.evidence_ids.join(', '))}</p>`:''}</section>`;}).join('');
  const marker=evidence.marker,seen=new Set(),offset=value=>value!=null?ms(value):'unknown';
  const snapshots=(evidence.snapshots||[]).map(snapshot=>{const source=snapshot.export||{},events=(source.events||[]).filter(event=>{const key=JSON.stringify([source.source,source.clock_id,event]);if(seen.has(key))return false;seen.add(key);return true;});return `<section><h4>${escape(source.source)} · clock ${escape(source.clock_id)}</h4><p class="hint">Collected at runner offsets ${escape(snapshot.collected_start_ms)}–${escape(snapshot.collected_end_ms)} ms · mapped capture ${escape(snapshot.capture_start_ms??'unknown')}–${escape(snapshot.capture_end_ms??'unknown')} ms · source capture ${escape(source.captured_at??'unknown')} · uncertainty ${escape(source.clock_uncertainty_ms??'unknown')} ms</p><ul>${events.map(event=>`<li>${escape(event.event_id)} · ${escape(human(event.kind))} · sequence ${escape(event.sequence)} · source time ${offset(event.time_ms)} · replica ${escape(event.replica_id)}${event.request_id?` · ${links([event.request_id])} · attempt ${escape(event.attempt_id)} · ${escape(event.outcome||'')}`:''}</li>`).join('')}</ul><details><summary>Inventory and coverage</summary><pre>${escape(JSON.stringify({inventories:source.inventories,coverage:source.coverage},null,2))}</pre></details></section>`;}).join('');
  const timings=(report.requests||[]).filter(record=>record.target===check.target&&record.check_ids?.includes('scale_down')).map(record=>`<tr><td>${links([record.id])}</td><td>${escape(record.status)} · ${escape(record.finish_reason||'no finish reason')}</td><td>${ms(record.dispatch_ms)}</td><td>${ms(evidence.answer_started_ms?.[record.id])}</td><td>${ms(record.completed_ms)}</td></tr>`).join('');
  return `<div class="scale-down-results">${rows}<details><summary>Event timeline and request cohorts</summary><p>Operator intent is not backend confirmation. Runner offsets and source clocks are separate; rows do not establish ordering across clocks.</p>${marker?`<p>Marker ${escape(marker.event_id)} · ${escape(marker.source)} · intended replica ${escape(marker.replica_id||'unspecified')} · operator time ${escape(marker.operator_at||'not supplied')} · runner receipt ${offset(evidence.marker_received_ms)} · accepted ${offset(evidence.marker_accepted_ms)}</p>`:'<p>No accepted operator marker recorded.</p>'}<p>Runner offsets: armed ${offset(evidence.armed_ms)}; post window ${offset(evidence.post_started_ms)}–${offset(evidence.post_ended_ms)}.</p>${[['baseline_request_ids','Baseline'],['long_request_ids','Active answer cohort'],['followup_request_ids','Follow-up traffic']].map(([key,label])=>`<p>${label}: ${links(evidence[key])}</p>`).join('')}${timings?`<div class="request-table-scroll"><table><thead><tr><th>Request</th><th>Outcome</th><th>Dispatch offset</th><th>First answer offset</th><th>Completion offset</th></tr></thead><tbody>${timings}</tbody></table></div>`:''}${snapshots}<p>${escape((evidence.limitations||[]).join('; '))}</p></details></div>`;
}
function renderLoadTestResults(metrics,{plans=[],target=""}={}) {
  const reported=(n,digits=1)=>n==null?'not reported':number(n,digits),distribution=row=>row?.median==null?'not reported':`${reported(row.median)} (${reported(row.min)}–${reported(row.max)})`;
  const table=(head,rows,label)=>`<div class="metric-table load-results-table" tabindex="0" role="region" aria-label="${escape(label)}"><table><thead><tr>${head.map(text=>`<th scope="col">${escape(text)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
  function comparison({id,interference}) {
    const reverse=interference.mode==='short_during_long';
    const measured=interference.baseline?.matched_count!=null&&interference.probe?.matched_count!=null;
    const headings=['Matched windows','Matched short answers',...(reverse?['First-answer median']:[]),'Completion median','Longest stream pause'];
    const rows=['baseline','probe'].map(phase=>{
      const row=interference[phase]||{};
      const label=phase==='baseline'?'Short answers alone':reverse?'During a long answer':'With a long request';
      return `<tr><th scope="row">${label}</th><td>${row.matched_count==null?'unknown':number(row.matched_count)}</td>${reverse?`<td>${ms(row.first_answer_median_ms)}</td>`:''}<td>${ms(row.completion_median_ms)}</td><td>${ms(row.longest_stream_pause_ms)}</td></tr>`;
    });
    const firstAnswer=interference.first_answer_slowdown==null?'unknown':`${number(interference.first_answer_slowdown,2)}×`;
    const details=measured?
      `<p>${reverse?`First-answer slowdown: ${firstAnswer} · `:''}Completion slowdown: ${escape(interference.slowdown_text)} · limit: ${escape(interference.slowdown_limit_text)} · extra pause: ${ms(interference.extra_pause_ms)} · ${number(interference.matched_measurement_windows?.length)} matched measurement windows · ${number(interference.actual_overlap_request_ids?.length)} actual overlapping requests · trigger ${interference.triggered?'exercised':'not exercised'}.</p>
      <p class="hint">${escape(interference.comparison_metric||'')} · ${escape(interference.timing_quality?.status||'Timing evidence not reported')}</p>`:
      '<p>Comparison unavailable. Matching requires both baseline and probe windows.</p>';
    return `<section class="load-comparison" data-live-key="comparison:${escape(id)}"><h5>Short-only vs long-request comparison</h5>${table(headings,rows,'Interference comparison')}${details}</section>`;
  }
  const article=point=>`<article class="check-observations load-test-point" data-load-point="${escape(point.id)}" data-live-key="point:${escape(point.id)}"><div class="check-detail-heading"><h4>${escape(loadPointResultLabel(point))}</h4>${badge(point.status||'running')}</div><p>${escape(point.reason||'Measurements pending')}</p><p class="hint">${point.windows===2?'Baseline and probe sending windows':'Sending window'}: ${reported(point.delivered_window_seconds)} seconds delivered · ${reported(point.configured_window_seconds)} seconds configured per window · finish: ${reported(point.drain_seconds)} seconds · timing starts at ${escape(point.timing_clock||'not reported')}${point.cut_short?' · Stopped early':''}.</p>
  ${table(['Result group','Requested / scheduled / dispatched','Local not-sent / late / not offered','Completed / valid / required','Failures / timeouts / cancellations','Correct / scored / unknown','Client concurrency mean / peak / server-evidenced','Requested / observed request share','Status / reason'],(point.groups||[]).map(group=>`<tr data-live-key="group:${escape(group.id)}"><th scope="row">${escape(loadShapeLabel(group.shape))}</th><td>${group.requested==null?'Unknown':number(group.requested)} / ${number(group.scheduled)} / ${number(group.dispatched)}</td><td>${number(group.local_drops)} / ${number(group.late_arrivals)} / ${number(group.not_offered)}<small>${number(group.not_sent)} total not sent${group.not_dispatched?` (${number(group.not_dispatched)} local preparation failed)`:''}; excluded from endpoint errors</small></td><td>${number(group.completed)} / ${number(group.valid)} / ${number(group.required)}</td><td>${number(group.failed)} / ${number(group.timed_out)} / ${number(group.cancelled)}<small>${group.not_dispatched?`${number(group.not_dispatched)} not sent (local preparation failed); `:''}${reported(group.error_percent)}% errors; ${escape(group.error_denominator_description||'')}</small></td><td>${number(group.correct)} / ${number(group.scored)} / ${number(group.unscored)}<small>${reported(group.correct_percent)}% correct</small></td><td>${reported(group.client_mean_inflight)} / ${reported(group.client_peak_inflight)} / ${reported(group.server_evidenced_concurrency)}</td><td>${reported(group.requested_share_percent)}% / ${reported(group.observed_request_share_percent)}%</td><td>${badge(group.status||'running')}<small>${escape(group.reason||'Measurements pending')}</small></td></tr>`),'Load test result groups')}
  ${table(['Request type','First answer p50 / p95','Completion p50 / p95','Longest streamed pause','Generation tokens/sec median (min–max)','Dispatch delay median (min–max)','Timing evidence'],(point.groups||[]).map(group=>`<tr data-live-key="timing:${escape(group.id)}"><th scope="row">${escape(loadShapeLabel(group.shape))}</th><td>${ms(group.first_answer_p50_ms)} / ${ms(group.first_answer_p95_ms)}</td><td>${ms(group.completion_p50_ms)} / ${ms(group.completion_p95_ms)}</td><td>${ms(group.longest_stream_pause_ms)}</td><td>${distribution(group.generation_tokens_per_second)}<small>${escape(group.lengths?.generation_speed_method||'Client-observed estimate after first output')}</small></td><td>${distribution(group.dispatch_delay_ms)}${group.dispatch_delay_ms?.median==null?'':' ms'}</td><td>${escape(group.timing_clock||'not reported')}<small>${escape(group.timing_quality?.status||'not reported')} · ${number(group.timing_violations?.length)} attributed timing violations · ${number(group.unattributed_timing_violations?.length)} unattributed · ${escape((group.missing_timing||[]).join(', '))}</small></td></tr>`),'Response timing and generation speed')}
  ${(point.groups||[]).some(group=>group.cache_warmup)?`<div class="hint">Saved-prompt cache warm-up ${infoHelp(`load-cache-${point.id}`,'Saved-prompt cache warm-up',(point.groups.find(group=>group.cache_warmup)?.cache_warmup.method)||'')}</div>${table(['Request type','Early half of sends · first answer p50 / p95','Later half of sends · first answer p50 / p95','Cached input share · early / later / all'],(point.groups||[]).filter(group=>group.cache_warmup).map(group=>{const c=group.cache_warmup,share=(n,r,m)=>n==null?'not reported':`${reported(n*100)}%${r<m?' (partial)':''}`,cov=(r,m)=>`${number(r)} / ${number(m)}`,timing=s=>`${ms(s?.first_answer_p50_ms)} / ${ms(s?.first_answer_p95_ms)}<small>${number(s?.requests)} valid responses</small>`;return `<tr data-live-key="cache:${escape(group.id)}"><th scope="row">${escape(loadShapeLabel(group.shape))}</th><td>${timing(c.early)}</td><td>${timing(c.later)}</td><td>${share(c.early?.cached_input_share,c.early?.cache_reported,c.early?.requests)} / ${share(c.later?.cached_input_share,c.later?.cache_reported,c.later?.requests)} / ${share(c.cached_input_share,c.cache_reported,c.valid)}<small>Responses reporting cached tokens: early ${cov(c.early?.cache_reported,c.early?.requests)} · later ${cov(c.later?.cache_reported,c.later?.requests)} · all ${cov(c.cache_reported,c.valid)}</small></td></tr>`;}),'Saved-prompt cache warm-up')}`:''}
  ${table(['Request type','Actual input median (min–max) / target','Actual output median (min–max) / cap','Unknown input / output lengths','Required length coverage','Completed requests/second','Aggregate output tokens/second','Correct work meeting limits','Throughput window'],(point.groups||[]).map(group=>{const lengths=group.lengths||{},coverage=group.coverage;return `<tr data-live-key="throughput:${escape(group.id)}"><th scope="row">${escape(loadShapeLabel(group.shape))}</th><td>${distribution(lengths.input_tokens)} / ${reported(lengths.input_target)}<small>${escape(lengths.input_method||'')} · shortfall tokens: ${escape((lengths.input_shortfall_tokens||[]).slice(0,6).map(n=>n==null?'unknown':number(n)).join(', ')||'not reported')}${lengths.input_shortfall_tokens?.length>6?' …':''}</small></td><td>${distribution(lengths.output_tokens)} / ${reported(lengths.output_cap)}<small>${escape(lengths.output_method||'')}</small></td><td>${number(lengths.unknown_input_count)} / ${number(lengths.unknown_output_count)}</td><td>${loadOutputCoverage(coverage)}${group.case_coverage?`<small>${escape(JSON.stringify(group.case_coverage))}</small>`:''}</td><td>${reported(group.completed_requests_per_second,2)}</td><td>${reported(group.aggregate_output_tokens_per_second,2)}</td><td>${number(group.correct_work_meeting_limits)} · ${reported(group.correct_work_per_second,2)}/s</td><td>${reported(group.throughput_window_seconds)} s observation / ${reported(group.sending_window_seconds)} s sending<small>${number(group.completed_during_finish)} completions after sending stops; ${number(group.completed_in_sending_window)} during sending. ${escape(group.throughput_description||'')}</small></td></tr>`;}),'Token coverage and throughput')}
  ${(point.groups||[]).map(renderLoadGroupQualification).join('')}
  ${point.observed_mix&&Object.keys(point.observed_mix).length?table(['Requested vs observed mix','Requested share','Dispatched','Observed share'],Object.entries(point.observed_mix).map(([shape,mix])=>`<tr data-live-key="mix:${escape(shape)}"><th scope="row">${escape(loadShapeLabel(shape))}</th><td>${reported(mix.requested_percent)}%</td><td>${number(mix.dispatched)}</td><td>${reported(mix.observed_percent)}%</td></tr>`),'Requested vs observed request mix'):''}
  ${point.interference?comparison(point):''}
  ${point.burst_delivery?.length?`<section data-live-key="bursts:${escape(point.id)}"><h5>Burst delivery and degradation</h5>${table(['Burst','Scheduled / dispatched / not sent','Dispatch spread','Completion p50'],point.burst_delivery.map(row=>`<tr><th scope="row">${number(row.index)}</th><td>${number(row.scheduled)} / ${number(row.dispatched)} / ${number(row.not_sent)}</td><td>${ms(row.spread_ms)}</td><td>${ms(row.completion_p50_ms)}</td></tr>`),'Burst delivery')}${table(['Traffic origin','Dispatched','Completion p50','Failures'],Object.entries(point.response_by_origin||{}).map(([origin,row])=>`<tr><th scope="row">${escape(origin)}</th><td>${number(row.dispatched)}</td><td>${ms(row.completion_p50_ms)}</td><td>${number(row.failed)}</td></tr>`),'Arrival and burst response degradation')}</section>`:''}
  <details data-live-key="evidence:${escape(point.id)}"><summary>All result-group measurements and evidence IDs</summary><pre>${escape(JSON.stringify({...point,offers:undefined},null,2))}</pre></details></article>`;
  const groups=new Map();
  function group(type) {
    if(!groups.has(type))groups.set(type,{points:[]});
    return groups.get(type);
  }
  for(const plan of plans)group(plan.id).plan=plan;
  for(const point of metrics.points||[])group(point.type).points.push(point);
  for(const entry of metrics.workloads||[])group(entry.id).entry=entry;

  const keyResult=(line,help='')=>`<div class="highest-accepted">${escape(line.label)}: ${line.items.map(item=>`${item.name?escape(item.name)+' ':''}<strong>${escape(item.value_text)}</strong>`).join(' · ')}${help}</div>`;
  const workload=([type,{points,plan,entry}])=>{
    const title=entry?.title||loadWorkloadTitle(points[0]||{type,interference_mode:plan?.interference_mode});
    const status=entry?.status||plan?.status;
    const statusBadge=status?badge(status,status==='waiting'?'Waiting':null):'';
    const results=entry?.key_results||[];
    const capacityIndex=results.findIndex(line=>line.label.startsWith('Highest accepted '));
    const qualification=capacityIndex>=0?infoHelp(`load-workload-${encodeURIComponent(target)}-${type}`,'Highest accepted values',"Highest tested, not an absolute capacity limit. 'Unconfirmed': no complete, accepted result established this value; maximum capacity unknown."):'';
    const evidence=entry?`<p>${escape(entry.reason)}</p>${results.map((line,index)=>keyResult(line,index===capacityIndex?qualification:'')).join('')}`:
      plan?.status==='running'?'<p>Measurements pending</p>':'';
    return `<section class="load-workload" data-load-workload="${escape(type)}" data-live-key="workload:${escape(type)}"><div class="load-workload-head"><div class="check-detail-heading"><h3>${escape(title)}</h3>${statusBadge}</div>${evidence}</div>${points.map(article).join('')}</section>`;
  };
  return `<div class="load-test-results">${metrics.workload_source?`<p class="hint">Workload source: ${escape(metrics.workload_source)}. ${escape(metrics.context_note||'')}</p>`:''}${[...groups].map(workload).join('')}<p class="hint">p95 is a descriptive metric. Acceptance limits apply per response. Local not-sent offers and cancellations are separate from endpoint failures. Completions after sending stops are included in both the completion count and the observation window used for throughput. Missing measurements stay unknown.</p></div>`;
}
function renderGatewayAccessResults(value) {
  return `<section class="gateway-access-results"><h3>Declared access cases</h3><div class="metric-table"><table><thead><tr><th>Case / identity</th><th>Expected</th><th>Observed</th><th>HTTP</th><th>Outcome</th></tr></thead><tbody>${(value.cases||[]).map(row=>`<tr><td>${escape(row.name)}<small>${escape(row.identity)}</small></td><td>${escape(row.expected)}</td><td>${escape(row.observed)}</td><td>${escape(row.http_status??'—')}</td><td>${badge(row.status)}<small>${escape(human(row.reason))}</small></td></tr>`).join('')}</tbody></table></div><p class="hint">${escape(value.qualification)}</p></section>`;
}
function renderMultiUserScenarioResults(window) {
  const links=ids=>(ids||[]).map(id=>`<button type="button" class="text-button" data-request="${escape(id)}">${escape(id)}</button>`).join(' ');
  let markup='';
  if(window.offer_accounting){
    const counts=window.offer_accounting,bursts=window.burst_offer_accounting;
    const burstSummary=bursts?`<p>Burst offers: ${Object.entries(bursts).map(([key,value])=>escape(human(key))+': '+number(value)).join(' · ')}.</p>`:'';
    markup+=`<h5>Scheduled and achieved traffic</h5><p>${Object.entries(counts).map(([key,value])=>escape(human(key))+': '+number(value)).join(' · ')}. Peak in flight: ${number(window.peak_in_flight)}.</p>${burstSummary}<p class="hint">Planned = offered + not offered. Offered = dispatched + local drops + late drops + unissued. Local admission is not server queue time.</p><div class="metric-table" tabindex="0" role="region" aria-label="User offer accounting"><table><thead><tr><th>User / cohort</th><th>Scheduled / observed activation</th><th>Offer accounting</th></tr></thead><tbody>${(window.users||[]).map(user=>`<tr><th>${escape(user.user_id)} / ${escape(user.cohort)}</th><td>${ms(user.scheduled_activation_ms)} / ${ms(user.activated_ms)}</td><td>${Object.entries(user.offer_accounting||{}).map(([key,value])=>escape(human(key))+': '+number(value)).join(' · ')}</td></tr>`).join('')}</tbody></table></div>`;
  }
  if(window.recovery){
    markup+=`<h5>Matched per-user recovery ${badge(window.recovery.status)}</h5><div class="metric-table" tabindex="0" role="region" aria-label="Per-user recovery"><table><thead><tr><th>User / qualification</th><th>Matched samples / slowdown</th><th>Control → lighter completion</th><th>Actual work / requests</th></tr></thead><tbody>${window.recovery.users.map(user=>`<tr><th>${escape(user.user_id)} ${badge(user.status)}<small>${escape(user.reasons.join(' '))}</small></th><td>${number(user.matched_samples)} / ${user.slowdown==null?'Unknown':number(user.slowdown,2)+'×'}</td><td>${ms(user.phases.control.completion_ms)} → ${ms(user.phases.lighter.completion_ms)}</td><td><details><summary>Work and request evidence</summary><pre>${escape(JSON.stringify(user.phases,null,2))}</pre><p>Control: ${links(user.control_request_ids)}</p><p>Sustained: ${links(user.sustained_request_ids)}</p><p>Lighter: ${links(user.lighter_request_ids)}</p></details></td></tr>`).join('')}</tbody></table></div>`;
  }
  if(window.interference){
    const evidence=window.interference;
    markup+=`<h5>Matched noisy-neighbor comparison ${badge(evidence.status)}</h5><p>${escape(evidence.trigger)} · ${escape(loadShapeLabel(evidence.heavy_profile))} · heavy users: ${escape(evidence.heavy_user_ids?.join(', ')||'None')}. ${escape(evidence.reasons?.join(' ')||'')}</p><div class="metric-table" tabindex="0" role="region" aria-label="Matched short-user interference"><table><thead><tr><th>Short user / qualification</th><th>Matched samples / slowdown</th><th>First answer / completion / stream gap change</th><th>Actual input / output medians (control → probe)</th><th>Output change / request evidence</th></tr></thead><tbody>${(evidence.users||[]).map(user=>`<tr><th scope="row">${escape(user.user_id)} ${badge(user.status)}<small>${escape(user.reasons?.join(' ')||'Qualified comparison')}</small></th><td>${number(user.matched_samples)} / ${user.slowdown==null?'Unknown':number(user.slowdown,2)+'×'}</td><td>${ms(user.first_answer_change_ms)} / ${ms(user.completion_change_ms)} / ${ms(user.stream_gap_change_ms)}</td><td>${number(user.control_input_median_tokens)} → ${number(user.probe_input_median_tokens)} / ${number(user.control_output_median_tokens)} → ${number(user.probe_output_median_tokens)}<br>Heavy input / output medians: ${number(user.heavy_input_median_tokens)} / ${number(user.heavy_output_median_tokens)} tokens</td><td>${number(user.output_tokens_change)} tokens<details><summary>Matched requests</summary><p>Control: ${links(user.control_request_ids)}</p><p>Probe: ${links(user.probe_request_ids)}</p><p>Heavy: ${links(user.heavy_request_ids)}</p></details></td></tr>`).join('')}</tbody></table></div>`;
  }
  if(window.cancellation){
    const evidence=window.cancellation;
    markup+=`<h5>Selected request cancellation · ${escape(evidence.selected_user_id)} ${badge(evidence.status)}</h5>${[['cancellation','Selected request cancellation'],['peer_continuation','Peer continuation'],['followup','Same-user follow-up']].map(([key,label])=>{const item=evidence[key]||{};return `<p><strong>${label}</strong> ${badge(item.status||'inconclusive')} · ${escape(item.reasons?.join(' ')||'')} ${links(item.request_ids)}</p>`;}).join('')}<p class="hint">Backend compute and memory release: unverified. Follow-up success only establishes client-observed service.</p>`;
  }
  return markup;
}
function renderMultiUserResults(summary) {
  const rate=value=>value==null?'Unknown':`${number(value,2)} tok/s`,worst=summary.worst_user;
  return `<section class="check-observations multi-user-results"><h3>Persistent users</h3>${worst?`<p><strong>Worst served user: ${escape(worst.user_id)}</strong> · ${number(worst.population)} users · ${badge(worst.status)} · ${rate(worst.output_tokens_per_second)}</p>${worst.reasons?.length?`<p class="hint">${escape(worst.reasons.join(' '))}</p>`:''}`:''}<p class="hint">${escape(summary.interpretation)}</p>${(summary.windows||[]).map(window=>{
    if(window.phase!=='measurement')return `<details><summary>${number(window.population)} users · warmup</summary><p>${elapsed(window.duration_seconds)} observed; excluded from measurement. ${escape(window.reason||window.drain_reason||'')}</p></details>`;
    return `<section class="check-observations"><h4>${number(window.population)} users · ${escape([window.scenario,window.role,window.trigger,window.heavy_profile].filter(Boolean).join(" · "))} ${badge(window.status)}</h4>${renderMultiUserScenarioResults(window)}<p>Common measurement window: ${elapsed(window.duration_seconds)} actual / ${elapsed(window.planned_duration_seconds)} planned. Drain: ${elapsed(window.drain_seconds)}. ${escape(window.reason||window.drain_reason||'')}</p>${window.fairness?`<p><strong>Observed delivery fairness</strong> ${badge(window.fairness.status)} · median / worst ratio: ${number(window.fairness.ratio)} · limit: ${number(window.fairness.threshold)}. Eligible users: ${escape(window.fairness.eligible_user_ids?.join(', ')||'None')} / ${number(window.fairness.compared_user_ids?.length)} compared.</p><p class="hint">${escape(window.fairness.reasons?.join(' ')||'Comparable work and exposure with qualified overlap.')}</p>`:''}<div class="metric-table" tabindex="0" role="region" aria-label="Individual outcomes at ${number(window.population)} users"><table><caption class="sr-only">Individual outcomes at ${number(window.population)} users</caption><thead><tr><th>User / profile</th><th>Completed / sent</th><th>Errors</th><th>Shared-window output</th><th>First answer p95</th><th>Completion p95</th><th>Coverage / outcome</th><th>Request evidence</th></tr></thead><tbody>${(window.users||[]).map(user=>`<tr><th scope="row">${escape(user.user_id)}<small>${escape(user.profile?.startsWith('conversation:')?'Conversation · '+human(user.profile.slice(13)):loadShapeLabel(user.profile))}</small></th><td>${number(user.outcomes?.completed)} / ${number(user.outcomes?.attempted)}</td><td>${number(user.outcomes?.errors)}</td><td>${rate(user.output_tokens_per_second)}<small>${number(user.known_output_tokens)} known tokens · ${number(user.missing_usage_count)} missing usage</small></td><td>${ms(user.latency?.ready_first_answer_ms?.p95)}</td><td>${ms(user.latency?.ready_completion_ms?.p95)}</td><td>${badge(user.status)}<small>${escape(user.coverage?.status)} · ${number(user.coverage?.valid_samples)} / ${number(user.coverage?.required_samples)} valid samples</small>${user.reasons?.length?`<small>${escape(user.reasons.join(' '))}</small>`:''}${user.pending_wait?`<small>Pending admission wait: ${ms(user.pending_wait.wait_ms)} · ${escape(user.pending_wait.status.replaceAll('_',' '))}</small>`:''}</td><td>${user.request_ids?.length?`<details><summary>${counted(user.request_ids.length,'request')}</summary><div class="actions">${user.request_ids.map((id,index)=>`<button type="button" class="text-button" data-request="${escape(id)}">Request ${index+1}</button>`).join(' ')}</div></details>`:'No request dispatched'}${user.conversations?.length?`<details><summary>${counted(user.conversations.length,'conversation')}</summary>${user.conversations.map(item=>`<p>${escape(item.id)} · ${escape(item.mode)} · ${number(item.turns.length)} / ${number(item.planned_turns)} turns. ${escape(item.stop_reason||'Completed')}</p><div class="actions">${item.turns.map((id,index)=>`<button type="button" class="text-button" data-request="${escape(id)}">Turn ${index+1}</button>`).join(' ')}</div>`).join('')}</details>`:''}<details><summary>Timing and coverage</summary><p>Dispatch-to-completion p95: ${ms(user.latency?.dispatch_completion_ms?.p95)}. Local admission wait p95: ${ms(user.latency?.client_wait_ms?.p95)}.</p><p>Late output: ${number(user.late_output_tokens)} known tokens (${number(user.late_missing_usage_count)} missing usage). Partial output: ${number(user.partial_output_tokens)} known tokens (${number(user.partial_missing_usage_count)} missing usage).</p><pre>${escape(JSON.stringify({criteria:user.criteria,coverage:user.coverage,lengths:user.lengths,finish_reasons:user.finish_reasons},null,2))}</pre></details></td></tr>`).join('')}</tbody></table></div></section>`;
  }).join('')}</section>`;
}
const packErrors=result=>result?.errors>0?` · ${counted(result.errors,'error')}`:'';
function renderPackResults(pack) {
  const cases=pack.cases || [],first=phaseNames.pack_control;
  const repeat=pack.repeat_label || (cases.some(item=>item.stages?.length)?'Load test traffic':phaseNames.pack_loaded);
  const rows=cases.map(item=>{
    const stages=(item.stages || []).map(stage=>`<div>${number(stage.rate_rps,2)} req/s: ${number(stage.correct)} / ${number(stage.scored)} scored${packErrors(stage)} · ${number(stage.valid)} valid<small>${number(stage.offered)} / ${number(stage.planned)} offered · ${number((stage.dropped_local || 0)+(stage.dropped_late || 0))} dropped${!stage.valid||!stage.scored?' · insufficient evidence':''}</small></div>`).join('');
    const loaded=item.loaded,traffic=(item.load_traffic || []).map(label=>`<small>${escape(label)}</small>`).join('');
    const evidence=stages || (loaded?.attempted>0?`<div>${badge(loaded.status || 'inconclusive')}<small>${number(loaded.correct)} / ${number(loaded.scored)} scored${packErrors(loaded)} · ${number(loaded.completed)} valid</small><small>${number(loaded.completed)} / ${number(loaded.attempted)} completed${loaded.completed<loaded.attempted||loaded.scored<loaded.attempted?' · insufficient evidence':''}</small></div>`:'No requests recorded for this pass');
    return `<tr><td>${escape(item.case_id)}</td><td>${badge(item.quiet?.status || 'inconclusive')}<small>${number(item.quiet?.correct)} / ${number(item.quiet?.scored)} scored${packErrors(item.quiet)} · ${number(item.quiet?.valid)} valid</small></td><td>${traffic}${evidence}</td></tr>`;
  }).join('');
  return `<div class="traffic-summary"><h3>Request-pack answers by pass</h3><p class="hint">Missing scored completions are insufficient evidence.</p>${pack.control_status?`<p>${escape(first)} ${badge(pack.control_status)}</p>`:''}</div><div class="metric-table"><table><thead><tr><th>Case</th><th>${escape(first)}</th><th>${escape(repeat)}</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
function reportConfig(report){return report?.manifest?.config || source.detail?.config || {};}
const issueOrder=['fail','blocked','inconclusive'],attentionOrder=[...issueOrder,'not finished'];
// Why the run stopped, in a few words (stop_label in summary_model.py); the full reason stays in Details.
const stopLabels={user:'stopped by you',shutdown:'shut down',cancelled:'run cancelled',duration:'time limit reached',request_budget:'request limit reached',error_threshold:'error limit reached',rate_limit:'rate limit reached',endpoints_unresponsive:'endpoint stopped responding',memory:'memory limit reached'};
const stopReasonKinds={'cancelled by user':'user','server shut down':'shutdown','run cancelled':'cancelled','maximum run duration reached':'duration','maximum request budget reached':'request_budget','error threshold reached':'error_threshold','rate limit threshold reached':'rate_limit'};
function stopLabel(report){return stopLabels[report.observations?.stop_cause?.kind||stopReasonKinds[report.abort_reason]]||'run stopped';}
const stoppedReasonCodes=['unfinished','cancelled','run_stopped','budget_limited','time_limited'];
// Inconclusive only because the run stopped before it finished (unfinished_by_stop in summary_model.py).
function unfinishedByStop(check,report){return Boolean(report.abort_reason)&&check.status==='inconclusive'&&stoppedReasonCodes.includes(check.metrics?.reason_code);}
// [group, check] for every check keeping the run from passing, failed first (_attention in summary_model.py).
function attention(report) {
  const rows=[];
  for(const check of report.checks){
    if(check.id==='baseline')continue;
    if(check.status==='fail')rows.push(['fail',check]);
    else if(check.required!==false&&issueOrder.includes(check.status))rows.push([unfinishedByStop(check,report)?'not finished':check.status,check]);
  }
  return rows.map((row,index)=>({row,index})).sort((a,b)=>attentionOrder.indexOf(a.row[0])-attentionOrder.indexOf(b.row[0])||a.index-b.index).map(item=>item.row);
}
// Checks that ran and need attention (run_issues in summary_model.py).
function runIssues(report){return attention(report).filter(([group])=>group!=='not finished').map(([,check])=>check);}
function issueCounts(rows) {
  const parts=[];
  for(const group of attentionOrder){const count=rows.filter(([g])=>g===group).length,word=group==='fail'?'failed':group;if(count)parts.push(parts.length?`${count} ${word}`:`${count} ${count===1?'check':'checks'} ${word}`);}
  return parts.join(', ');
}
function correctCount(check){const m=check.metrics||{};return m.scored&&Number.isFinite(m.correct)&&m.correct<m.scored?`${m.correct} of ${m.scored} correct`:'';}
function checkName(check){return checkGuide[check.id]?.name || check.title;}
function multiTarget(report){const configured=(reportConfig(report).targets||[]).map(t=>t?.name).filter(Boolean);return (configured.length?configured:[...new Set(report.checks.map(c=>c.target))]).length>1;}
function namedCheck(check,report){return `${multiTarget(report)?`${check.target} · `:''}${checkName(check)}`;}
function countedRows(report){const rows=attention(report);if(!rows.some(([group])=>group!=='not finished'))return null;if(report.abort_reason&&!rows.some(([group])=>group==='fail'))return null;return rows.length>1?rows:null;}
const connectionSummary=summary=>/could not connect|no checks could run/i.test(summary);
// The run-detail headline speaks for the whole run (run_headline in summary_model.py).
function mainFinding(report) {
  if(userStopped(report))return 'Stopped by you';
  if(!activeState(source.detail)&&typeof report.finding?.headline==='string')return report.finding.headline;
  if(report.abort_reason==='run cancelled')return 'Stopped';
  const summary=reportSummary(report);if(connectionSummary(summary))return shortReason(summary).summary;
  const checks=report.checks.filter(c=>c.id!=='baseline');
  if(!checks.length)return 'No checks ran';
  const rows=countedRows(report);if(rows)return issueCounts(rows);
  const only=runIssues(report)[0];
  if(only&&(only.status==='fail'||!report.abort_reason)){
    if(only.status==='fail'){const correct=correctCount(only);return correct?`${namedCheck(only,report)}: ${correct}`:`${namedCheck(only,report)} failed`;}
    return `${namedCheck(only,report)} is ${only.status}`;
  }
  if(report.abort_reason)return 'Run stopped with partial results';
  if(report.baseline?.status==='fail')return 'A material regression was detected';
  if(checks.some(c=>c.required!==false&&c.status==='skipped'&&!unselectedCheck(c,report)))return 'Some selected checks did not run';
  if(checks.length&&checks.every(c=>c.status==='skipped'))return 'No checks ran';
  if((report.baseline?.acceptance?.current||report.overall)==='pass')return 'Selected acceptance checks passed';
  return 'Review the recorded acceptance results';
}
// Names the checks a counted or stopped-run headline is about (headline_detail in summary_model.py).
function headlineDetail(report) {
  if(userStopped(report))return '';
  if(!activeState(source.detail)&&typeof report.finding?.detail==='string')return report.finding.detail;
  if(report.abort_reason==='run cancelled'||connectionSummary(reportSummary(report)))return '';
  const rows=countedRows(report)||(report.abort_reason&&!runIssues(report).some(c=>c.status==='fail')?attention(report):[]);
  return attentionOrder.map(group=>{
    const names=rows.filter(([g])=>g===group).map(([,c])=>{const correct=correctCount(c);return `${namedCheck(c,report)}${correct?` (${correct})`:''}`;});
    const label=group==='fail'?'Failed':group==='not finished'?`Not finished (${stopLabel(report)})`:group[0].toUpperCase()+group.slice(1);
    return names.length?`${label}: ${names.join(', ')}`:'';
  }).filter(Boolean).join(' · ');
}
function unselectedCheck(check,report) {
  if(check.status!=='skipped')return false;
  const configured=reportConfig(report).checks;
  return Array.isArray(configured)?!configured.includes(check.id):/^Not selected(?: for this run)?\.?$/i.test(check.summary || '');
}
function userStopped(report) {
  const detail=source.detail || {};
  return [report?.abort_reason,detail.abort_reason,detail.progress?.abort_reason].some(reason=>typeof reason==='string'&&/^cancel(?:l)?ed by user$/i.test(reason));
}
function bestKnownCounts(report,detail=source.detail) {
  for(const source of [report?.observations?.request_counts,detail?.summary?.request_counts,detail?.progress?.request_counts]){
    const counts=knownCounts(source);if(counts)return counts;
  }
  return null;
}
function countedRequests(report,detail=source.detail) {
  return bestKnownCounts(report,detail)?.budget_counted ?? null;
}
function resultGuidance(report) {
  const checks=report.checks.filter(check=>check.id!=='baseline');
  if(!report.baseline&&report.overall==='pass'&&checks.some(check=>check.status==='pass')&&checks.every(check=>check.status==='pass'||unselectedCheck(check,report)))return 'The recorded checks met their configured limits. Save a baseline to compare your next change. This result applies to the endpoint and traffic tested here.';
  return '';
}
function keyMetric(check,report){if(check.status==='skipped')return report&&unselectedCheck(check,report)?'Not selected':check.summary || 'No result recorded';const m=check.metrics || {},cancel=m.cancellation_results;if(check.id==='gateway_attribution')return `${human(m.state || 'unverified')} · ${number(m.matched_requests || 0)} / ${number(m.observed_requests || 0)} matched`;if(check.id==='load')return counted(m.points?.length||0,'load test');if(check.id==='prefill'&&Array.isArray(m.prefill?.lengths)&&m.prefill.lengths.length)return `${number(m.prefill.lengths.filter(entry=>entry?.conditions?.cold?.state==='measured').length)} / ${number(m.prefill.lengths.length)} lengths measured`;if(check.id==='cancellation'&&cancel?.server_stopped&&cancel.answer?.grading_version===2&&cancel.answer.label)return `Server stopped: ${human(cancel.server_stopped.status)} · Follow-up answer: ${cancel.answer.label}`;if(['context','correctness','json'].includes(check.id)&&m.scored)return `${m.correct} / ${m.scored} correct`;if(check.id==='first_output')return `${ms(m.first_output_p95_ms)} p95 · ${m.attempted || 0} requests`;if(check.id==='generation')return `${ms(m.p95_ms)} p95 · ${m.attempted || 0} requests`;return m.attempted!=null?`${number(m.attempted)} requests · ${check.target}`:check.target;}
function timingFailureReason(record,check,report,violations) {
  if(!violations.has(record.id))return '';
  if(check.status==='pass')return 'Over configured limit';
  const measured=record;
  const config=reportConfig(report),limits=report.manifest?.effective_checks?.[check.id]?.limits||{...config.limits,...config.test_options?.[check.id]?.limits};
  const timings=[['first_token_ms','first_token_ms','TTFT'],['first_output_ms','first_output_ms','first output'],['elapsed_ms','latency_ms','response time'],['max_stream_gap_ms','stream_gap_ms','stream pause']];
  const reasons=timings.filter(([field,limit])=>(check.id!=='first_output'||field==='first_output_ms')&&(check.id!=='generation'||field!=='first_output_ms')&&Number.isFinite(measured[field])&&Number.isFinite(limits[limit])&&measured[field]>limits[limit])
    .map(([field,limit,label])=>`${label} ${number(measured[field]/1000,2)} s > ${number(limits[limit]/1000,2)} s`);
  if(Number.isFinite(record.generation_tokens_per_second)&&Number.isFinite(limits.min_output_tokens_per_second)&&record.generation_tokens_per_second<limits.min_output_tokens_per_second)reasons.push(`generation ${number(record.generation_tokens_per_second,2)} tok/s < ${number(limits.min_output_tokens_per_second,2)} tok/s`);
  return reasons.length?`Too slow: ${reasons.join(' · ')}`:`Timing limit exceeded: ${shortReason(check.summary).summary}`;
}
function inlineAnswerRequests(check,report) {
  if(check.status==='pass'||unselectedCheck(check,report))return [];
  const records=findingRequests(check,report);
  if(check.reasons?.some(reason=>reason.code==='near_limit_recall_missed')){
    const exampleId=check.metrics?.near_limit_miss_example?.request_id;
    return records.filter(record=>record.id===exampleId);
  }
  const violations=checkViolationIds(check,report),rows=records.filter(r=>r.score===false||r.evaluation||r.evaluation_error||['correctness','json','context','tools'].includes(check.id));
  // A failed check lists its failing requests; passing ones appear only when nothing failed per request.
  const failing=rows.filter(r=>isFailingRequest(r,violations));
  return (failing.length?failing:rows).slice(0,3);
}
function responseSavingNote(record,report) {
  const text=record.output||'',calls=record.tool_calls||[],policy=reportConfig(report).retention||'failures';
  // Text without its quoted image data is shorter than the response, but says so itself.
  if(text&&!text.includes('[image data omitted ')&&record.output_chars>[...text].length)return 'Response truncated';
  if(text||calls.length)return '';
  if(['failed','timeout','timed_out'].includes(record.status)&&!(record.output_chars>0)){
    if(serverRejected(record))return errorWithServerMessage(record);
    return `${record.server_message?'No answer received':'No response received'}${record.error?': ':record.server_message?' · ':''}${errorWithServerMessage(record)}`;
  }
  if(policy==='none'&&record.valid===false&&record.output_chars===0)return '';
  if(policy==='none')return 'Response not saved (retention: none)';
  const omitted=report?.manifest?.storage?.response_bodies_omitted;
  if(omitted&&(record.output_chars>0||record.valid||record.tool_evaluation))return 'Response not saved (storage limit)';
  if(omitted&&(record.evaluation?.scorer==='tool'||record.evaluation?.tool_expectation))return 'Response evidence unavailable (storage limit)';
  if(record.output_chars>0||record.answer_chars>0||(policy==='failures'&&record.valid))return `Response not saved (retention: ${policy})`;
  return '';
}
function requestAnswerDifference(record) {
  const evaluation=record.evaluation || {},tool=evaluation.tool_expectation;
  const schema=evaluation.schema ?? evaluation.schema_,rubric=evaluation.rubric;
  const expected=tool?.expected_calls!=null?{...(tool.expected_content?{text:tool.expected_content.value}:{}),tool_calls:tool.expected_calls}:tool?.expected_content?.value ?? (evaluation.expected_provided===false?undefined:evaluation.expected);
  const hasExpected=tool?.expected_calls!=null||tool?.expected_content!=null||evaluation.expected_provided===true||(evaluation.expected_provided!==false&&evaluation.expected!==undefined);
  const requirement=hasExpected?`<strong>Expected:</strong> ${answerExcerpt(expected)}`:schema?`<strong>Schema:</strong> ${answerExcerpt(schema)}`:rubric?`<strong>Rubric:</strong> ${answerExcerpt(rubric)}`:'<strong>Expected:</strong> No fixed answer configured';
  const received=tool?.expected_calls!=null?{...(record.output?{text:record.output}:{}),tool_calls:record.tool_calls||[]}:record.tool_calls?.length&&!record.output?record.tool_calls:record.output;
  const note=responseSavingNote(record,source.detail?.report),hasBody=Boolean(record.output||record.tool_calls?.length);
  const body=toolCallReply(record)?`${TOOL_CALL_REPLY}<small class="tool-call-reply">${record.tool_calls?.length?answerExcerpt(toolCallsText(record.tool_calls)):escape(note||'Tool calls not saved')}</small>${record.output?.trim()?`<small>${answerExcerpt(record.output)}</small>`:''}`:hasBody?answerExcerpt(received)+(note?`<small class="hint">${escape(note)}</small>`:''):`<span class="hint">${escape(note||(record.output===undefined?'Open request for response evidence':record.status==='completed'?'Empty response':'No response recorded'))}</span>`;
  if(record.forbidden_matches?.length)return `<span class="answer-difference"><span><strong>Forbidden text found:</strong> ${escape(forbiddenTexts(record.forbidden_matches))}</span></span>`;
  const exact=storedAnswerDiff(record);
  if(exact&&(hasBody||exact.diff.kind==='empty'))return `<span class="answer-difference"><span><strong>Expected:</strong> <span class="answer-diff-text">${markedAnswer(exact.expected,exact.diff.expected,'Expected',exact.diff,{preview:true})}</span></span><span><strong>Received:</strong> <span class="answer-diff-text">${markedAnswer(exact.output,exact.diff.received,'Received',exact.diff,{preview:true,spans:exact.spans})}</span>${note?`<small class="hint">${escape(note)}</small>`:''}</span>${exact.diff.summary?`<small class="answer-diff-summary">${escape(exact.diff.summary)}</small>`:''}</span>`;
  const scoreSummary=(evaluation.scorer==='choice'&&!toolCallReply(record)||record.recall_diagnostic)&&record.score_message;
  return `<span class="answer-difference"><span>${requirement}${!hasExpected&&(schema||rubric)&&(record.score_message||record.evaluation_error)?`<small>${escape(record.score_message||record.evaluation_error)}</small>`:''}</span><span><strong>Received:</strong> ${body}</span>${scoreSummary?`<small class="answer-diff-summary">${escape(scoreSummary)}</small>`:''}</span>`;
}
function renderLoadAcceptance(targets,sectionPrefix='results') {
  const tested=targets.map((target,index)=>({target,index})).filter(({target})=>target.load_test||target.load_exclusions?.length);
  if(!tested.length)return '';
  return `<section id="${sectionPrefix}-load-acceptance" class="comparison-section load-acceptance"><h3>Tested load acceptance</h3>${tested.map(({target,index})=>{
    const load=target.load_test||{},key=point=>JSON.stringify([point.source||'primary',point.type,point.workload,point.pattern,Boolean(point.bursts)]);
    const previous=new Map((load.baseline_highest_accepted||[]).map(point=>[key(point),point])),current=new Map((load.current_highest_accepted||[]).map(point=>[key(point),point]));
    const scopes=new Map((load.points||[]).map(row=>row.current||row.baseline).filter(point=>point&&['concurrent','constant','poisson'].includes(point.pattern)).map(point=>[key(point),point]));
    for(const point of [...previous.values(),...current.values()])if(!scopes.has(key(point)))scopes.set(key(point),point);
    const highest=(points,id,point)=>points.has(id)?`${number(points.get(id).value,2)}${point.pattern==='concurrent'?'':' requests/second'}`:'Not established';
    const pointStatus=point=>{
      if(!point)return 'Not tested';
      const status=point.not_run?'Not run':point.cut_short?'Cut short':statusLabels[point.status]||human(point.status||'inconclusive');
      const samples=[point.dispatched!=null?`${number(point.dispatched)} dispatched`:null,point.required!=null?`${number(point.required)} required`:null].filter(Boolean);
      const concurrency=[point.server_evidenced_concurrency!=null?`Server concurrency ${number(point.server_evidenced_concurrency,2)}`:null,point.client_mean_inflight!=null?`Client inflight ${number(point.client_mean_inflight,2)}`:null].filter(Boolean);
      return `${escape(status)}${point.valid!=null?` · ${number(point.valid)} valid`:''}${samples.length?`<small>${escape(samples.join(' · '))}</small>`:''}${concurrency.length?`<small>${escape(concurrency.join(' · '))}</small>`:''}`;
    };
    return `<div class="load-acceptance-target"${!load.points?.length?` id="${sectionPrefix}-comparison-load-${index}" tabindex="-1"`:""}><h4>${escape(target.target||target.name||'Target')} ${load.status?badge(load.status):''}</h4>${load.reason?`<p class="hint">${escape(load.reason)}</p>`:''}${[...scopes].map(([id,point])=>`<div class="load-acceptance-highest"><h5>${escape(comparisonLoadLabel({...point,level:null,rate:null}))}</h5><p>Highest accepted ${point.pattern==='concurrent'?'concurrency':'request rate'} (tested) · Baseline: <strong>${highest(previous,id,point)}</strong> · Current: <strong>${highest(current,id,point)}</strong></p></div>`).join('')}${load.points?.length?`<div class="metric-table load-acceptance-table" tabindex="0" role="region" aria-label="${escape(target.target||target.name||'Target')} tested load acceptance"><table><thead><tr><th scope="col">Tested load</th><th scope="col">Baseline</th><th scope="col">Current</th><th scope="col">Change</th><th scope="col">Reason</th></tr></thead><tbody>${load.points.map((row,pointIndex)=>`<tr id="${sectionPrefix}-comparison-load-${index}-${pointIndex}" tabindex="-1"><th scope="row">${escape(comparisonLoadLabel(row.current||row.baseline||{}))}</th><td>${pointStatus(row.baseline)}</td><td>${pointStatus(row.current)}</td><td><strong>${escape(loadAcceptanceChangeLabel(row.acceptance_change,row.status))}</strong></td><td>${escape(row.reason||'')}</td></tr>`).join('')}</tbody></table></div>`:''}${target.load_exclusions?.length?`<div class="load-comparison-exclusions"><h5>Load measurements not compared</h5><ul>${target.load_exclusions.map(row=>`<li><strong>${escape(row.load_point?comparisonLoadLabel(row.load_point):row.scenario||'Tested load')}</strong><span>${escape(row.reason||'')}</span></li>`).join('')}</ul></div>`:''}</div>`;
  }).join('')}</section>`;
}
function renderLogprobResults(value) {
  const records=source.detail?.report?.requests || [],positions=requestPositions(records),byId=new Map(records.map(record=>[record.id,record]));
  const requestName=id=>{const record=byId.get(id);return record?`${testLabel(record)} · ${requestIdentity(record,records,undefined,positions)}`:'Request evidence';};
  const cohorts=[...(value.conditions || []),...(value.cross_conditions || [])];
  return `<section class="tool-evaluation"><h3>Token probability consistency · ${escape(value.status)}</h3><p>${escape(value.interpretation)}</p><p>Tolerance: ${escape(value.tolerance ?? 'diagnostic')} logprob units · ${number(value.repetitions)} rounds · ${number(value.priming_rounds)} priming rounds</p><div class="metric-table"><table><thead><tr><th>Condition</th><th>Coverage</th><th>Maximum difference</th><th>Token divergence / top-k changes</th><th>Outcome</th></tr></thead><tbody>${cohorts.map(c=>`<tr><td>${(c.levels || [c.level]).map(level=>escape(testLabel({scenario:`consistency_c${level}_${c.shape}`}))).join(' vs ')}</td><td>${c.issued_requests ?? '—'} / ${c.planned_requests ?? '—'} requests<small>${number(c.compared_token_pairs)} token pairs</small></td><td>${escape(c.max_absolute_delta ?? 'unknown')}</td><td>${number(c.token_divergences)} / ${number(c.top_k_membership_changes)}</td><td>${escape(c.status)}</td></tr>`).join('')}</tbody></table></div>${cohorts.flatMap(c=>c.examples || []).map(e=>`<p>${escape(e.kind)} at position ${number(e.position)} · ${escape(e.absolute_delta ?? 'unknown')} ${e.request_ids.map(id=>`<button class="text-button" data-request="${escape(id)}">${escape(requestName(id))}</button>`).join(' ')}</p>`).join('')}</section>`;
}
function targetCounts(item){return `${number(item.budget_counted)} counted · ${number(item.budget_exempt)} exempt · ${number(item.saved_observations)} saved${item.budget_counted_unsent?` · ${number(item.budget_counted_unsent)} counted but not sent`:''}.`;}
function renderRequestCounts(report,detail=null) {
  const counts=bestKnownCounts(report,detail) || report.observations?.request_counts || detail?.summary?.request_counts;
  if(!counts)return '<p class="hint">Requests: not recorded for this report</p>';
  const saved=`${number(counts.saved_observations)} saved ${counts.saved_observations===1?'observation':'observations'}`;
  if(counts.available===false&&counts.complete===false&&Number.isSafeInteger(counts.saved_observations)&&counts.saved_observations>=0)return `<p class="hint">Requests: counts unavailable for this recovered run · ${saved}</p>`;
  if(!knownCounts(counts))return '<p class="hint">Requests: not recorded for this report</p>';
  const exempt={preflight:'connection preflight',restart_readiness:'readiness probe after a restart'};
  const exemptReasons=Object.entries(counts.budget_exempt_by_reason||{}).filter(([,value])=>value).map(([reason,value])=>`${number(value)} ${exempt[reason]||human(reason)}`).join(', ');
  // The other counts with what each means (request_count_breakdown in reporting.py).
  const rows=[[counts.budget_counted,'counted toward Maximum requests','the requests the limit charges.'],
    [counts.budget_exempt,`exempt from the limit${exemptReasons?` (${exemptReasons})`:''}`,'setup requests the limit does not charge.'],
    [counts.saved_observations,'saved in report.json','the measurement requests you can inspect; setup probes are not saved.'],
    ...(counts.budget_counted_unsent?[[counts.budget_counted_unsent,'counted but not sent','scheduled requests that used the limit without reaching the endpoint.']]:[])];
  const list=items=>`<dl class="request-count-breakdown">${items.map(([value,label,meaning])=>`<div><dt>${number(value)}</dt><dd><span>${escape(label)}</span>${escape(meaning[0].toUpperCase()+meaning.slice(1))}</dd></div>`).join('')}</dl>`;
  // Several endpoints: each one's own counts (request_count_breakdown in reporting.py).
  const targets=Object.entries(counts.targets||{});
  const perTarget=targets.length>1?`<p class="request-count-target">By endpoint</p>${list(targets.map(([name,item])=>[item.sent,`sent to ${name}`,targetCounts(item)]))}`:'';
  const details=list(rows)+perTarget;
  return `<p class="hint">Requests: ${number(counts.sent)} sent${counts.complete===false?" (recovered; may be incomplete)":""} ${infoHelp('request_counts','Request counts','Sent counts every inference request sent to the endpoint, including attempts that failed to connect.',details)}</p>`;
}
function requestWithEvidence(record) {return viewState.findingEvidence.id===source.detail?.id?viewState.findingEvidence.records.get(record.id)||record:record;}
function requestQuestion(record,report) {
  const value=requestWithEvidence(record),config=reportConfig(report);
  const question=config.request_pack?.cases?.find(item=>value.fixture_id===`pack:${item.fixture_id}`||value.fixture_id===item.fixture_id);
  const messages=value.evaluation?.messages || value.messages || question?.messages || [];
  const content=[...messages].reverse().find(message=>message.role==='user')?.content;
  const text=(typeof content==='string'?content:Array.isArray(content)?content.filter(part=>part.type==='text').map(part=>part.text).join(' '):value.prompt || '').replace(/\s+/g,' ').trim();
  return text?text.slice(0,80)+(text.length>80?'…':''):`Open request ${value.fixture_id||value.id||''}`.trim();
}
function findingOutcome(record,report) {
  const value=requestWithEvidence(record);
  const [status,label]=value.score===false?['fail','Incorrect']:value.score===true?['pass','Correct']:isFailingRequest(value)?['fail',value.status==='completed'?'Failed':human(value.status||'failed')]:['skipped','Unscored'];
  return `<span class="status ${status} finding-outcome">${escape(label)}</span>`;
}
function renderInlineAnswer(record,report,{loading=true}={}) {
  const fetched=viewState.findingEvidence.id===source.detail?.id?viewState.findingEvidence.records.get(record.id):null;
  if(!report.requests_compact||fetched)return requestAnswerDifference(fetched||record);
  const error=viewState.findingEvidence.id===source.detail?.id?viewState.findingEvidence.errors.get(record.id):null;
  return error?`<span class="hint">${escape(error)}</span>`:loading?'<span class="hint">Loading expected and received answers…</span>':`<button class="text-button" data-request="${escape(record.id)}">Open request</button>`;
}
function renderKneeResults(check) {
  const m=check.metrics;
  if(!Array.isArray(m?.points))return '';
  const estimate=check.status==='pass'?m.knee:null;
  const points=m.points.filter(p=>!p.superseded&&finitePerformance(p.concurrency)&&finitePerformance(p.throughput_rps))
    .sort((a,b)=>a.concurrency-b.concurrency);
  let chart='';
  if(points.length){
    const axes=performanceAxes(0,points.at(-1).concurrency,Math.max(...points.map(p=>p.throughput_rps)),{
      xlabel:'Requested concurrency',ylabel:'Valid completions/s',integerX:true,width:500});
    const xy=p=>[axes.sx(p.concurrency),axes.sy(p.throughput_rps)];
    const line=points.filter(p=>p.complete).map(p=>xy(p).join(',')).join(' ');
    const markers=points.map(p=>{
      const [x,y]=xy(p),knee=p.concurrency===estimate;
      const label=knee?`<line x1="${x}" y1="${y}" x2="${x}" y2="${axes.bottom}" stroke="var(--accent)" stroke-dasharray="4 4"/>
        <text x="${x+10}" y="${y+24}" style="fill:var(--accent)">Knee · ${number(estimate)}</text>`:'';
      return `${label}<circle cx="${x}" cy="${y}" r="${knee?6:3.5}" fill="${p.complete?'var(--accent)':'var(--surface)'}" stroke="var(--accent)"><title>${number(p.concurrency)} concurrent · ${performanceNumber(p.throughput_rps)} req/s${knee?' · estimated knee':p.complete?'':' · partial'}</title></circle>`;
    }).join('');
    chart=`<svg class="performance-chart" viewBox="0 0 ${axes.width} 292" role="img" aria-label="Throughput by requested concurrency. Values are listed below.">
      ${axes.html}<polyline points="${line}" fill="none" stroke="var(--accent)" stroke-width="2"/>${markers}</svg>`;
  }
  const columns=['Requested','Mean / peak in flight','Valid req/s','Latency p95','Valid / sent','Errors','Time (s)'];
  const rows=m.points.map(p=>{
    const cells=[number(p.concurrency)+(p.superseded?' · Superseded':p.concurrency===estimate?' · Knee':p.complete?'':' · Partial'),
      `${performanceNumber(p.average_concurrency)} / ${number(p.peak_concurrency)}`,performanceNumber(p.throughput_rps),
      ms(p.p95_ms),`${number(p.completed)} / ${number(p.sent)}`,number(p.errors),performanceNumber(p.seconds)];
    return `<tr>${cells.map((value,i)=>`<td data-label="${columns[i]}">${value}</td>`).join('')}</tr>`;
  }).join('');
  const range=m.tested_range?.length?[...new Set(m.tested_range)].map(n=>number(n)).join('–'):'None';
  return `<section class="knee-results"><h3>${estimate==null?'No knee established':`Estimated knee · ${number(estimate)} concurrent requests`}</h3>
    <p>Discovery ended · ${escape(m.stop_reason)}</p>
    <p class="hint">Tested concurrency · ${range} · Maximum per endpoint · ${number(m.cap)}<br>
    Total time limit · ${kneeTimeLimit(m.max_duration_seconds)} · Total request limit · ${m.max_requests==null?'Not set':number(m.max_requests)}</p>
    ${chart}${rows?`<div class="metric-table"><table aria-label="Knee measurements in execution order"><thead><tr>${columns.map(c=>`<th scope="col">${c}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table></div>
    <p class="hint">Measurements in execution order. Throughput includes time for outstanding requests to finish. The knee estimates where throughput levels off. Higher concurrency may still succeed with longer waits.</p>`:''}</section>`;
}

function renderCheck(check,report) {
  if(check.id==='scale_down')return renderScaleDownResults(check,report);
  const m=check.metrics || {},config=reportConfig(report),recordedLimits=report.manifest?.effective_checks?.[check.id]?.limits;
  const limits=recordedLimits || {...(config.limits || {}),...(config.test_options?.[check.id]?.limits || {})};
  const defaultLimits=report.manifest?.default_check_limits?.[check.id] || [];
  const limitDuration=value=>value>=1000?`${number(value/1000,1)} s`:ms(value);
  const timingLimit=(name,missing)=>limits[name]?`Limit: ${recordedLimits?'≤ ':''}${recordedLimits?limitDuration(limits[name]):ms(limits[name])}${recordedLimits&&defaultLimits.includes(name)?' (default)':''}`:missing;
  const positions=requestPositions(report.requests),violations=checkViolationIds(check,report),records=findingRequests(check,report);
  const sorted=records.filter(r=>!viewState.failingRequestsOnly||isFailingRequest(r,check.status==='pass'?null:violations));
  const metrics=[];
  if(m.timing_quality){
    const quality=m.timing_quality;
    metrics.push(metric('Client timing quality',`${quality.affected_requests} / ${quality.total_requests} requests affected`,
      quality.status==='client_delayed'?'Scheduling delay overlaps these measurements. Raw timings are retained; endpoint attribution is uncertain.':'No material client scheduling delay overlaps the assessed timing intervals.'));
  }
  if(check.id==='load'){
    metrics.push(metric('Scheduled load tests',number(m.points?.length),'Sequential workload × pattern × level/rate results'));
  }else if(check.id==='gateway_access'){
    const cases=m.gateway_access?.cases || [];
    metrics.push(metric('Cases matched',`${cases.filter(row=>row.status==='pass').length} / ${cases.length}`,'Only declared allow and deny cases'));
    metrics.push(metric('Unverified cases',number(cases.filter(row=>row.observed==='unverified').length),'Missing or unsupported evidence cannot confirm a decision'));
  }else if(check.id==='gateway_attribution'){
    metrics.push(metric('Attribution evidence',human(m.state || 'unverified'),'Only complete, correlated request evidence can verify attribution'));
    metrics.push(metric('Matched / observed requests',`${number(m.matched_requests || 0)} / ${number(m.observed_requests || 0)}`));
    metrics.push(metric('Matched input / output tokens',`${number(m.prompt_tokens || 0)} / ${number(m.completion_tokens || 0)}`,'Final cumulative usage counted once per request'));
  }else if(check.id==='gpu'){
    const snapshots=m.snapshots || [],samples=snapshots.flatMap(s=>s.samples || []);
    metrics.push(metric('Telemetry snapshots',`${m.completed ?? 0} / ${m.attempted ?? 0}`,'Snapshots containing reported GPU measurements'));
    metrics.push(metric('Samples observed',number(samples.length),`${samples.filter(s=>s.stale).length} stale samples`));
    metrics.push(metric('Unavailable families',number((m.unavailable_families || []).length),'Missing telemetry does not mean healthy'));
  }else if(['context','correctness','json'].includes(check.id)){
    metrics.push(metric('Known answers correct',`${m.correct ?? 0} / ${m.scored ?? 0}`,`Required accuracy: ${number((limits.min_correctness ?? 1)*100,1)}%`));
    metrics.push(metric('Completed responses',`${m.completed ?? 0} / ${m.attempted ?? 0}`,'Completion and correctness are distinct'));
    if(check.id==='context')metrics.push(metric('Longest measured input',m.observed_max_input_tokens==null?'Not reported':`${number(m.observed_max_input_tokens)} tokens`,`Declared context: ${number(m.declared_context_limit)} tokens`));
    else metrics.push(metric('Response time · p95',ms(m.p95_ms),`${m.completed ?? 0} valid completions`));
  }else if(!['multi_user','gateway_policy','prefill','placement','knee'].includes(check.id)){
    metrics.push(metric('Requests completed',`${m.completed ?? 0} / ${m.attempted ?? 0}`,`${m.failed ?? 0} failed · ${m.timed_out ?? 0} timed out`));
    if(check.id==='first_output'){metrics.push(metric('Warmed first output · p95',ms(m.first_output_p95_ms),timingLimit('first_output_ms','No acceptance limit set')));metrics.push(metric('Initial first output',ms(m.initial?.first_output_p50_ms),'Recorded separately from warmed samples'));}
    else {metrics.push(metric('Response time · p95',ms(m.p95_ms),timingLimit('latency_ms','No response-time limit set')));metrics.push(metric('Longest stream pause',ms(m.max_stream_gap_ms),timingLimit('stream_gap_ms','No stream-pause limit set')));}
  }
  if(check.id==='tools')for(const row of m.attempts || [])metrics.push(metric(row.name,`${row.passed} of ${row.planned} passed`,
    [row.wrong&&`${row.wrong} wrong`,row.errored&&`${row.errored} request error${row.errored===1?'':'s'}`,row.unverified&&`${row.unverified} not verified`,
      row.unfinished&&`${row.unfinished} not finished`,row.not_repeated&&'not repeated after a request error'].filter(Boolean).join(' · ')));
  if(check.id==='cancellation' && m.backend_cancellation?.attempted>0 && m.backend_cancellation.verified!=null){
    const backend=m.backend_cancellation;
    metrics.push(metric(backend.verification_scope==='capacity_release'?'Capacity release evidence':'Backend evidence',human(backend.status),`${backend.runtime || 'Unknown runtime'} · ${backend.verified} / ${backend.attempted} probes verified`));
    metrics.push(metric('Cleanup deadline',elapsed(backend.cleanup_seconds),backend.summary));
  }
  if(check.id==='generation'){
    const current=Object.hasOwn(m,'generation_rate_samples');
    metrics.push(metric('Generation pace · median (estimate)',m.generation_tokens_per_second_p50==null?'Unmeasured':`${number(m.generation_tokens_per_second_p50,1)} tok/s`,current?`${m.generation_rate_samples} measured samples; client-observed estimate excluding waiting for first output`:'Older report: generation timing was not recorded'));
    if(current)metrics.push(metric('Generation pace · slowest (estimate)',m.generation_tokens_per_second_min==null?'Unmeasured':`${number(m.generation_tokens_per_second_min,1)} tok/s`,limits.min_output_tokens_per_second?`Every measurable request must reach ${limits.min_output_tokens_per_second} tok/s`:'No minimum generation rate set'));
    metrics.push(metric('End-to-end output rate · median',m.output_tokens_per_second_p50==null?'Not reported':`${number(m.output_tokens_per_second_p50,1)} tok/s`,current?'Includes waiting for first output; separate from generation pace':'Older report: the output-rate limit used this end-to-end definition'));
  }
  const extras=check.id==='knee'?{}:Object.fromEntries(Object.entries(m).filter(([k,v])=>!['multi_user','gateway_policy','prefill','reply_overlap'].includes(k)&&!(check.id==='gateway_attribution'&&k==='identities')&&(typeof v==='object'&&v!==null || ['backend_cancellation','near_limit_coverage','tls','tls_expiry'].includes(k))));
  return `<div class="check-detail-head"><div class="check-detail-heading"><h2>${escape(checkGuide[check.id]?.name || check.title)}</h2>${badge(check.status)}</div><p>${escape(check.summary)}</p>${!check.required?'<p class="hint">Optional check</p>':''}</div>
  ${check.id==='cancellation'&&check.status!=='skipped'?renderCancellationResults(m):''}
  ${check.status==='skipped'?`<div class="empty-state" style="padding:35px 24px"><p>${unselectedCheck(check,report)?'This check was not selected. No result is inferred.':'This check was skipped. The recorded reason is shown above; no passing result is inferred.'}</p></div>`:(['prefill','placement','knee'].includes(check.id)?'':`<dl class="metrics-grid">${metrics.join('')}</dl>`)}
  ${check.id==='cancellation'&&m.backend_cancellation?.attempted>0?`<div class="notice" style="margin:20px 24px 0">${escape(m.backend_cancellation.summary)}${m.backend_cancellation.followup_summary?` ${escape(m.backend_cancellation.followup_summary)}`:''} Physical device memory reclamation is not measured.</div>`:''}
  ${check.id==='recovery'?`<div class="notice" style="margin:20px 24px 0">Sustained traffic was configured for ${number(config.sustained_seconds,1)} seconds. Results describe this bounded observation period.</div>`:''}
  ${m.logprobs?renderLogprobResults(m.logprobs):''}
  ${check.id==='gateway_access'&&m.gateway_access?renderGatewayAccessResults(m.gateway_access):''}${check.id==='multi_user'&&m.multi_user?renderMultiUserResults(m.multi_user):''}${check.id==='sessions'&&m.conversation_performance?renderSessionResults(m.conversation_performance):''}${check.id==='load'?renderLoadTestResults(m,{target:check.target}):''}
  ${m.gateway_policy?renderGatewayPolicyResults(m.gateway_policy):''}
  ${check.id==='gateway_attribution'?renderGatewayAttributionResults(m):''}
  ${check.id==='prefill'?renderPrefillResults(m.prefill):''}
  ${m.request_pack?renderPackResults(m.request_pack):''}
  ${check.id==='gpu'&&m.snapshots?renderGpuSnapshots(m.snapshots):''}
  ${records.length&&check.id!=='multi_user'?`<div class="evidence-title"><span>Requests</span><span class="hint">${viewState.failingRequestsOnly?`${sorted.length} failing · `:''}${records.length} recorded · incorrect and failed first</span></div><div class="evidence-table"><table><thead><tr><th>Test / request</th><th>Response</th><th>Answer</th><th>Time</th></tr></thead><tbody>${sorted.map(r=>`<tr><td><button class="text-button" data-request="${escape(r.id)}">${escape(requestQuestion(r,report))}</button><small>${escape(scenarioLabel(r,report))}</small><small>${escape(requestIdentity(r,report.requests,undefined,positions))}</small></td><td>${escape(r.status)}${serverRejected(r)?`<small>${escape(errorWithServerMessage(r))}</small>`:''}${violations.has(r.id)?`<small${check.status==='pass'?' class="hint"':''}>${escape(timingFailureReason(r,check,report,violations))}</small>`:''}${isProbe(r)?'<small class="request-probe">Deliberate probe</small>':''}</td><td>${r.score===false?`<span class="status fail">Incorrect</span>${renderInlineAnswer(r,report,{loading:false})}`:r.score===true?'<span class="status pass">Correct</span>':`<span class="dim">Unscored</span>${toolCallReply(r)?`<small>${TOOL_CALL_REPLY}</small>`:''}`}</td><td class="mono nowrap">${ms(r.elapsed_ms)}</td></tr>`).join('')}</tbody></table></div>`:check.status==='skipped'||['multi_user','placement'].includes(check.id)?'':'<div class="check-observations hint">No request evidence was recorded for this check.</div>'}
  ${Object.keys(extras).length&&check.id!=='placement'?`<details class="check-observations"><summary>More measurements</summary><pre>${escape(JSON.stringify(extras,null,2))}</pre></details>`:''}`;
}
function savedComparisonBaseline(baseline) {
  const saved=source.baselines||[],id=baseline?.saved_baseline_id||source.detail?.baseline_id;
  if(id)return saved.find(item=>item.id===id);
  const matches=baseline?.run_id?saved.filter(item=>item.run_id===baseline.run_id):[];
  return matches.length===1?matches[0]:null;
}
function renderBaselineSummary(report,absolute) {
  const summary=report.comparison_summary,baseline=report.baseline;
  const status=summary?.comparison_status||(baseline?baseline.status||'inconclusive':'absent');
  const verdict=({pass:'No material regression',fail:'Regression detected',inconclusive:'Inconclusive',absent:'No baseline selected'})[status]||'Not recorded';
  if(status==='absent')return '<section class="comparison-summary comparison-summary-absent" aria-labelledby="comparison-summary-title"><h2 id="comparison-summary-title" class="comparison-summary-line">Baseline comparison: <strong class="absent">No baseline selected</strong></h2></section>';
  const acceptance=value=>value?statusLabels[value]||human(value):'Not recorded';
  const reference=summary?.reference||(baseline?{name:baseline.saved_baseline_name||baseline.name,run_id:baseline.run_id,started_at:baseline.source_started_at,finished_at:baseline.source_finished_at,acceptance:baseline.acceptance?.baseline}:null);
  const saved=savedComparisonBaseline(baseline);
  const link=(section,label,evidenceId)=>`<a href="${linkRun(source.detail.id)}/results/${escape(section)}" data-comparison-summary-section="${escape(section)}"${evidenceId?` data-comparison-summary-evidence="${escape(evidenceId)}"`:''}>${escape(label)}</a>`;
  const rows=summary?.rows||[];
  const rawRows=!summary&&baseline?(baseline.targets||[]).flatMap(target=>[...(target.comparisons||[]),...comparisonOutputs(target)]):[];
  const when=reference?.started_at||reference?.finished_at;
  const timestamp=when&&Number.isFinite(new Date(when).getTime())?new Date(when).toLocaleString(undefined,{year:'numeric',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}):null;
  const name=baseline?.saved_baseline_name||baseline?.name||saved?.name||reference?.name||reference?.run_id||'Saved reference run';
  const fallback=rawRows.length?`<p class="baseline-delta">${link('comparison',
    `vs baseline ${name}: ${number(rawRows.length)} measurements · ${number(rawRows.filter(row=>comparisonWarnings(row).length).length)} with warnings`)}</p>`:'';
  const run=reference?.run_id?(reference.run_id!==name?` · Run <code>${escape(reference.run_id)}</code>`:''):' · Run not recorded';
  const reason=summary?.reason||(baseline?.targets||[]).flatMap(target=>target.reasons||[]).join(' ')||'Summary unavailable for this report. Open the full comparison for recorded evidence.';
  const explanation=[reason,...(summary?.load_levels||[])];
  const highlights=rows.map(row=>{
    const other=row.other_scopes>0?` · same result in ${escape(row.other_scopes)} other scope${row.other_scopes===1?'':'s'}`:'';
    const values=[['Baseline',row.baseline],['Current',row.current],['Observed change',row.change]];
    return `<li><div class="comparison-summary-row-heading"><h3>${escape(row.label)}</h3><strong class="${escape(row.status)}">${escape(row.verdict)}</strong></div>
      <p class="comparison-summary-scope">${escape(row.scope)}${other}</p>
      <dl class="comparison-summary-values">${values.map(([label,value])=>`<div><dt>${label}</dt><dd>${escape(value)}</dd></div>`).join('')}</dl>
      <p class="comparison-summary-samples">${escape(row.samples)}</p>
      ${row.reason?`<p class="comparison-summary-row-reason">${escape(row.reason)}</p>`:''}
      ${row.evidence_id?link(row.evidence_section||'comparison','Open metric evidence',row.evidence_id):''}</li>`;
  });
  const changes=highlights.length?`<details class="comparison-support comparison-summary-details"><summary>Key changes (${highlights.length})</summary>
    <ul class="comparison-summary-rows">${highlights.join('')}</ul>
    ${summary.omitted_rows?`<p class="hint">${number(summary.omitted_rows)} more comparisons in the full report.</p>`:''}</details>`:'';
  return `<section class="comparison-summary" aria-labelledby="comparison-summary-title">
    <h2 id="comparison-summary-title">Baseline comparison: <strong class="${escape(status)}">${escape(verdict)}</strong> ${status==='inconclusive'?'':infoHelp('comparison-summary-reason','Baseline comparison',explanation.join(' '))}</h2>
    ${status==='inconclusive'?explanation.map(text=>`<p class="comparison-summary-reason">${escape(text)}</p>`).join(''):''}
    <div class="comparison-summary-verdicts"><p>Current acceptance: <strong>${escape(acceptance(summary?.current_acceptance||baseline?.acceptance?.current||absolute))}</strong></p><p>Reference acceptance: <strong>${escape(acceptance(reference?.acceptance))}</strong></p></div>
    ${summary?.improvement?`<p class="comparison-summary-reason">${escape(summary.improvement)} ${infoHelp('comparison-summary-improvement','Improvement','Named when the whole 95% interval is better by at least the regression threshold. It compares the responses in these two runs, does not show that the gain will repeat, and does not change the comparison verdict.')}</p>`:''}
    <div class="comparison-summary-reference">Reference: <strong>${escape(name)}</strong>${run} · ${timestamp?`<time datetime="${escape(when)}">${escape(timestamp)}</time>`:'Date not recorded'} ${infoHelp('comparison-summary-reference','Reference run','Saving a reference does not approve its acceptance result.')}</div>
    ${summary?.answer_changes?`<p class="comparison-summary-answer-changes">${link('answer-changes',summary.answer_changes.headline)}</p>`:''}
    ${changes}<div class="comparison-summary-actions">${fallback||link('comparison','Open full comparison')}</div></section>`;
}
// A comparison scope names each part once, and the target only when the run has several (as the wire's row.scope does).
function comparisonGroup(id,rows) {
  const row=rows[0],label=row?.load_point?comparisonLoadLabel(row.load_point):row?.scenario_label||scenarioLabel(row);
  const multiple=(reportConfig(source.detail?.report).targets||[]).length>1;
  const scope=[...new Set([multiple?row?.targetName:null,catalogTitle(id),label].filter(Boolean).map(String))].join(' · ');
  return `<div class="comparison-check-group" data-comparison-group="${escape(id)}"><p class="comparison-group-heading hint">${escape(scope)}</p>${comparisonTable(rows)}</div>`;
}
function baselineIdentity(baseline) {
  const saved=savedComparisonBaseline(baseline);
  const run=source.runs.find(item=>baseline.run_id&&item.run_id===baseline.run_id);
  const label=baseline.saved_baseline_name || baseline.name || saved?.name || run?.targets?.map(target=>target.model).filter(Boolean).join(', ') || 'Saved reference run';
  const when=baseline.source_started_at || run?.started_at || saved?.saved_at;
  return `<strong>${escape(label)}</strong>${when?`<span>${date(when)}</span>`:''}<details class="baseline-identifier"><summary>Reference ID</summary><code>${escape(baseline.run_id || 'Not recorded')}</code></details>`;
}
const answerChangePageSize=25;
const answerChangeDirections={correct_to_incorrect:'Correct → incorrect',incorrect_to_correct:'Incorrect → correct',mixed:'Mixed'};
function answerChangeRow({question,attempt}) {
  const lost=attempt.change==='correct_to_incorrect',labels=[...new Set([catalogTitle(attempt.check),attempt.label])];
  const side=(correct,evidence)=>`<td><span class="status ${correct?'pass':'fail'}">${correct?'Correct':'Incorrect'}</span><small>${evidence}</small></td>`;
  return `<tr><td><span class="mono">${escape(question.fixture_id)}</span><small>${number(question.baseline.correct)}/${number(question.baseline.total)} → ${number(question.current.correct)}/${number(question.current.total)} correct</small><small>${escape(labels.join(' · '))}</small>${attempt.representative?'<small>representative requests</small>':''}</td>${
    side(lost,data.loadBaselineRequest?`<button type="button" class="text-button" data-baseline-request="${escape(attempt.baseline_id)}">Open baseline evidence</button>`:`<span class="mono">Baseline request ${escape(attempt.baseline_id)}</span>`)}${
    side(!lost,`<button type="button" class="text-button" data-request="${escape(attempt.current_id)}">Open current evidence</button>`)}</tr>`;
}
function renderAnswerChangePage(questions,listKey) {
  const rows=questions.flatMap(question=>question.attempts.map(attempt=>({question,attempt})));
  const page=viewState.answerChangePages.get(listKey)||0,start=page*answerChangePageSize,end=Math.min(start+answerChangePageSize,rows.length);
  const step=(value,label,disabled)=>`<button type="button" class="button ghost" data-action="answer-change-page" data-answer-change-step="${value}"${disabled?' disabled':''}>${label}</button>`;
  return `<div class="evidence-table answer-change-table"><table><thead><tr><th scope="col">Question</th><th scope="col">Baseline</th><th scope="col">Current</th></tr></thead><tbody>${rows.slice(start,end).map(answerChangeRow).join('')}</tbody></table></div>${rows.length>answerChangePageSize?`<div class="answer-change-pagination">
    <span class="hint" aria-live="polite">${number(start+1)}–${number(end)} of ${number(rows.length)} changed attempts</span>
    <div class="page-controls">${step(-1,'Previous',page===0)}${step(1,'Next',end===rows.length)}</div></div>`:''}`;
}
function renderAnswerChangeTarget({target,answer_changes:changes},index,{heading,sectionPrefix,baseline}) {
  const {counts,unmatched_reasons:reasons}=changes;
  const lists=!changes.comparable?'':Object.entries(answerChangeDirections).map(([direction,title])=>{
    if(!counts[direction])return direction==='mixed'?'':`<p>${title} (0)</p>`;
    const listKey=JSON.stringify([source.detail?.id,baseline.run_id,sectionPrefix,index,direction]);
    return `<details class="comparison-support answer-change-list" data-live-key="${escape(listKey)}" data-answer-target="${index}" data-answer-direction="${direction}"><summary>${title} (${number(counts[direction])})</summary><div class="answer-change-page">${renderAnswerChangePage(changes.changes[direction],listKey)}</div></details>`;
  }).join('');
  return `<div class="answer-change-target">${heading?`<h4 class="comparison-group-heading hint">${escape(heading)}</h4>`:''}
    <p>${changes.comparable?`Unchanged (${number(counts.unchanged)})${counts.not_fully_compared?` · Not fully compared (${number(counts.not_fully_compared)})`:''}`:'<strong>No comparable grades</strong>'}</p>
    ${[changes.chance_text,changes.coverage_text,changes.candidate_text,changes.coverage_rerun].filter(Boolean).map(text=>`<p class="hint">${escape(text)}</p>`).join('')}
    ${reasons.length?`<details class="comparison-support"><summary>Why attempts went unmatched</summary><ul>${reasons.map(text=>`<li>${escape(text)}</li>`).join('')}</ul></details>`:''}${lists}</div>`;
}
function renderAnswerChanges(report,sectionPrefix) {
  const baseline=report.baseline,targets=baseline.targets||[],baselineOnly=baseline.baseline_only_answer_changes||[];
  const several=targets.length+baselineOnly.length>1,id=`${sectionPrefix}-answer-changes`;
  const content=[...targets.map((target,index)=>target.answer_changes?renderAnswerChangeTarget(target,index,{heading:several&&target.target,sectionPrefix,baseline}):''),
    ...baselineOnly.map(target=>renderAnswerChangeTarget(target,null,{heading:`${target.target} · Baseline only`,sectionPrefix,baseline}))].join('');
  const method=[...targets,...baselineOnly].find(target=>target.answer_changes)?.answer_changes.method;
  return content&&`<section id="${id}" class="comparison-section comparison-answer-changes"><h3>Per-question changes ${infoHelp(id,'Per-question changes',method)}</h3>${content}</section>`;
}
function changeAnswerChangePage(event) {
  const button=event.target.closest('[data-answer-change-step]'),list=button?.closest('.answer-change-list');
  const {answerTarget,answerDirection}=list?.dataset||{};
  const questions=source.detail?.report?.baseline?.targets?.[answerTarget]?.answer_changes?.changes[answerDirection];
  if(!questions||button.hasAttribute('disabled'))return;
  const listKey=list.getAttribute('data-live-key'),step=Number(button.dataset.answerChangeStep),content=$('.answer-change-page',list);
  viewState.answerChangePages.set(listKey,(viewState.answerChangePages.get(listKey)||0)+step);
  env.patch(content,renderAnswerChangePage(questions,listKey));
  const controls=$$('[data-answer-change-step]',content).filter(control=>!control.hasAttribute('disabled'));
  (controls.find(control=>control.dataset.answerChangeStep===String(step))||controls[0])?.focus({preventScroll:true});
  // A shorter page can leave the reader below the list.
  $('summary',list).scrollIntoView?.({block:'nearest'});
}
const requestTimingExclusionLabels={
  request_work_differs:'No unique match for the same request',
  prefill_evidence_unavailable:'Comparable prefill evidence unavailable',
  comparison_settings_differ:'Comparison settings differ',
  endpoint_traffic_unavailable:'Endpoint traffic could not be verified',
  endpoint_traffic_differs:'Endpoint traffic or routing differs',
};
function renderRequestTimingComparisons(targets) {
  return targets.map(({target,request_timings:rows,request_timing_exclusions:exclusions})=>{
    const matches=Array.isArray(rows)?rows:[];
    const unavailable=Object.entries(requestTimingExclusionLabels).flatMap(([code,label])=>{
      const count=exclusions?.[code];
      return Number.isSafeInteger(count)&&count>0?[`<li>${escape(label)} (${number(count)})</li>`]:[];
    });
    if(!matches.length&&!unavailable.length)return '';
    const shown=matches.slice(0,10).filter(row=>typeof row?.request_id==='string');
    const label=targets.length>1?`${target} · `:'';
    const more=matches.length>shown.length?` Showing the first ${shown.length} of ${number(matches.length)} matches. Open any request for its timings.`:'';
    return `<section class="comparison-section request-timing-comparison"><h3>${escape(label)}Matched request timings</h3>
      ${shown.length?`<p class="hint">Baseline → current (change). Matches require the same request and the same counts of new and cached tokens. Timing changes are diagnostic.${more}</p>
      <div class="comparison-table"><table><thead><tr><th>Request</th><th>Time to first answer</th><th>Server prefill time</th></tr></thead>
      <tbody>${shown.map(row=>`<tr><th scope="row"><button type="button" class="text-button" data-request="${escape(row.request_id)}">${escape(row.fixture_id)} · ${escape(phaseName(row.scenario))} · ${escape(row.request_id.slice(0,8))}</button></th>
        <td>${escape(requestTimingChange(row.first_output_ms))}</td><td>${escape(requestTimingChange(row.prefill_ms))}</td></tr>`).join('')}</tbody></table></div>`:'<p class="hint">Timing comparison unavailable.</p>'}
      ${unavailable.length?`<ul class="hint">${unavailable.join('')}</ul>`:''}</section>`;
  }).join('');
}
const prefillRateExclusionLabels={
  comparison_settings_differs:'Comparison settings differ',
  prefill_evidence_unavailable:'Prefill evidence unavailable',
  prefill_evidence_invalid:'Saved prefill evidence is inconsistent',
  prefill_definition_differs:'Prefill measurement version differs or is unavailable',
  prefill_engine_version_unavailable:'Ollama version not reported or changed during the run',
  prefill_build_differs:'Engine builds differ',
  request_work_differs:'Prompt work or request settings differ',
  endpoint_traffic_unavailable:'Endpoint traffic evidence unavailable',
  endpoint_traffic_differs:'Endpoint traffic or routing differs',
};
function renderPrefillRateComparisons(targets) {
  return targets.map(({target,prefill_rates:rows})=>{
    if(!Array.isArray(rows)||!rows.length)return '';
    const label=targets.length>1?`${target} · `:'';
    const body=rows.map(row=>{
      const values=row.tokens_per_second;
      const change=values?`${prefillRate(values.baseline)} → ${prefillRate(values.current)} (${values.delta>0?'+':''}${prefillRate(values.delta)})`:'Comparison unavailable';
      const exclusions=Object.entries(prefillRateExclusionLabels).flatMap(([code,label])=>{
        const count=row.exclusions?.[code];
        return Number.isSafeInteger(count)&&count>0?[`<li>${escape(label)} (${number(count)})</li>`]:[];
      });
      return `<tr><th scope="row">${number(row.input_tokens)} tokens</th><td>${number(row.matched)} of ${number(row.planned)} matched</td><td>${change}${exclusions.length?`<ul class="hint">${exclusions.join('')}</ul>`:''}</td></tr>`;
    }).join('');
    return `<section class="comparison-section prefill-rate-comparison"><h3>${escape(label)}Matched prompt processing rates</h3>
      <p class="hint">Cold requests · engine timings · baseline → current (change). Rates are diagnostic.</p>
      <div class="comparison-table"><table><thead><tr><th>Length</th><th>Samples</th><th>Median rate</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
  }).join('');
}
function renderTokenComparisons(targets,sectionPrefix) {
  return targets.map(({target,token_comparison:comparison},index)=>{
    if(!comparison)return '';
    const label=targets.length>1?`${target} · `:'',rows=comparison.rows.slice(0,20);
    const more=comparison.rows.length>rows.length?` Showing the first ${rows.length} of ${number(comparison.rows.length)} prompts.`:'';
    return `<section class="comparison-section token-comparison"><h3>${escape(label)}${escape(comparison.title)} ${infoHelp(`${sectionPrefix}-tokens-${index}`,comparison.title,'Compares the tokens each server reported for the same prompt and request settings. Baseline → current. This never changes the pass or fail result, because a new quantization or engine build can change tokens on purpose. Unknown means the evidence cannot show whether the tokens match.')}</h3>
      <p class="hint">${escape(comparison.headline)}.${more}</p>
      ${rows.length?`<div class="comparison-table"><table><thead><tr><th>Prompt</th><th>Requests</th><th>Replies</th><th>Result</th></tr></thead>
      <tbody>${rows.map(row=>`<tr><th scope="row"><button type="button" class="text-button" data-request="${escape(row.current.request_id)}">${escape(row.prompt)}</button></th><td>${escape(row.scope)}</td><td>${escape(row.replies)}</td><td>${escape(row.result)}</td></tr>`).join('')}</tbody></table></div>`:''}
      ${comparison.notes.length?`<ul class="hint">${comparison.notes.map(note=>`<li>${escape(note)}</li>`).join('')}</ul>`:''}</section>`;
  }).join('');
}
function renderComparison(report,{scope='results'}={}) {
  const sectionPrefix=scope==='performance'?'performance-comparison':'results',filterPrefix=scope==='performance'?'performance-comparison':'comparison';
  const b=report.baseline;
  if(!b)return `<div class="panel empty-state"><h2>No baseline selected</h2><p>Choose a saved baseline to compare this completed run. No new requests will be sent. This run still evaluates its own acceptance limits.</p><button class="button" data-action="compare-saved">Compare with baseline</button><button class="button" data-action="baseline-dialog">Save this run as a baseline</button></div>`;
  const targets=b.targets||[];
  const allRows=targets.flatMap((t,ti)=>[
    ...(t.comparisons||[]).map((row,ri)=>({...row,evidenceId:`${sectionPrefix}-comparison-metric-${ti}-${ri}`})),
    ...comparisonOutputs(t).map((row,oi)=>({...row,evidenceId:`${sectionPrefix}-comparison-output-${ti}-${oi}`})),
  ].map(row=>({...row,targetName:t.target||t.name||'Target'})));
  const checkIds=[...new Set(allRows.map(row=>row.check))].sort();
  if(!['all','with_warnings','without_warnings'].includes(viewState.comparisonFilter))viewState.comparisonFilter='all';
  const warningCount=allRows.filter(row=>comparisonWarnings(row).length).length,acceptance=b.acceptance||{};
  const requestTimingComparison=renderRequestTimingComparisons(targets),prefillRates=renderPrefillRateComparisons(targets),tokenComparisons=renderTokenComparisons(targets,sectionPrefix);
  const comparisonCoverage=allRows.length?`${number(allRows.length)} measurements · ${number(warningCount)} with warnings`:
    (requestTimingComparison||prefillRates||targets.some(target=>target.token_comparison?.rows.some(row=>row.status!=='unknown')))?'No check-level measurements were compared.':'No measurements were compared.';
  const acceptanceLabel=value=>value?escape(statusLabels[value]||value):'Not recorded';
  const filterRow=row=>(viewState.comparisonFilter==='all'||(viewState.comparisonFilter==='with_warnings'?comparisonWarnings(row).length>0:comparisonWarnings(row).length===0))&&(viewState.comparisonCheck==='all'||row.check===viewState.comparisonCheck);
  return `<header id="${sectionPrefix}-comparison" class="comparison-conclusion"><div><p>${comparisonCoverage}</p></div><div class="baseline-reference"><span>Compared with</span>${baselineIdentity(b)}${source.detail?.state===RUN.COMPLETED?'<button class="button small" data-action="compare-saved">Change baseline</button>':''}</div></header><section id="${sectionPrefix}-acceptance" class="comparison-acceptance"><h3>Pass / fail</h3><div><span>Baseline: <strong>${acceptanceLabel(acceptance.baseline)}</strong></span><span>Current: <strong>${acceptanceLabel(acceptance.current)}</strong></span></div><p class="hint">Against each run’s requirements.</p></section>${targets.filter(target=>target.configuration_diff||target.placement||target.host_memory).map(target=>`<section class="comparison-section"><h3>${escape(target.target||target.name||'Target')} · Deployment</h3>${renderDeploymentChange(target.configuration_diff)}${renderPlacementComparison(target.placement,`${sectionPrefix}-${target.target||target.name||'target'}`)}${renderHostMemoryComparison(target.host_memory,`${sectionPrefix}-${target.target||target.name||'target'}`)}</section>`).join('')}${renderAnswerChanges(report,sectionPrefix)}${renderLoadAcceptance(targets,sectionPrefix)}${tokenComparisons}${requestTimingComparison}${prefillRates}<div class="comparison-filters">${allRows.length?`<div><label for="${filterPrefix}-outcome">Show</label><select id="${filterPrefix}-outcome" data-comparison-filter="outcome"><option value="all">All measurements</option><option value="with_warnings">With warnings</option><option value="without_warnings">Without warnings</option></select></div>${checkIds.length>1?`<div><label for="${filterPrefix}-check">Check</label><select id="${filterPrefix}-check" data-comparison-filter="check"><option value="all">All checks</option>${checkIds.map(id=>`<option value="${escape(id)}">${escape(catalogTitle(id))}</option>`).join('')}</select></div>`:''}`:''}<details class="comparison-support comparison-method"><summary>How comparison is done</summary><p>${escape(b.method||'Not recorded.')}</p></details></div>${targets.flatMap(t=>(t.reasons||[]).map(reason=>`<p class="notice warning">${escape(t.target||'Target')}: ${escape(reason)}</p>`)).join('')}${comparisonSections.filter(([id])=>allRows.some(row=>comparisonCategory(row)===id)).map(([id,title])=>{
    const rows=allRows.filter(row=>comparisonCategory(row)===id&&filterRow(row)),groups=new Map();
    for(const row of rows){const key=JSON.stringify([row.targetName,row.check,comparisonCohort(row)]);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(row);}
    return `<section id="${sectionPrefix}-${id}" class="comparison-section"><h3>${escape(title)}</h3>${[...groups.values()].map(values=>comparisonGroup(values[0].check,values)).join('')}${!rows.length?'<p class="hint">No measurements match these filters.</p>':''}</section>`;
  }).join('')}${renderComparisonDetails(targets)}`;
}
// A download the report offers; the adapter gives its href (and optionally a label), or null to omit it.
function downloadLink(kind,label,className) {
  const link=actions.download(kind);if(link==null)return '';
  return `<a class="${className}" href="${escape(link.href)}" download>${escape(link.label||label)}</a>`;
}
function renderDeployment(report){
  return `<section class="panel"><div class="section-heading"><h2>Deployment and serving observations</h2></div><p class="hint">Changes provide investigation context, not proof of causality. Source freshness and other replicas remain qualified in the evidence.</p>${Object.entries(report.observations?.targets || {}).map(([name,obs])=>`<h3>${escape(name)}</h3>${renderAnsweredBy(report,name)}${renderPlacement(obs.deployment?.model_placement,name)}<details><summary>Deployment snapshot and unknown fields</summary><pre>${escape(JSON.stringify(obs.deployment,null,2))}</pre></details><details><summary>Deployment observations during the run</summary><pre>${escape(JSON.stringify(obs.deployment_history || [],null,2))}</pre></details><details><summary>Serving telemetry and phase coverage</summary><pre>${escape(JSON.stringify(obs.serving_telemetry,null,2))}</pre></details>`).join('')}${downloadLink('reproduction','Export reproduction JSON','button')}</section>`;
}
function renderConfig(report){return `${renderDeployment(report)}${report.warnings?.length?`<div class="notice warning">${report.warnings.map(w=>`<p>${escape(w)}</p>`).join('')}</div>`:''}<section class="panel"><div class="section-heading"><h2>Recorded configuration</h2><div class="actions"><span class="hint">Suite ${escape(report.suite_version)}</span>${downloadLink('config','Download config','text-button')}</div></div><pre class="config-display">${escape(JSON.stringify(report.manifest,null,2))}</pre></section>`;}
function renderMosaic(records,{budget=records.length,live=false,requestCounts=null,filtered=false,positions=requestPositions(records)}={}) {
  if(live)records=records.filter(record=>!record.request_budget_exempt&&Number.isInteger(record.slot)&&record.slot>=0);
  const counts=knownCounts(requestCounts),budgetUsed=counts?.budget_counted;
  const liveBudget=live&&!filtered,countOnly=liveBudget&&(!counts||budget==null);
  const total=countOnly?records.reduce((total,record)=>Math.max(total,record.slot+1),0):Math.max(records.length,budget || 0);
  if(!total)return '<section class="request-viz"><h2>Request mosaic</h2><p class="viz-empty">No requests recorded.</p></section>';
  const pages=Math.ceil(total/mosaicPageSize);
  let page=Math.max(0,Math.min(viewState.mosaicPage || 0,pages-1)),frontier=-1;
  if(liveBudget){
    frontier=records.reduce((slot,r)=>r.status==='running'?Math.max(slot,r.slot):slot,-1);
    if(frontier<0)frontier=records.length?records.reduce((slot,r)=>Math.max(slot,r.slot),-1):budgetUsed-1;
    viewState.mosaicLivePage=Math.max(0,Math.min(Math.floor(frontier/mosaicPageSize),pages-1));
    const focusedSlot=env.document.activeElement?.closest?.('.request-mosaic')?env.document.activeElement.dataset?.liveSlot:undefined;
    if(viewState.mosaicFollow!==false&&page!==viewState.mosaicLivePage&&focusedSlot!==undefined&&focusedSlot!==viewState.mosaicAutoFocus&&Math.floor(Number(focusedSlot)/mosaicPageSize)!==viewState.mosaicLivePage)viewState.mosaicFollow=false;
    if(viewState.mosaicFollow!==false)page=viewState.mosaicLivePage;
  }
  const offset=page*mosaicPageSize,liveOffset=viewState.mosaicLivePage*mosaicPageSize;
  viewState.mosaicPage=page;
  const count=Math.min(mosaicPageSize,total-offset),geometry=reticulateCells(count,pages>1?mosaicPageSize:count);
  if(countOnly&&records.length&&!records.some(record=>record.slot>=offset&&record.slot<offset+count))return `<section class="request-viz"><h2>Requests</h2><p class="hint">Earlier request evidence was evicted from the live window. ${number(source.detail?.live_request_summary?.evicted||0)} earlier requests; ${Object.entries(source.detail?.live_request_summary?.statuses||{}).map(([status,n])=>`${number(n)} ${escape(human(status))}`).join(' · ')}.</p><div class="mosaic-pages"><button type="button" class="text-button" data-action="mosaic-prev" ${page===0?'disabled':''}>←</button><span>${offset+1}–${offset+count} / ${number(total)}</span><button type="button" class="text-button" data-action="mosaic-next" ${page===pages-1?'disabled':''}>→</button></div></section>`;
  const entrance=!live&&viewState.mosaicAnimated!==source.detail?.id;viewState.mosaicAnimated=source.detail?.id;
  const firstVisibleSlot=countOnly?records.reduce((slot,record)=>record.slot>=offset&&record.slot<offset+count?Math.min(slot,record.slot):slot,Infinity):offset;
  const bySlot=new Map(records.map((r,i)=>[liveBudget?r.slot:i,r]));
  const slotFrontier=live?records.reduce((count,r)=>Math.max(count,r.slot+1),0):records.length;
  const statuses=['pass','fail','timeout','cancelled','skipped','inconclusive',...(live?[RUN.RUNNING,RUN.QUEUED,...(countOnly?[]:['reserved','idle'])]:[])];
  return `<section class="request-viz"><div class="viz-heading"><h2>${liveBudget&&!countOnly?'Request budget':'Requests'}</h2><span class="mono hint">${live?`${number(records.length)} in live window`:`${number(records.length)} recorded`}</span>${liveBudget&&pages>1?`<span class="mosaic-live-controls">${viewState.mosaicFollow!==false?'<span class="mosaic-following">Following live</span>':`<span class="hint">Live on requests ${liveOffset+1}–${Math.min(total,liveOffset+mosaicPageSize)}</span><button class="text-button mosaic-live" data-action="mosaic-live">Back to live</button>`}</span>`:''}</div><div class="mosaic-scroll"><svg class="request-mosaic${live?' is-live':''}${entrance?' is-entering':''}" viewBox="0 0 ${geometry.width} ${geometry.height}" style="--mosaic-w:${geometry.width}px;--spot-round:${geometry.round}" data-columns="${geometry.columns}" role="group" aria-label="${live?countOnly||filtered?'Live requests':'Live request budget':'Recorded requests'}. Arrow keys move between spots.">${geometry.cells.map((points,i)=>{
    const slot=offset+i,r=bySlot.get(slot);if(countOnly&&!r)return '';
    const unsent=r?.sent===false&&!inProgress(r.status),status=r?requestStatus(r):slot<slotFrontier?'inconclusive':slot<budgetUsed?displayStatus('reserved'):'idle',current=live&&status==='running'&&slot===frontier,label=r?requestLabel(r,records,undefined,positions)+(unsent?' · not sent':''):status!=='idle'?`Budget slot ${slot+1}: ${statusLabels[status]}, request evidence unavailable`:`Budget slot ${slot+1}: not used`;
    const action=r?(live?`data-live-slot="${r.slot}"`:`data-request="${escape(r.id)}"`):'';
    return `<g class="request-spot ${status}${current?' current':''}" data-live-key="slot:${offset+i}" data-request-id="${escape(r?.id)}" data-state="${status}" style="--i:${i}" ${action} ${r?'role="button"':'role="img"'} tabindex="${offset+i===firstVisibleSlot?0:-1}" aria-label="${escape(label)}"><polygon points="${points}"/>${spotGlyph(points,status)}</g>`;
  }).join('')}</svg></div><div class="viz-footer"><div class="mosaic-legend">${statuses.map(status=>`<span><i class="legend-dot ${status}" aria-hidden="true"></i><span aria-hidden="true">${statusIcons[status]}</span>${statusLabels[status]}${live?'':`<b>${number(records.filter(r=>requestStatus(r)===status).length)}</b>`}</span>`).join('')}${infoHelp('mosaic','Request outcomes','Green means a scored, correct answer. Red means a failed or timed-out request, invalid completion or incorrect answer. Timed-out requests use a clock glyph; cancelled and not-run requests use neutral markers. Unscored completions stay inconclusive. Check verdicts also consider probe intent, timing and aggregate criteria.')}</div>${pages>1?`<div class="mosaic-pages"><button class="text-button" data-action="mosaic-prev" ${page===0?'disabled':''} aria-label="Previous requests">←</button><span class="mono">${offset+1}–${offset+count} / ${number(total)}${liveBudget&&page!==viewState.mosaicLivePage?' · live on another page':''}</span><button class="text-button" data-action="mosaic-next" ${page===pages-1?'disabled':''} aria-label="Next requests">→</button></div>`:''}</div></section>`;
}
function renderAllRequests(records,options={}) {
  const filter=viewState.requestStatusFilter || 'all',filtered=filter!=='all';
  const matches=filter==='response_warnings'?hasResponseWarning:record=>requestFilterStatus(record)===filter;
  const shown=filtered?records.filter(matches):records;
  const positions=requestPositions(records),mosaicOptions={...options,positions,filtered,...(filtered?{budget:shown.length}:{})};
  const statuses=records.map(requestFilterStatus),withWarnings=!options.live&&records.some(hasResponseWarning);
  if(withWarnings)statuses.push('response_warnings');
  const controls=`<div class="request-tools"><label>${withWarnings?'Filter':'Status'} <select id="all-requests-filter" aria-label="Request ${withWarnings?'filter':'status'}">${requestFilterOptions(filter,statuses)}</select></label></div>`;
  return `<details class="all-requests"${viewState.allRequestsOpen?' open':''}><summary>Individual requests · ${number(records.length)}</summary>${controls}${options.live?renderMosaic(shown,mosaicOptions):`<div class="evidence-band${shown.length<=72?' is-compact':''}">${renderMosaic(shown,mosaicOptions)}${renderBeeswarm(shown,{positions,width:shown.length<=72?500:960})}</div>`}</details>`;
}
function renderBeeswarm(records,{width=960,positions=requestPositions(records)}={}) {
  const measured=records.filter(r=>Number.isFinite(r.elapsed_ms)&&r.elapsed_ms>=0),missing=records.length-measured.length;
  if(!measured.length)return '<section class="latency-viz"><h2>Request latency</h2><p class="viz-empty">No latency measurements.</p></section>';
  // Use the mosaic's page so every rendered dot remains individually inspectable.
  const page=records.slice((viewState.mosaicPage || 0)*mosaicPageSize,((viewState.mosaicPage || 0)+1)*mosaicPageSize).filter(r=>Number.isFinite(r.elapsed_ms)&&r.elapsed_ms>=0);
  const values=measured.map(r=>r.elapsed_ms).sort((a,b)=>a-b),quantile=q=>values[Math.ceil(q*values.length)-1];
  // Tight clusters far from zero get a zoomed axis; the left label always states where it starts.
  const max=Math.max(values.at(-1),1),low=values[0]>max*.35?Math.floor(values[0]*.85):0,span=Math.max(1e-9,max-low),placed=[];
  const xOf=value=>16+(value-low)/span*(width-32);
  // Dense clusters (e.g. hundreds of timeouts at the same deadline) pack tighter instead of growing the chart:
  // each dot's lane spacing shrinks with how many dots share its neighbourhood, so the swarm never exceeds maxExtent.
  const sorted=[...page].sort((a,b)=>a.elapsed_ms-b.elapsed_ms),xs=sorted.map(r=>xOf(r.elapsed_ms)),maxExtent=64;
  let from=0,to=0;
  sorted.forEach((r,i)=>{
    while(xs[i]-xs[from]>=10)from++;
    while(to+1<xs.length&&xs[to+1]-xs[i]<10)to++;
    const crowd=Math.max(to,i)-from+1,step=Math.min(10,(2*maxExtent-10)/crowd),x=xs[i];
    let lane=0,y=0;
    while(placed.some(p=>Math.abs(p.x-x)<10&&Math.abs(p.y-y)<step)&&lane<crowd*2){lane++;y=(lane%2?1:-1)*Math.ceil(lane/2)*step;}
    placed.push({r,x,y:Math.max(-(maxExtent-5),Math.min(maxExtent-5,y)),packed:step<9});
  });
  const extent=Math.min(maxExtent,Math.max(25,...placed.map(p=>Math.abs(p.y)+10))),top=22,height=extent*2+10+top*2,mid=top+extent+5;
  const markers=values.length>=4?[['p50',quantile(.5),top-8],['p95',quantile(.95),height-4]].map(([label,value,y])=>{const x=xOf(value),anchor=x>width-120?'end':x<120?'start':'middle';return `<g class="swarm-marker ${label}"><line x1="${x.toFixed(2)}" x2="${x.toFixed(2)}" y1="${top-4}" y2="${height-top+4}"/><text x="${x.toFixed(2)}" y="${y}" text-anchor="${anchor}">${label} ${escape(ms(value))}</text></g>`;}).join(''):'';
  return `<section class="latency-viz"><div class="viz-heading"><h2>Latency</h2><span class="hint">${number(measured.length)} measured${missing?` · ${number(missing)} missing`:''}${records.length>mosaicPageSize?' · current page':''}</span></div><div class="mosaic-scroll"><svg class="latency-beeswarm" viewBox="0 0 ${width} ${height}" role="group" aria-label="Elapsed latency in milliseconds; one dot per measured request"><path d="M16 ${mid}H${width-16}" class="swarm-axis"/>${markers}${placed.map(({r,x,y,packed},i)=>`<circle cx="${x.toFixed(2)}" cy="${(mid+y).toFixed(2)}" r="4.5" class="swarm-dot ${requestStatus(r)}${packed?' packed':''}" style="--i:${i}" tabindex="${i===0?0:-1}" role="button" data-request="${escape(r.id)}" aria-label="${escape(requestLabel(r,records,undefined,positions))}"></circle>`).join('')}</svg></div><div class="axis-labels mono"><span>${ms(low)}</span><span>${ms(max)}</span></div></section>`;
}
function conditionSelection(view) {
  if(!view)return '<p class="hint">Waiting for the first test condition…</p>';
  const title=view.name.includes(view.description)||view.description==='Concurrency not recorded'?view.name:`${view.name} · ${view.description}`;
  return `<div><span class="eyebrow">${escape(conditionIdentity(view))} · ${escape(view.checkName)}</span><h3>${escape(title)}</h3><p class="hint">${escape(conditionProgress(view))}</p><p class="hint">${escape(conditionLimits(view))}</p></div><span class="condition-selection-status ${conditionStatusClass(view.status)}">${conditionStatusGlyphs[view.status] || '!'} ${escape(conditionStatusNames[view.status] || human(view.status))}</span>`;
}
function currentConditionView(views=[...viewState.conditionViews.values()]) {
  const key=env.document.activeElement?.closest?.('.condition-spot')?.dataset?.conditionKey;
  return viewState.conditionViews.get(key)||viewState.conditionViews.get(viewState.conditionHover)||views.find(view=>view.status==='running')||views.at(-1);
}
function refreshConditionSelection() {
  const view=currentConditionView(),selection=$('#condition-selection');
  for(const cell of $$('.condition-spot'))cell.classList.toggle('current',cell.dataset.conditionKey===view?.key);
  if(selection)env.patch(selection,conditionSelection(view));
}
function updateConditionFocus(spot) {
  const key=spot?.dataset?.conditionKey,view=viewState.conditionViews.get(key);
  if(!view)return;
  viewState.conditionFocus=key;
  for(const cell of $$('.condition-spot')){cell.setAttribute('tabindex',cell===spot?'0':'-1');cell.classList.toggle('current',cell===spot);}
  const selection=$('#condition-selection');if(selection)env.patch(selection,conditionSelection(view));
}
function conditionGeometry(keys) {
  let layout=viewState.conditionLayouts.get(viewState.conditionRun);
  if(!layout){layout={cells:new Map(),width:0,height:0,columns:null,round:4};viewState.conditionLayouts.set(viewState.conditionRun,layout);if(viewState.conditionLayouts.size>4)viewState.conditionLayouts.delete(viewState.conditionLayouts.keys().next().value);}
  const added=keys.filter(key=>!layout.cells.has(key));
  if(added.length){
    // Fill appended strips at the original spot size, including phantom sites
    // that bound a short final row. Existing polygons never need recomputing.
    layout.basis ||=added.length;
    for(let offset=0;offset<added.length;offset+=layout.basis){
      const batch=added.slice(offset,offset+layout.basis),strip=reticulateCells(batch.length,layout.basis),width=layout.width||strip.width,scale=width/strip.width,y=layout.height;
      // Assign execution order to centroid reading order, without changing the
      // original coat generator or any polygon once assigned to a condition.
      const rowHeight=strip.height/Math.ceil(batch.length/strip.columns),cells=strip.cells.map(points=>{
        const vertices=points.split(' ').map(pair=>pair.split(',').map(Number)),x=vertices.reduce((sum,p)=>sum+p[0],0)/vertices.length,cy=vertices.reduce((sum,p)=>sum+p[1],0)/vertices.length;
        return {points,x,row:Math.floor(cy/rowHeight)};
      }).sort((a,b)=>a.row-b.row||a.x-b.x);
      batch.forEach((key,i)=>layout.cells.set(key,cells[i].points.split(' ').map(pair=>{const [px,py]=pair.split(',').map(Number);return `${(px*scale).toFixed(2)},${(y+py*scale).toFixed(2)}`;}).join(' ')));
      layout.width=width;layout.height+=strip.height*scale;layout.columns ||=strip.columns;layout.round=strip.round;
    }
  }
  return layout;
}
// Only explicit per-condition results establish a condition verdict.
function conditionResults(report) {
  const results=new Map(),key=(target,id)=>JSON.stringify([target,id]),normalize=id=>String(id).replace(/^(consistency_c\d+_.+?)_p\d+$/,'$1').replace(/^mixed_(?:short|heavy)_(.+)_(before_output|active_stream)$/,'mixed_$1_$2');
  const result=(target,id,status)=>{if(!['pass','fail','blocked','inconclusive'].includes(status))return;const k=key(target,normalize(id)),previous=results.get(k);if(!previous||order[status]<order[previous])results.set(k,status);};
  const component=check=>{
    const metrics=check.metrics || {};
    for(const point of metrics.points||[]){result(check.target,point.id,point.status);if(point.type==='interference'){result(check.target,point.id+'.baseline',point.status);result(check.target,point.id+'.probe',point.status);}}
    for(const [scenario,row] of Object.entries(metrics.buckets || {}))result(check.target,scenario,row.status);
    for(const row of metrics.logprobs?.conditions || [])result(check.target,`consistency_c${row.level}_${row.shape}`,row.status);
    for(const [name,item] of Object.entries(metrics.cases || {}))for(const [level,row] of Object.entries(item.levels || {}))result(check.target,`stress_${name}_c${level}`,row.status);
    for(const row of metrics.conversations || [])result(check.target,`tools_${row.fixture_id}_${row.mode}`,row.status);
    for(const row of metrics.attempts || [])if(row.kind==='conversation')result(check.target,row.condition_id,row.status);
    for(const item of Object.values(metrics.scenarios || {}))component({...item,target:check.target});
  };
  for(const check of report?.checks || [])component(check);
  return {results,key};
}
function renderTests(records,{conditions=[],live=false,report=null}={}) {
  const run=source.detail?.id || report?.run_id || '';
  if(viewState.conditionRun!==run){viewState.conditionRun=run;viewState.conditionFocus=null;viewState.conditionHover=null;viewState.conditionViews.clear();viewState.conditionDialogSequence++;viewState.conditionDialog=null;$('#test-dialog')?.close?.();viewState.allRequestsOpen=false;viewState.requestStatusFilter='all';}
  if(!conditions.length)conditions=report?.conditions || Object.entries(report?.observations?.targets || {}).flatMap(([target,obs])=>(obs.conditions || []).map(item=>({...item,target})));
  const {results,key:resultKey}=conditionResults(report),defaultTarget=reportConfig(report || {}).targets?.[0]?.name || source.detail?.config?.targets?.[0]?.name || '',groups=new Map();
  for(const summary of conditions){
    const condition=summary.condition || {id:summary.condition_id,label:summary.name,check:summary.check_id};if(!condition.id||isSetupCondition(condition))continue;
    const target=summary.target ?? defaultTarget,key=JSON.stringify([target,condition.id]);groups.set(key,{key,target,condition,summary,records:[]});
  }
  // Current reports provide aggregates; legacy reports alone need a request scan.
  if(!groups.size)for(const record of records){
    const condition=conditionInfo(record,report),target=record.target ?? defaultTarget,key=JSON.stringify([target,condition.id]);
    if(isSetupCondition(condition))continue;
    if(!groups.has(key))groups.set(key,{key,target,condition,records:[]});groups.get(key).records.push(record);
  }
  viewState.conditionViews.clear();
  for(const item of groups.values()){
    const {condition,records}=item,s=item.summary || {},started=s.started ?? s.sent ?? records.length,running=live?(s.running ?? records.filter(r=>r.status==='running').length):0,completed=s.completed ?? Math.max(0,started-running),failed=s.failed ?? records.filter(r=>requestOutcome(r)==='fail').length,planned=Object.hasOwn(s,'planned')?s.planned:null,passed=records.filter(r=>requestOutcome(r)==='pass').length;
    const summary={...s,planned,planned_kind:s.planned_kind || (planned==null?'unknown':'exact'),started,running,completed,failed,not_started:s.not_started ?? (planned==null?null:Math.max(0,planned-started))};
    const status=conditionStatus(s,{live,started,completed,failed,passed,verdict:s.load_point_result?.status || results.get(resultKey(item.target,condition.id))});
    const check=summary.check_id || condition.check || 'serving',name=conditionDisplayName(condition,summary),description=conditionDescription(condition,summary),checkName=catalogTitle(check);
    viewState.conditionViews.set(item.key,{...item,summary,status,name,description,checkName,live});
  }
  const geometry=conditionGeometry([...viewState.conditionViews.keys()]),views=[...geometry.cells.keys()].map(key=>viewState.conditionViews.get(key)).filter(Boolean),counts=new Map();
  views.forEach((view,index)=>view.number=index+1);
  views.forEach(view=>counts.set(view.status,(counts.get(view.status)||0)+1));
  const orderedCounts=Object.keys(conditionStatusNames).filter(status=>counts.has(status)).map(status=>[status,counts.get(status)]);
  if(!viewState.conditionViews.has(viewState.conditionFocus))viewState.conditionFocus=(views.find(view=>view.status==='running') || views.at(-1))?.key || null;
  const focused=currentConditionView(views),countsLine=orderedCounts.map(([status,count])=>`${number(count)} ${(conditionStatusNames[status] || status).toLowerCase()}`).join(' · ');
  const cells=views.map((view,i)=>{
    const points=geometry.cells.get(view.key),css=conditionStatusClass(view.status),tooltip=`${conditionIdentity(view)} · ${view.checkName} · ${view.name} · ${view.description}\n${conditionProgress(view)}\n${conditionLimits(view)}`;
    return `<g class="condition-spot request-spot ${css}${view.key===focused?.key?' current':''}" data-live-key="condition:${escape(view.key)}" data-condition-key="${escape(view.key)}" data-condition-id="${escape(view.condition.id)}" data-state="${escape(css)}" role="button" tabindex="${view.key===viewState.conditionFocus?0:-1}" aria-label="${escape(tooltip)}"><polygon points="${points}"/><text class="spot-glyph" x="${(points.split(' ').reduce((sum,p)=>sum+Number(p.split(',')[0]),0)/points.split(' ').length).toFixed(2)}" y="${(points.split(' ').reduce((sum,p)=>sum+Number(p.split(',')[1]),0)/points.split(' ').length).toFixed(2)}" aria-hidden="true">${conditionStatusGlyphs[view.status] || '!'}</text></g>`;
  }).join('');
  return `<section class="request-viz tests-section" aria-label="Tests" data-live-key="condition-tests"><div class="viz-heading"><h2 id="tests-heading">Tests</h2><span class="mono hint condition-summary" aria-live="polite">${escape(countsLine)}</span></div>${views.length?`<div class="mosaic-scroll"><svg class="condition-mosaic" viewBox="0 0 ${geometry.width} ${geometry.height}" style="--mosaic-w:${geometry.width}px;--spot-round:${geometry.round};--condition-display-width:${views.length<=2?geometry.width+'px':'100%'}" data-columns="${geometry.columns}" role="group" aria-label="Test conditions. Arrow keys move between cells; Enter opens details.">${cells}</svg></div>`:'<p class="viz-empty">Waiting for the first test condition…</p>'}<div class="viz-footer"><div class="mosaic-legend">${orderedCounts.map(([status])=>`<span><i class="legend-dot ${conditionStatusClass(status)}"></i>${conditionStatusGlyphs[status] || '!'} ${escape(conditionStatusNames[status] || human(status))}</span>`).join('')}</div><span class="hint">${number(views.length)} test condition${views.length===1?'':'s'}</span></div><div id="condition-selection" class="condition-selection" data-live-key="condition-selection">${conditionSelection(focused)}</div></section>`;
}
function conditionDialogCounts(view) {
  const s=view.summary,plan=s.planned==null?'—':`${s.planned_kind==='upper_bound'?'up to ':''}${number(s.planned)}`;
  const p=view.condition.parameters || {},duration=s.planned_kind==='duration'||s.plan_kind==='duration'||s.duration_seconds!=null||p.duration_seconds!=null||p.window_seconds!=null||Boolean(loadPointIdentity(view.condition.id || ''));
  const note=s.planned==null?`Unknown — ${duration?'duration-based':'plan not recorded'}`:'';
  return [['Planned',plan],['Started',number(s.started)],['Running',number(s.running)],['Completed',number(s.completed)],['Failed / timed out',number(s.failed)],['Not started',number(s.not_started)]].map(([label,value])=>`<div><dt>${label}</dt><dd>${value}</dd>${label==='Planned'&&note?`<small class="hint condition-plan-reason">${escape(note)}</small>`:''}</div>`).join('');
}
function conditionRequestContext(id) {
  const d=viewState.conditionDialog,view=viewState.conditionViews.get(d?.key),row=d?.payload?.rows?.find(row=>row.request_id===id);
  if(!view||!row)return null;
  const totals=Object.values(d.payload.totals || {}).filter(value=>Number.isFinite(value)).reduce((sum,value)=>sum+value,0);
  const s=view.summary,total=s.planned_kind==='exact'&&s.planned!=null?s.planned:Math.max(s.started || 0,totals,d.filter==='all'?d.payload.total || 0:0);
  return {number:row.number,total,label:view.name,condition_id:view.condition.id,target:view.target};
}
function renderConditionDialog() {
  const dialog=$('#test-dialog'),d=viewState.conditionDialog,view=viewState.conditionViews.get(d?.key);if(!dialog||!view)return;
  const payload=d.payload,rows=payload?.rows || [],totals=payload?.totals || {},pages=payload?.pages || 1,page=d.page,total=payload?.total || 0;
  const statuses=[...new Set(['running','passed','failed','timed_out','not_started',...Object.keys(totals).filter(status=>totals[status]>0),...(d.filter!=='all'?[d.filter]:[])])];
  const focused=env.document.activeElement,inside=focused&&dialog.contains?.(focused),focusId=inside?focused.id:null,focusValue=inside&&focused.tagName==='INPUT'&&!d.clamped?focused.value:null,start=focused?.selectionStart,end=focused?.selectionEnd;
  const notSent=view.summary.not_sent ?? view.summary.not_started;
  const reasons=view.summary.reasons || (view.summary.reason?[view.summary.reason]:[]),width=payload?.number_width || Math.max(4,String(view.summary.planned || view.summary.started || 0).length);
  const showShortfall=notSent>0 && (reasons.length || !['running','waiting'].includes(view.status));
  const html=`<div class="dialog-head"><div><span class="eyebrow">${escape((conditionStatusNames[view.status] || view.status).toUpperCase())}</span><h2 id="test-title">${escape(view.name)}</h2><p class="hint">${escape(view.checkName)} · ${escape(view.description)}${view.target?` · ${escape(view.target)}`:''}</p></div><button type="button" class="button ghost" data-condition-action="close" aria-label="Close test details">×</button></div><div class="dialog-body"><dl class="metrics-grid condition-counts">${conditionDialogCounts(view)}</dl><p class="hint condition-effective-limits">${escape(conditionLimits(view))}</p><details class="condition-plan-identity"><summary>${escape(conditionIdentity(view))} · plan identity</summary><p>${escape(view.summary.name || view.condition.label || view.name)}</p><code>${escape(view.condition.id)}</code><p class="hint">Each configured workload, traffic pattern and level is a separate condition.</p></details>${showShortfall?`<p class="hint condition-shortfall">${number(notSent)} not sent</p>`:''}${reasons.length?`<p class="hint">${escape(reasons.join(' · '))}</p>`:''}<div class="request-tools"><h3>Requests</h3><label>Status <select id="condition-filter" aria-label="Request status">${requestFilterOptions(d.filter,statuses)}</select></label><label>Rows <select id="condition-page-size" aria-label="Rows per page">${[10,25,50].map(size=>`<option value="${size}"${size===d.size?' selected':''}>${size}</option>`).join('')}</select></label></div>${d.error?`<p class="notice warning" role="status">${escape(d.error)}</p>`:''}<div class="request-table-scroll"><table class="request-table" aria-label="Requests in this test"><thead><tr><th>Request</th><th>Status</th><th>Result</th></tr></thead><tbody>${rows.length?rows.map(row=>`<tr data-live-key="condition-request:${row.number}"><td>${row.request_id?`<button type="button" class="text-button request-link" data-condition-request="${escape(row.request_id)}">#${String(row.number).padStart(width,'0')}</button>`:`<span class="mono">#${String(row.number).padStart(width,'0')}</span>`}</td><td><span class="condition-request-state ${conditionStatusClass(row.status)}">${conditionStatusGlyphs[row.status] || '!'} ${escape(conditionStatusNames[row.status] || human(row.status))}</span></td><td>${escape(row.result_text)}</td></tr>`).join(''):`<tr><td colspan="3" class="empty-requests">${d.error?escape(d.error):!payload?'Loading requests…':d.filter!=='all'?'No requests match this status':'No requests recorded.'}</td></tr>`}</tbody></table></div><div class="request-pagination"><span class="hint" aria-live="polite">${payload?`${number(payload.range_start)}–${number(payload.range_end)} of ${number(total)} requests`:'Loading request page…'}</span><div class="page-controls"><button type="button" class="button ghost" data-condition-action="first" aria-label="First page"${page<=1?' disabled':''}>«</button><button type="button" class="button ghost" data-condition-action="prev" aria-label="Previous page"${page<=1?' disabled':''}>‹</button><label>Page <input id="condition-page-number" type="number" min="1" max="${pages}" value="${page}" aria-label="Page number"></label><span class="hint">of ${number(pages)}</span><button type="button" class="button ghost" data-condition-action="go">Go</button><button type="button" class="button ghost" data-condition-action="next" aria-label="Next page"${page>=pages?' disabled':''}>›</button><button type="button" class="button ghost" data-condition-action="last" aria-label="Last page"${page>=pages?' disabled':''}>»</button></div></div><p id="condition-page-error" class="hint" role="status">${escape(d.validation || '')}</p></div><div class="dialog-footer"><button type="button" class="button primary" data-condition-action="close">Back to tests</button></div>`;
  env.patch(dialog,html);
  // Native controls retain their values and caret while live patches update rows.
  const filter=$('#condition-filter'),size=$('#condition-page-size'),pageInput=$('#condition-page-number');if(filter)filter.value=d.filter;if(size)size.value=String(d.size);if(d.clamped&&pageInput)pageInput.value=String(d.page);
  if(focusId){const next=$('#'+focusId);if(next){if(focusValue!==null)next.value=focusValue;next.focus?.({preventScroll:true});if(start!=null&&next.type!=='number')next.setSelectionRange?.(start,end);}}
  d.clamped=false;
}
async function refreshConditionDialog({force=false}={}) {
  const d=viewState.conditionDialog,view=viewState.conditionViews.get(d?.key),dialog=$('#test-dialog');if(!d||!view||!dialog?.open)return;
  renderConditionDialog();
  if(d.pending){if(force)d.again=true;return;}
  if(!force&&env.now()-(d.updatedAt || 0)<300)return;
  const query=()=>({conditionId:view.condition.id,target:view.target,status:d.filter,page:d.page,pageSize:d.size}),signature=JSON.stringify(query()),sequence=++viewState.conditionDialogSequence,run=source.detail?.id;
  d.pending=true;d.error=null;
  try{
    const payload=await data.loadConditionRequests(JSON.parse(signature));
    if(viewState.conditionDialog!==d||viewState.conditionDialogSequence!==sequence||run!==source.detail?.id)return;
    const current=JSON.stringify(query());
    if(current!==signature){d.again=true;return;}
    d.payload=payload;d.clamped=payload.page!==d.page;d.page=payload.page;d.updatedAt=env.now();
    if(payload.aggregate){const aggregate=payload.aggregate,currentView=viewState.conditionViews.get(d.key);if(currentView){currentView.summary={...currentView.summary,...aggregate};currentView.status=conditionStatus(aggregate,{live:currentView.live});}}
    renderConditionDialog();
  }catch(error){if(viewState.conditionDialog===d){d.error=`Could not load requests: ${error.message || error}`;renderConditionDialog();}}
  finally{d.pending=false;if(viewState.conditionDialog===d&&d.again){d.again=false;refreshConditionDialog({force:true});}}
}
function openConditionDialog(key,{filter='all'}={}) {
  const dialog=$('#test-dialog');if(!dialog||!viewState.conditionViews.has(key))return;
  viewState.conditionDialogSequence++;viewState.conditionDialog={key,page:1,size:10,filter,payload:null,updatedAt:0};viewState.conditionFocus=key;
  renderConditionDialog();if(!dialog.open)dialog.showModal();refreshConditionDialog({force:true});
}
function conditionDialogClosed({reveal=true}={}) {
  const key=viewState.conditionDialog?.key;viewState.conditionDialogSequence++;viewState.conditionDialog=null;
  if(reveal&&source.reportRouteActive&&viewState.reportView.id===source.detail?.id&&viewState.reportView.tab==='performance')chooseReportTab('results');
  const spot=$$('.condition-spot').find(node=>node.dataset.conditionKey===key);if(reveal){const disclosure=spot?.closest('details');if(disclosure)disclosure.open=true;}spot?.focus?.({preventScroll:true});
}
function closeConditionDialog(options) {const dialog=$('#test-dialog');if(dialog?.open)dialog.close();conditionDialogClosed(options);}
function jumpConditionPage() {
  const d=viewState.conditionDialog;if(!d)return;
  const pages=d.payload?.pages || 1,value=$('#condition-page-number')?.value,page=Number(value);
  if(!value||!Number.isInteger(page)||page<1||page>pages){d.validation=`Enter a page from 1 to ${pages}.`;renderConditionDialog();return;}
  d.page=page;d.validation='';refreshConditionDialog({force:true});
}
function handleConditionClick(event) {
  const spot=event.target.closest?.('.condition-spot');if(spot){updateConditionFocus(spot);openConditionDialog(spot.dataset.conditionKey);return true;}
  const request=event.target.closest?.('[data-condition-request]');if(request){openRequest(request.dataset.conditionRequest);return true;}
  const action=event.target.closest?.('[data-condition-action]');if(!action||!viewState.conditionDialog)return false;
  const d=viewState.conditionDialog,pages=d.payload?.pages || 1,name=action.dataset.conditionAction;
  if(name==='close'){closeConditionDialog();return true;}
  if(name==='go'){jumpConditionPage();return true;}
  else d.page=name==='first'?1:name==='last'?pages:name==='prev'?Math.max(1,d.page-1):Math.min(pages,d.page+1);
  d.validation='';refreshConditionDialog({force:true});return true;
}
function handleConditionChange(event) {
  if(!viewState.conditionDialog)return false;
  if(event.target.id==='condition-filter'){viewState.conditionDialog.filter=event.target.value;viewState.conditionDialog.page=1;}
  else if(event.target.id==='condition-page-size'){const size=Number(event.target.value);if(![10,25,50].includes(size))return true;viewState.conditionDialog.size=size;viewState.conditionDialog.page=1;}
  else return false;
  const pageInput=$('#condition-page-number');if(pageInput)pageInput.value=String(viewState.conditionDialog.page);
  viewState.conditionDialog.validation='';refreshConditionDialog({force:true});return true;
}
function handleConditionKeydown(event) {
  const spot=event.target.closest?.('.condition-spot');
  if(spot){
    if(['Enter',' '].includes(event.key)){event.preventDefault();openConditionDialog(spot.dataset.conditionKey);return true;}
    const spots=$$('.condition-spot'),index=spots.indexOf(spot),columns=Number(spot.closest('svg')?.dataset.columns || 1),delta={ArrowLeft:-1,ArrowRight:1,ArrowUp:-columns,ArrowDown:columns}[event.key];
    if(delta!==undefined||['Home','End'].includes(event.key)){event.preventDefault();const next=spots[event.key==='Home'?0:event.key==='End'?spots.length-1:Math.max(0,Math.min(spots.length-1,index+delta))];updateConditionFocus(next);next?.focus?.({preventScroll:true});return true;}
  }
  if(viewState.conditionDialog&&event.key==='Escape'&&$('#test-dialog')?.open&&!$('#request-dialog')?.open){event.preventDefault();closeConditionDialog();return true;}
  if(viewState.conditionDialog&&event.key==='Enter'&&event.target.id==='condition-page-number'){event.preventDefault();jumpConditionPage();return true;}
  return false;
}
function syncAllRequestsFilter() {
  const filter=$('#all-requests-filter');if(filter)filter.value=viewState.requestStatusFilter || 'all';
}
function filterAllRequests(status) {
  viewState.requestStatusFilter=status;viewState.mosaicPage=0;viewState.mosaicFollow=status==='all';viewState.allRequestsOpen=true;
  env.rerender();const requests=$('.all-requests');if(requests)requests.open=true;
  $('#all-requests-filter')?.focus?.({preventScroll:true});
}
function focusMosaicStart() {
  const spot=$('.request-mosaic [tabindex="0"]');viewState.mosaicAutoFocus=spot?.dataset?.liveSlot;spot?.focus({preventScroll:true});
}
// Keeping applies to run folders: a page without a keepRun action (a report file on its own) offers none.
function keepButton() {if(!actions.keepRun)return '';return `<button type="button" class="button small" data-action="keep-run"${source.keepPending(source.detail.id)?' disabled aria-busy="true"':''} aria-pressed="${Boolean(source.detail.kept)}">${source.detail.kept?'Kept — protected from cleanup':'Keep run'}</button>`;}
function renderGuidance(report,detail) {
  if(userStopped(report)){
    const counted=countedRequests(report,detail),planned=source.plannedRequests(detail);
    if(counted==null)return '<p class="result-guidance">Partial results below.</p>';
    return `<p class="result-guidance">${planned==null?`${number(counted)} requests counted`:`${number(counted)} of ${number(planned)} planned requests counted`}. Partial results below.</p>`;
  }
  // Under the headline, the same thing the headline is about: the checks it counts, or the one it names.
  const named=headlineDetail(report),reason=runIssues(report)[0];
  const raw=named || reportSummary(report) || report.abort_reason || reason?.summary || resultGuidance(report),text=named?{summary:named,rest:''}:shortReason(raw);
  const stopped=Object.entries(report.observations?.target_abort_reasons||{}).filter(([,item])=>typeof item==='string'&&item&&item!==report.abort_reason).map(([target,item])=>`Target stopped: ${target} — ${item}`);
  const savedSummary=named?reportSummary(report):'';
  const cancelled=report.abort_reason==='run cancelled';  // the bare "Stopped" headline: the line under it says why
  const extra=[text.rest,savedSummary,report.abort_reason&&!cancelled&&!raw.includes(report.abort_reason)&&!savedSummary.includes(report.abort_reason)?`Run stopped: ${report.abort_reason}`:'',...stopped].filter(Boolean);
  if(text.summary===mainFinding(report))text.summary='';  // the headline already says it (a connection failure)
  if(cancelled&&text.summary.replace(/\.+$/,'').toLowerCase()===report.abort_reason)text.summary='';  // only the reason itself: say it once
  if(cancelled&&!text.summary.toLowerCase().includes(report.abort_reason))text.summary=`Stopped: ${report.abort_reason}.${text.summary?` ${text.summary}`:''}`;
  return `${text.summary?`<p class="result-guidance">${escape(text.summary)}</p>`:''}${extra.length?`<details class="finding-reason"><summary>Details</summary>${extra.map(part=>`<p>${escape(part)}</p>`).join('')}</details>`:''}`;
}
const reportSections=[['overview','Performance overview',null],['scenarios','By scenario',null],['timing','Request timing',null],['throughput','Throughput & capacity','throughput_capacity'],['delivery','Load delivery','delivery'],['outcomes','Outcomes & quality','outcomes'],['tokens','Workload & tokens','token_accounting'],['effects','Conversations & workload effects','conversations'],['server','Server observations','server'],['baseline','Baseline comparison','baseline']];
const reportResultSections=[['comparison','Baseline comparison'],['acceptance','Pass / fail','comparison'],['answer-changes','Per-question changes','comparison'],['load-acceptance','Tested load acceptance','comparison'],...comparisonSections.map(([id,label])=>[id,label,'comparison']),['checks','Checks & evidence'],['configuration','Run configuration'],['requests','All requests'],['resources','Peak memory (RAM)']];
function reportRoute(hash=env.location===undefined?'':env.location.hash) {
  const request=hash.match(/^#runs\/([^/]+)\/requests\/([^/]+)$/);
  if(request){try{return {id:decodeURIComponent(request[1]),tab:'results',section:null,requestId:decodeURIComponent(request[2])};}catch{return null;}}
  const match=hash.match(/^#runs\/([^/]+)(?:\/(performance|results)(?:\/([^/]+))?)?$/);
  if(!match)return null;
  const tab=match[2]||null,section=match[3]||null;
  const sections=tab==='performance'?reportSections:reportResultSections;
  if(section&&!(tab==='results'&&section==='baseline')&&!sections.some(([id])=>id===section))return null;
  try{return {id:decodeURIComponent(match[1]),tab,section};}catch{return null;}
}
function reportRouteKey(hash=env.location===undefined?'':env.location.hash){const r=reportRoute(hash);return r?`run:${r.id}`:`hash:${hash}`;}
function reportToken(){return {id:source.detail?.id??null,version:source.routeVersion,key:reportRouteKey()};}
function reportStillShown(t){return Boolean(t.id)&&source.reportRouteActive&&source.detail?.id===t.id&&reportRouteKey()===t.key;}
function sameReportVisit(t){return t.version===source.routeVersion&&reportStillShown(t);}
function resetPerformance() {
  const view=viewState.reportView;
  view.performance=null;
  view.error='';
  view.pending=false;
  view.again=false;
  view.lastFetch=0;
  view.sequence++;
}
function syncReportView() {
  const d=source.detail;if(!d)return;
  if(viewState.reportView.id!==d.id){
    const route=reportRoute(),tab=route?.id===d.id?route.tab:null;
    viewState.reportView={id:d.id,tab:tab||'results',explicit:!!tab,wasLive:activeState(d),terminalSwitch:false,performance:null,target:null,window:null,error:'',pending:false,again:false,sequence:viewState.reportView.sequence+1,lastFetch:0};
  }
  if(viewState.reportView.wasLive&&!activeState(d)&&!viewState.reportView.terminalSwitch){
    viewState.reportView.terminalSwitch=true;env.guardHeroActions({id:d.id,until:env.now()+600});
    resetPerformance();
    viewState.reportView.target=null;viewState.reportView.window=null;
    if(!viewState.reportView.explicit){viewState.reportView.tab='results';replaceReportAnchor();}
    announceRunComplete(d);
  }
  if(d.report?.performance&&!viewState.reportView.target&&!viewState.reportView.window)viewState.reportView.performance=d.report.performance;
  updateReportSections();
}
function announceRunComplete(detail) {
  if(viewState.announcedRuns.has(detail.id))return;viewState.announcedRuns.add(detail.id);
  let region=$('#run-announcement');
  if(!region&&env.document.createElement&&env.document.body){region=env.document.createElement('div');region.id='run-announcement';region.setAttribute('id','run-announcement');region.setAttribute('class','sr-only');region.setAttribute('aria-live','polite');env.document.body.insertBefore(region,null);}
  if(region)region.textContent=`Run complete. ${detail.report?mainFinding(detail.report):'Partial results saved.'}`;
}
function replaceReportAnchor() {
  if(env.location===undefined)return;
  if(reportRoute()?.id!==viewState.reportView.id)return;
  const hash=`${linkRun(viewState.reportView.id)}/${viewState.reportView.tab}`;
  // Replacing an automatic default must not add a browser-history entry or count as a user choice.
  if(env.history!==undefined&&env.history.replaceState)env.history.replaceState(null,'',hash);
}
function chooseReportTab(tab,{focus=false,anchor=true}={}) {
  if(!['performance','results'].includes(tab)||!source.detail)return;
  syncReportView();viewState.reportView.tab=tab;viewState.reportView.explicit=true;
  env.rerender();
  if(tab==='performance')loadPerformance({force:true});
  if(anchor&&env.location!==undefined)env.location.hash=`${linkRun(source.detail.id)}/${tab}`;
  if(focus)$(`#tab-${tab}`)?.focus({preventScroll:true});
}
function resultsSections() {
  const report=source.detail?.report;if(!report?.baseline)return [];
  const rows=(report.baseline.targets||[]).flatMap(t=>[...(t.comparisons||[]),...comparisonOutputs(t)]);
  return reportResultSections.filter(([id])=>{
    if(id==='answer-changes')return report.baseline.targets?.some(target=>target.answer_changes)||report.baseline.baseline_only_answer_changes?.length;
    if(id==='load-acceptance')return report.baseline.targets?.some(target=>target.load_test||target.load_exclusions?.length);
    if(comparisonSections.some(([section])=>section===id))return rows.some(row=>comparisonCategory(row)===id);
    return true;
  });
}
function renderResultsJump() {
  const sections=resultsSections();if(!sections.length)return '';
  const selected=reportRoute()?.section||'comparison';
  return `<nav class="results-jump" aria-label="Result sections"><label for="results-section-jump">Jump to section</label><select id="results-section-jump">${sections.map(([id,label,parent])=>`<option value="${id}" ${selected===id?'selected':''}>${parent?'↳ ':''}${escape(label)}</option>`).join('')}</select></nav>`;
}
function scrollReportSection(section,tab=viewState.reportView.tab){
  const panel=$(`#report-${tab}`);if(!panel)return;
  const node=tab==='results'&&section==='comparison'?$('#report-baseline-reference',panel):$(`#${tab==='results'?'results':'performance'}-${section}`,panel);
  const disclosure=node?.closest('details')||node?.querySelector('details.report-reference')||node?.querySelector('details.run-diagnostics');if(disclosure)disclosure.open=true;
  node?.scrollIntoView?.({block:'start'});
}
function updateReportSections() {
  const rail=$('#report-sections');if(!rail)return;
  const sections=viewState.reportView.tab==='performance'?reportSections.map(([id,label])=>[id,label]):resultsSections();
  rail.hidden=!source.reportRouteActive||!source.detail||!sections.length;
  if(rail.hidden){rail.innerHTML='';return;}
  const link=([id,label])=>`<a href="${linkRun(source.detail.id)}/${viewState.reportView.tab}/${id}" data-report-section="${id}" data-report-section-tab="${viewState.reportView.tab}">${escape(label)}</a>`;
  if(!rail.hidden)env.patch(rail,`<h2>This report</h2><nav aria-label="This report"><ul class="report-section-list">${sections.filter(([, ,parent])=>!parent).map(section=>{
    const children=sections.filter(([, ,parent])=>parent===section[0]);
    return `<li>${link(section)}${children.length?`<ul aria-label="${escape(section[1])} sections">${children.map(child=>`<li>${link(child)}</li>`).join('')}</ul>`:''}</li>`;
  }).join('')}</ul></nav>`);
}
function selectedPerformance() {
  const data=viewState.reportView.performance,target=data?.targets?.find(item=>item.target===(viewState.reportView.target||data.selected_target||data.default_target))||data?.targets?.[0];
  const windowId=viewState.reportView.window||target?.selected_window||target?.default_window;
  return {data,target,window:target?.windows?.find(item=>item.id===windowId),summary:target?.summaries?.[windowId]};
}
function syncPerformanceSelection() {
  const {target,window}=selectedPerformance();
  // Patching option attributes does not reset a select's live selection.
  const targetValue=viewState.reportView.pending&&viewState.reportView.target?viewState.reportView.target:target?.target;
  for(const [id,value] of [['performance-target',targetValue],['performance-window',window?.id]]){
    const select=$('#'+id);if(select&&value!=null)select.value=value;
  }
}
function renderPreparation(detail=source.detail,placement='all') {
  const snapshots=new Map(),observations=detail?.report?.observations?.targets || {};
  const remember=item=>{const key=JSON.stringify([item.target || '',item.scenario || item.step || '']);snapshots.delete(key);snapshots.set(key,{...item,key});};
  for(const [target,observation] of Object.entries(observations))for(const [scenario,item] of Object.entries(observation.preparations || {}))remember({target,scenario,...item});
  for(const event of [...(detail?.events || []),detail?.progress || {}])if(event.preparation)remember({target:event.target,scenario:event.scenario,...event.preparation});
  for(const item of detail?.live_preparations || [])remember(item);
  for(const [target,observation] of Object.entries(observations))if(observation.preparation)remember({target,...observation.preparation});
  if(!snapshots.size)return '';
  const current=new Map();for(const item of snapshots.values())current.set(item.target || '',item);
  const optional=item=>['runtime_metrics_discovery','performance_evidence_probe'].includes(item.scenario);
  const earlier=[...snapshots.values()].filter(item=>current.get(item.target || '')!==item&&(!optional(item)||(item.scenario==='performance_evidence_probe'&&item.status==='unavailable'))&&(item.builtin||item.estimated||['failed','unavailable','cancelled'].includes(item.status)));
  const clocks=viewState.preparationClocks?.id===detail.id?viewState.preparationClocks.values:new Map();viewState.preparationClocks={id:detail.id,values:clocks};
  const notices=new Set();
  return [...current.values(),...earlier].filter(item=>{
    if((placement==='coverage'&&!optional(item))||(placement==='workload'&&optional(item)))return false;
    if(item.status!=='completed'||!(item.builtin||item.estimated)||!item.reason)return true;
    const key=JSON.stringify([item.target || '',Boolean(item.builtin),Boolean(item.estimated),item.reason]);
    if(notices.has(key))return false;notices.add(key);return true;
  }).map(item=>{
    const running=item.status==='running'&&activeState(detail),key=JSON.stringify([item.target,item.step,item.started_elapsed_seconds]),sample=Number(item.elapsed_seconds || 0),previous=clocks.get(key);
    if(!previous||sample!==previous.sample)clocks.set(key,{sample,at:env.now()});
    const clock=clocks.get(key),seconds=sample+(running?(env.now()-clock.at)/1000:0),status=running?'running':item.status==='running'?'cancelled':item.status;
    const label={running:'Preparing test traffic',completed:item.builtin?'Preparation complete · built-in tokenizer':item.estimated?'Preparation complete · estimated input size':'Preparation complete',failed:'Preparation failed',unavailable:optional(item)?'Optional measurements unavailable':'Preparation unavailable',cancelled:'Preparation stopped'}[status] || 'Preparation';
    const optionalEvidence=optional(item);
    const scope=item.scenario==='context_preparation'?catalogTitle('context'):item.scenario?.startsWith('load_preparation_')?catalogTitle('load'):item.scenario?.startsWith('prefill_preparation_')?catalogTitle('prefill'):'';
    const execution=optionalEvidence?(running?'Checking optional measurement support before continuing test traffic.':status==='completed'?'Supported measurements are available.':'Unsupported measurements stay unknown; this does not establish a workload failure.'):running?'Test traffic for this preparation has not started.':['failed','unavailable','cancelled'].includes(status)?'The affected test traffic did not run.':'';
    if(!activeState(detail)&&status==='completed'&&!item.estimated)return `<details class="preparation-status"><summary>${escape(label)}</summary><p>${escape(item.reason || human(item.step || 'Workload ready'))} · ${elapsed(seconds)}</p></details>`;
    return `<section class="run-preparation" data-live-key="preparation:${escape(item.key)}" data-status="${escape(status)}" role="status"><div><span class="eyebrow">${current.get(item.target || '')===item?'Preparation':'Earlier preparation'}${item.target?` · ${escape(item.target)}`:''}${scope?` · ${escape(scope)}`:''}</span><h2>${escape(label)}</h2><p>${escape(human(item.step || 'Preparing workload'))}</p>${item.reason?`<p>${escape(item.reason)}</p>`:''}${execution?`<p class="hint">${execution}</p>`:''}</div><span class="preparation-elapsed" aria-label="Preparation elapsed">${elapsed(seconds)}</span></section>`;
  }).join('');
}
function renderReportToolbar({preparation='all'}={}) {
  const {data,target,window}=selectedPerformance();
  return `${renderPreparation(source.detail,preparation)}${renderTimeoutWarnings(source.detail)}<div class="report-toolbar" data-live-key="report-toolbar"><div class="result-tabs" role="tablist" aria-label="Run report">${[['results','Results'],['performance','Performance']].map(([tab,label])=>`<button role="tab" id="tab-${tab}" aria-selected="${viewState.reportView.tab===tab}" tabindex="${viewState.reportView.tab===tab?0:-1}" aria-controls="report-${tab}" class="${viewState.reportView.tab===tab?'selected':''}" data-report-tab="${tab}">${label}</button>`).join('')}</div><div class="report-measurement" ${viewState.reportView.tab==='performance'?'':'hidden'}>${(data?.available_targets?.length||0)>1?`<label>Target <select id="performance-target">${data.available_targets.map(item=>`<option value="${escape(item.target)}" ${target?.target===item.target?'selected':''}>${escape(item.identity?.model||item.target)} · ${escape(item.target)}</option>`).join('')}</select></label>`:''}<label>Measurement <select id="performance-window" ${!target||viewState.reportView.pending?'disabled':''}>${performanceWindowOptions(target,window)}</select></label></div></div>`;
}
// Presentation uses the selected backend summary. Only scales and drawing are reduced here.
function observePerformanceCharts() {
  if(env.ResizeObserver===undefined)return;
  if(!viewState.performanceResizeObserver)viewState.performanceResizeObserver=new env.ResizeObserver(entries=>{
    if(!source.reportRouteActive)return;
    let changed=false;
    for(const entry of entries){const id=entry.target.dataset.performanceChart,width=Math.round(entry.contentRect.width);if(width>=240&&Math.abs((viewState.performanceChartWidths.get(id)||900)-width)>1){viewState.performanceChartWidths.set(id,width);changed=true;}}
    if(changed&&viewState.reportView.tab==='performance'&&source.detail)env.rerender();
  });
  viewState.performanceResizeObserver.disconnect();
  for(const chart of $$('[data-performance-chart]'))viewState.performanceResizeObserver.observe(chart);
}
function performanceDistributions(summary,keys,title,{showNote=true}={}) {
  const rows=keys.map(key=>summary.distributions?.[key]).filter(Boolean);
  return `<details class="performance-distributions"><summary>${escape(title)}</summary><p class="hint">${escape(selectedPerformance().data?.percentile_convention||'Percentile convention was not recorded.')}</p>${showNote?performanceAvailabilityNote(rows,summary.availability):''}<div class="performance-distribution-scroll"><table><thead><tr><th>Metric / unit</th><th>n</th>${['Mean','Min','Median','P90','P95','P99','Max'].map(label=>`<th>${label}</th>`).join('')}</tr></thead><tbody>${rows.map(metric=>{const value=metric.value;const shared=performanceSharesAvailability(metric,summary.availability);return `<tr><th scope="row">${escape(metric.label)}<small>${escape(metric.unit)} · ${escape(metric.source)}</small></th>${value?`<td>${number(value.n)}</td>${['mean','min','median','p90','p95','p99','max'].map(key=>`<td>${performanceNumber(value[key])}</td>`).join('')}`:`<td colspan="8">— · ${escape(metricStateLabel(metric.state))}${shared?'':`. ${escape(metric.full_reason||metric.reason||'')} ${escape(metric.full_action||metric.action||'')}`}</td>`}</tr>`;}).join('')||'<tr><td colspan="9">No distributions were recorded for this scope.</td></tr>'}</tbody></table></div></details>`;
}
// Whole-run measurements per scenario (the window selection does not apply).
function renderScenarioMeasurements(report) {
  const rows=report?.scenario_measurements;
  if(!Array.isArray(rows))return '<p class="hint">No measurements available for this selection.</p>';
  const multiple=new Set(rows.map(row=>row.target)).size>1;
  const head=(label,unit='')=>`<th scope="col">${escape(label)}${unit?`<small>${escape(unit)}</small>`:''}</th>`;
  const measured=value=>`<td>${performanceNumber(value)}</td>`,count=value=>`<td>${value==null?'—':number(value)}</td>`;
  const pace=row=>`<td>${row.generation_pace_samples?`${performanceNumber(row.generation_pace_p50)}${row.generation_pace_samples!==row.valid?` <small>n=${number(row.generation_pace_samples)}</small>`:''}`:'—'}</td>`;
  const correct=row=>`<td>${row.scored?`${number(row.scored_correct)} / ${number(row.scored)}`:'—'}</td>`;
  const header=[head('Scenario'),head('Requests'),head('Valid'),head('Errors'),head('Timeouts'),head('Cancelled'),head('Latency p50','ms'),head('Latency p95','ms'),head('First output p50','ms'),head('Generation pace p50','tok/s · estimate'),head('End-to-end p50','tok/s'),head('Correct')].join('');
  return `<div class="performance-distribution-scroll performance-scenario-table"><table><thead><tr>${header}</tr></thead><tbody>${rows.map(row=>`<tr><th scope="row">${escape(row.label)}${multiple?`<small>${escape(row.target)}</small>`:''}</th>${count(row.requests)}${count(row.valid)}${count(row.errors)}${count(row.timeouts)}${count(row.cancelled)}${measured(row.latency_p50_ms)}${measured(row.latency_p95_ms)}${measured(row.first_output_p50_ms)}${pace(row)}${measured(row.end_to_end_p50)}${correct(row)}</tr>`).join('')||'<tr><td colspan="12">No requests were recorded.</td></tr>'}</tbody></table></div>`;
}
const scenarioHelp='Each scenario\'s requests across the whole run, not the selected window. Generation pace is estimated from streamed chunks and needs at least one streamed answer; n is how many answers it is based on. Small samples do not establish tail latency.';
function scenarioSection() {return performanceSection('scenarios','By scenario','',renderScenarioMeasurements(source.detail?.report),{help:scenarioHelp});}
function performanceSection(id,label,note,body,{help=''}={}) {
  const index=reportSections.findIndex(section=>section[0]===id)+1;
  return `<section id="performance-${id}" class="performance-section"><div class="performance-section-head"><h2><span class="section-number">${String(index).padStart(2,'0')}</span> ${escape(label)}${help?infoHelp(`performance_${id}`,label,help):''}</h2>${help?'':`<p>${escape(note)}</p>`}</div>${body}</section>`;
}
function performancePlotView(id) {
  if(!viewState.performancePlotViews.has(id))viewState.performancePlotViews.set(id,{hidden:new Set(),index:null,zoom:'all'});
  return viewState.performancePlotViews.get(id);
}
function lmcachePanel(rows) {
  if(!rows.some(row=>'lmcache_restore' in row))return '';
  const error=rows.find(row=>row.lmcache_error)?.lmcache_error;
  if(error)return `<div class="lmcache-evidence">${notice(error,'warning')}</div>`;
  const matched=rows.map(row=>row.lmcache_restore).filter(Boolean);
  const partial=rows.map(row=>row.lmcache_partial).filter(Boolean);
  const missing=rows.length-matched.length-partial.length;
  const skipped=rows.find(row=>row.lmcache_skipped_lines)?.lmcache_skipped_lines;
  const help='The engine hit is the count vLLM reported at the lookup, or the tokens before the retrieval if vLLM cached more while the request waited. A retrieval starts at a whole chunk, so vLLM may have held more than that. Those counts say at least. LMCache retrieves whole chunks, so a retrieval can repeat tokens the engine already held. L1 and L2 add up to the retrieved tokens. An L2 hit alone cannot prove a physical disk read. Only fully matched requests are included in the table.';
  let body=`<h3 class="performance-table-heading">LMCache restore evidence · selected requests ${infoHelp('lmcache-restore','LMCache restore evidence',help)}</h3>
    <p class="performance-caption">Matched ${number(matched.length)} of ${number(rows.length)} requests in full.
    Partial: ${number(partial.length)}. Unavailable: ${number(missing)}.
    Select a point on the cached-token chart to inspect one request.</p>`;
  if(skipped)body+=notice(`${counted(skipped,'line')} in the LMCache event file could not be read. Requests recorded there may be missing evidence.`,'warning');
  if(partial.length){
    const hints=partial.reduce((total,x)=>total+x.engine_hint_tokens,0);
    const unknown=partial.reduce((total,x)=>total+x.unattributed_tokens,0);
    body+=`<p class="hint">For the ${number(partial.length)} partial requests, the API reported ${number(hints+unknown)} cached tokens.
      The engine hints cover ${number(hints)}. The source of the remaining ${number(unknown)} is unknown.</p>`;
  }
  if(matched.length){
    const columns=[['engine_tokens','Engine hit'],['retrieved_tokens','Retrieved from LMCache'],
      ['overlap_tokens','In both'],['l1_tokens','From L1'],['l2_tokens','From L2']];
    const grew=matched.some(row=>row.engine_grew),least=key=>grew&&['engine_tokens','overlap_tokens'].includes(key)?'at least ':'';
    const sum=key=>matched.reduce((total,row)=>total+(row[key]??0),0);
    body+=`<div class="metric-table"><table aria-label="Fully matched requests in tokens">
      <thead><tr>${columns.map(([,label])=>`<th scope="col">${label}</th>`).join('')}</tr></thead>
      <tbody><tr>${columns.map(([key])=>`<td>${matched.some(row=>row[key]!=null)?least(key)+number(sum(key))+' tokens':'—'}</td>`).join('')}</tr></tbody>
      </table></div><p class="performance-caption">Cached tokens = engine hit + retrieved − in both, minus one for each request where vLLM recomputes the last prompt token.
      A dash means no matching retrieval.</p>`;
  }
  return `<div class="lmcache-evidence">${body}</div>`;
}

function lmcacheInspection(row) {
  if(row.lmcache_error)return ' · '+row.lmcache_error;
  const hit=row.lmcache_restore, partial=row.lmcache_partial;
  if(hit){
    const least=hit.engine_grew?'at least ':'';
    const retrieval=hit.retrieved_tokens==null?'no matching retrieval'
      :`retrieved from LMCache ${number(hit.retrieved_tokens)} (L1 ${number(hit.l1_tokens)}, L2 ${number(hit.l2_tokens)}), in both ${least}${number(hit.overlap_tokens)}`;
    return ` · LMCache evidence in tokens: engine hit ${least}${number(hit.engine_tokens)}, ${retrieval}`;
  }
  if(partial)return ` · Engine hint: ${number(partial.engine_hint_tokens)} tokens. Source unknown for ${number(partial.unattributed_tokens)} tokens.`;
  const reasons={
    missing_usage:'The API did not report token usage.',
    ambiguous_session:'The request ID or session is ambiguous.',
    missing_lookup:'No matching lookup was found.',
    invalid_window:'Event times do not match the request.',
    incomplete_retrieval:'A retrieval started without a matching completion.',
    inconsistent_counts:'Token counts disagree or are incomplete.',
  };
  return ' · LMCache evidence unavailable. '+(reasons[row.lmcache_unavailable]||'No unique match.');
}

function renderPerformanceLineChart(id,title,caption,rows,series,{step=false,stages=[],bounds=null,controls='',xlabel='Request number · dispatch order',ylabel='seconds'}={}) {
  const restore=id==='cached'?lmcachePanel(rows):'';
  const view=performancePlotView(id),prepared=series.map(item=>({...item,points:rows.map((row,index)=>({x:row.x??row.number,y:item.value?item.value(row):row.values?.[item.key],row,index})).filter(point=>finitePerformance(point.x)&&finitePerformance(point.y)).map(point=>({...point,y:point.y*(item.scale??1)}))}));
  if(!prepared.some(item=>item.points.length))return `<article class="performance-plot performance-chart-empty"><h3>${escape(title)}</h3><p class="hint">${escape(id==='cached'?'No cached prompt usage was reported in this window.':id==='size'?'No input or answer token counts were reported in this window.':'No eligible timestamped observations were recorded in this window.')}</p></article>`+restore;
  let xmin=bounds?.[0]??Infinity,xmax=bounds?.[1]??-Infinity;
  if(!bounds)for(const item of prepared)for(const point of item.points){xmin=Math.min(xmin,point.x);xmax=Math.max(xmax,point.x);}
  const visiblePoints=points=>{
    if(!bounds)return points;
    const left=points.filter(point=>point.x<xmin).at(-1),selected=points.filter(point=>point.x>=xmin&&point.x<=xmax);
    if(left)selected.unshift({...left,x:xmin});
    if(step&&selected.length&&selected.at(-1).x<xmax)selected.push({...selected.at(-1),x:xmax});
    return selected;
  };
  let ymax=1;for(const item of prepared)for(const point of visiblePoints(item.points))ymax=Math.max(ymax,point.y);
  const axes=performanceAxes(xmin,xmax,ymax,{xlabel,ylabel,width:viewState.performanceChartWidths.get(id)||900,integerX:!step,integerY:step||['size','cached'].includes(id)});
  const visibleRows=bounds?rows.filter(row=>(row.x??row.number)>=xmin&&(row.x??row.number)<=xmax):rows;
  if(bounds&&step){
    const carry=rows.filter(row=>(row.x??row.number)<xmin).at(-1);
    if(carry&&(!visibleRows.length||(visibleRows[0].x??visibleRows[0].number)>xmin))visibleRows.unshift({...carry,x:xmin});
    if(visibleRows.length&&(visibleRows.at(-1).x??visibleRows.at(-1).number)<xmax)visibleRows.push({...visibleRows.at(-1),x:xmax});
  }
  const chart={id,rows:visibleRows,series:prepared.map(({points,...item})=>step?{...item,points}:item),xmin:axes.xmin,xmax:axes.xmax,ymax:axes.ymax,sx:axes.sx,sy:axes.sy,width:axes.width,left:axes.left,right:axes.right,kind:step?'step':'requests'};
  viewState.performanceCharts.set(id,chart);
  const paths=prepared.filter(item=>item.points.length).map((item,index)=>{
    const drawn=minMaxDecimate(visiblePoints(item.points),Math.min(160,Math.floor((axes.right-axes.left)/2))),path=drawn.map((point,i)=>`${i?(step?'H'+axes.sx(point.x).toFixed(2)+'V':'L'):'M'}${step&&i?'':axes.sx(point.x).toFixed(2)+','}${axes.sy(point.y).toFixed(2)}`).join(' ');
    const transitions=step&&item.key==='intended'?visiblePoints(item.points).filter((point,i,points)=>!i||point.y!==points[i-1].y).slice(0,40):[];
    return `<path data-live-key="series-${escape(item.key)}" data-series="${escape(item.key)}" d="${path}" class="performance-series ${item.dashed?'dashed':''}" style="--series-color:${item.color}" fill="none" ${view.hidden.has(item.key)?'hidden':''}/>${transitions.map(point=>`<circle class="performance-intended-transition" cx="${axes.sx(point.x)}" cy="${axes.sy(point.y)}" r="2.7" style="fill:${item.color}" ${view.hidden.has(item.key)?'hidden':''}/>`).join('')}${drawn.length===1&&!transitions.length?`<circle cx="${axes.sx(drawn[0].x)}" cy="${axes.sy(drawn[0].y)}" r="3" style="fill:${item.color}" ${view.hidden.has(item.key)?'hidden':''}/>`:''}`;
  }).join('');
  const visibleStages=stages.filter(stage=>stage.end_elapsed_s>xmin&&stage.elapsed_s<xmax);
  const bands=visibleStages.slice(0,40).map((stage,index)=>{const left=Math.max(xmin,stage.elapsed_s),right=Math.min(xmax,stage.end_elapsed_s);return `<g class="performance-stage-band"><rect x="${axes.sx(left)}" y="27" width="${Math.max(0,axes.sx(right)-axes.sx(left))}" height="211" opacity="${index%2?.055:.025}"/><text x="${axes.sx(left)+5}" y="42">${escape(stage.label||'Stage')}</text></g>`;}).join('');
  const description=`${title}. ${rows.length} ${step?'recorded events':'request observations'}, x ${number(xmin,2)} to ${number(xmax,2)}, y 0 to ${performanceNumber(ymax)} ${ylabel}. Series: ${prepared.filter(item=>item.points.length).map(item=>item.label).join(', ')}. Arrow keys inspect every retained observation; drawing uses min/max reduction.`;
  return `<article class="performance-plot" data-live-key="plot-${id}"><div class="performance-chart-toolbar"><div><h3>${escape(title)}</h3><p class="performance-caption">${escape(caption)}</p></div>${controls}</div><div class="performance-chart-legend">${prepared.filter(item=>item.points.length).map(item=>`<button type="button" data-live-key="legend-${item.key}" data-performance-series="${escape(item.key)}" data-chart="${id}" aria-pressed="${!view.hidden.has(item.key)}" style="--series-color:${item.color}"><i aria-hidden="true"></i>${escape(item.label)}</button>`).join('')}</div><svg class="performance-chart" data-performance-chart="${id}" viewBox="0 0 ${axes.width} 292" role="img" tabindex="0" aria-label="${escape(description)}" aria-describedby="performance-inspection-${id}"><desc>${escape(description)}</desc><defs><clipPath id="performance-clip-${id}"><rect x="${axes.left}" y="27" width="${axes.right-axes.left}" height="211"/></clipPath></defs>${axes.html}<g clip-path="url(#performance-clip-${id})">${bands}${paths}<line class="performance-crosshair" x1="${axes.left}" x2="${axes.left}" y1="27" y2="238" hidden/></g></svg><p class="performance-caption">Drawn from ${number(rows.length)} ${step?'recorded events':'requests'}; every eligible request is included in metrics. Min/max per drawing bucket preserves extrema; lines connect observations.${step?' Steps hold each recorded value until its next transition.':id==='timing'?' Timing phases are not all additive.':id==='size'?' Input and answer counts are reported separately; they describe request size, not generation rate.':' Cached prompt tokens are part of input usage; missing cache usage is unavailable, not zero.'}${visibleStages.length>40?' Showing the first 40 of '+number(visibleStages.length)+' stage bands; complete schedule evidence is retained in JSON.':''}</p><div id="performance-inspection-${id}" class="performance-inspection" role="status" aria-live="polite">Focus the chart and use ← / → to inspect ${step?'events':'every request'}, or point at the chart.</div></article>`+restore;
}
function renderPerformanceCompletions(summary) {
  const data=summary.completion_buckets,buckets=data?.buckets||[];
  if(!buckets.length||!buckets.some(bucket=>bucket.count>0))return `<article class="performance-plot performance-chart-empty"><h3>Completed requests over time</h3><p class="hint">${buckets.length?'No completed requests in the selected window; recorded bucket counts are zero.':'No completion timestamps were recorded in this window.'}</p></article>`;
  const xmax=buckets.at(-1).end_s,ymax=Math.max(1,...buckets.map(bucket=>bucket.count)),axes=performanceAxes(0,xmax,ymax,{xlabel:'Elapsed seconds',ylabel:'completed requests',width:viewState.performanceChartWidths.get('completions')||900,integerY:true});
  const rows=buckets.map((bucket,index)=>({...bucket,x:(bucket.start_s+bucket.end_s)/2,number:index+1,values:{count:bucket.count}}));
  viewState.performanceCharts.set('completions',{id:'completions',rows,series:[{key:'count',label:'Completed requests',unit:'requests'}],xmin:axes.xmin,xmax:axes.xmax,ymax:axes.ymax,sx:axes.sx,sy:axes.sy,width:axes.width,left:axes.left,right:axes.right,kind:'buckets'});
  const last=buckets.at(-1),partial=data.final_partial_bucket?`The final bucket uses its actual duration (${performanceNumber(last.duration_s)} s).`:'Every bucket covers its full duration.';
  return `<article class="performance-plot" data-live-key="plot-completions"><h3>Completed requests over time</h3><p class="performance-caption">${performanceNumber(data.width_s)}-second buckets; ${escape(partial.charAt(0).toLowerCase()+partial.slice(1))} Completion counts include failed terminal requests.</p><svg class="performance-chart" data-performance-chart="completions" viewBox="0 0 ${axes.width} 292" role="img" tabindex="0" aria-label="Completed request counts in ${buckets.length} elapsed-time buckets, including terminal failures. ${escape(partial)}" aria-describedby="performance-inspection-completions"><desc>${escape(data.rule)} ${escape(data.boundary_rule)}</desc>${axes.html}${buckets.map(bucket=>{const span=axes.sx(bucket.end_s)-axes.sx(bucket.start_s),gap=Math.min(6,span*.2);return `<rect class="performance-completion-bar" x="${axes.sx(bucket.start_s)+gap/2}" y="${axes.sy(bucket.count)}" width="${Math.max(.1,span-gap)}" height="${238-axes.sy(bucket.count)}"><title>${performanceNumber(bucket.start_s)}–${performanceNumber(bucket.end_s)} s · ${number(bucket.count)} completed · ${number(bucket.valid_completions)} valid</title></rect>`;}).join('')}<line class="performance-crosshair" x1="${axes.left}" x2="${axes.left}" y1="27" y2="238" hidden/></svg><details class="performance-bucket-details"><summary>Bucket definitions${data.final_partial_bucket?' · partial final bucket':''}</summary><p class="performance-caption">${escape(data.rule)} ${escape(data.boundary_rule)} ${escape(data.partial_bucket_disclosure||'')} ${escape(partial)}</p></details><div id="performance-inspection-completions" class="performance-inspection" role="status" aria-live="polite">Focus or point at a bucket to inspect its count and actual duration.</div></article>`;
}
function hidePerformanceTooltip() {const tip=$('#performance-chart-tooltip');if(tip)tip.hidden=true;}
function showPerformanceTooltip(id,x,y) {
  const tip=$('#performance-chart-tooltip'),inspection=$(`#performance-inspection-${id}`);if(!tip||!inspection)return;
  tip.textContent=inspection.textContent;tip.hidden=false;
  const box=tip.getBoundingClientRect();tip.style.left=`${Math.max(12,Math.min(x+14,env.window.innerWidth-box.width-12))}px`;tip.style.top=`${Math.max(12,Math.min(y+18,env.window.innerHeight-box.height-12))}px`;
}
function inspectPerformanceChart(id,index) {
  const chart=viewState.performanceCharts.get(id);if(!chart?.rows.length)return;
  const view=performancePlotView(id);view.index=Math.max(0,Math.min(chart.rows.length-1,index));
  const row=chart.rows[view.index],svg=$(`[data-performance-chart="${id}"]`),crosshair=svg?.querySelector('.performance-crosshair'),inspection=$(`#performance-inspection-${id}`);
  const x=Math.max(chart.xmin,Math.min(chart.xmax,row.x??row.number));
  if(crosshair){crosshair.removeAttribute('hidden');crosshair.setAttribute('x1',chart.sx(x));crosshair.setAttribute('x2',chart.sx(x));}
  let text;
  if(chart.kind==='buckets')text=`${number(row.start_s,2)}–${number(row.end_s,2)} s · ${number(row.count)} completed requests · ${number(row.valid_completions)} valid · ${performanceNumber(row.duration_s)} s actual duration${row.partial?' · partial bucket':''}`;
  else text=`${chart.kind==='requests'?`Request #${String(row.number).padStart(4,'0')} · ${row.request_id}`:`Elapsed ${performanceNumber(row.x)} s`}: ${chart.series.map(series=>{const value=chart.kind==='step'?performanceStepValue(series,row.x):series.value?series.value(row):row.values?.[series.key];return `${series.label}: ${finitePerformance(value)?performanceNumber(value*(series.scale??1))+' '+(series.unit||''):'Unavailable'}`;}).join(' · ')}`;
  if(id==='cached' && 'lmcache_restore' in row)text+=lmcacheInspection(row);
  if(inspection)inspection.textContent=text;
}
function handlePerformanceKeydown(event) {
  if(event.key==='Escape'){hidePerformanceTooltip();for(const button of $$('[data-performance-info][aria-expanded="true"]')){button.setAttribute('aria-expanded','false');button.closest('.performance-info-wrap')?.classList.remove('info-open');}return false;}
  const svg=event.target.closest?.('[data-performance-chart]'),chart=viewState.performanceCharts.get(svg?.dataset?.performanceChart);
  if(!chart||!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return false;
  event.preventDefault();const current=performancePlotView(chart.id).index??0;
  inspectPerformanceChart(chart.id,event.key==='Home'?0:event.key==='End'?chart.rows.length-1:current+(event.key==='ArrowRight'?1:-1));return true;
}
function handlePerformancePointer(event) {
  const svg=event.target.closest?.('[data-performance-chart]'),chart=viewState.performanceCharts.get(svg?.dataset?.performanceChart);if(!chart)return false;
  const rect=svg.getBoundingClientRect(),x=chart.xmin+Math.max(0,Math.min(1,((event.clientX-rect.left)/rect.width*chart.width-chart.left)/(chart.right-chart.left)))*(chart.xmax-chart.xmin);
  let low=0,high=chart.rows.length-1;
  while(low<high){const middle=Math.floor((low+high)/2);if((chart.rows[middle].x??chart.rows[middle].number)<x)low=middle+1;else high=middle;}
  if(low>0&&Math.abs((chart.rows[low-1].x??chart.rows[low-1].number)-x)<Math.abs((chart.rows[low].x??chart.rows[low].number)-x))low--;
  inspectPerformanceChart(chart.id,low);showPerformanceTooltip(chart.id,event.clientX,event.clientY);return true;
}
function handlePerformanceClick(event) {
  const info=event.target.closest?.('[data-performance-info]');if(info){const open=info.getAttribute('aria-expanded')!=='true';info.setAttribute('aria-expanded',String(open));info.closest('.performance-info-wrap')?.classList.toggle('info-open',open);return true;}
  const legend=event.target.closest?.('[data-performance-series]');if(!legend)return false;
  const view=performancePlotView(legend.dataset.chart),key=legend.dataset.performanceSeries;
  if(view.hidden.has(key))view.hidden.delete(key);else view.hidden.add(key);
  env.rerender();return true;
}
function handlePerformanceChange(event) {
  if(event.target.id!=='performance-concurrency-stage')return false;
  const view=performancePlotView('concurrency');view.zoom=event.target.value;view.index=null;hidePerformanceTooltip();env.rerender();return true;
}
// Client TTFT is first useful output by definition when the window had no reasoning (same_value_as in performance.py).
function sameValueAs(metrics,key) {
  if(key!=='client_ttft'||metrics?.first_reasoning?.state!=='not_applicable'||metrics.first_reasoning.partial)return null;
  const value=metrics?.client_ttft?.value;
  return value!=null&&value===metrics?.first_useful_output?.value?'first useful output':null;
}
function renderPerformance() {
  const {data,target,window,summary}=selectedPerformance(),scope=JSON.stringify([source.detail?.id,target?.target,window?.id]);
  if(viewState.performancePlotScope!==scope){viewState.performancePlotScope=scope;viewState.performancePlotViews.clear();}
  viewState.performanceCharts.clear();
  const terminal=!activeState(source.detail)?`<div class="notice report-terminal-notice">${escape(statusLabels[runOutcome(source.detail)==='stopped'?'stopped':source.detail.state]||human(source.detail.state))}. ${source.detail.report?.abort_reason?'Partial evidence: '+escape(source.detail.report.abort_reason):'Review measurement coverage and check verdicts before interpreting these results.'} <a href="${linkRun(source.detail.id)}/results" data-report-tab="results">View test results</a></div>`:'';
  let body='';
  if(summary){
    const metrics=summary.metrics||{},rows=(summary.request_row_indices||[]).map(index=>target.request_series?.[index]).filter(Boolean),timingKeys=Object.keys(summary.distributions||{}).filter(key=>!key.endsWith('_length'));
    const distributionRows=keys=>keys.map(key=>summary.distributions?.[key]).filter(Boolean);
    const availabilityNote=rows=>performanceAvailabilityNote(rows,summary.availability);
    const timingDistributionKeys=['answer_streaming','completion_tail','answer_read_gap','reasoning_read_gap'];
    const tokenDistributionKeys=Object.keys(summary.distributions||{}).filter(key=>key.endsWith('_length'));
    const seconds=new Set(['response_latency','first_useful_output','answer_streaming','completion_tail','client_ttft','first_reasoning','server_ttft']);
    const kpis=(summary.kpis||[]).map(key=>performanceCard(metrics[key],key,{availability:summary.availability,seconds:seconds.has(key),note:key==='output_throughput'?(metrics.completion_throughput?.semantically_identical_to_answer?'Answer and completion rates match for this usage.':'Answer tokens / matching window; completion may also include reasoning.'):key==='generation_pace'?'Median · answer streaming only':sameValueAs(metrics,key)?`Median · same as ${sameValueAs(metrics,key)}: no reasoning in this window`:''})).join('');
    body=`<section id="performance-overview" class="performance-section performance-overview"><p class="performance-window-description"><span class="performance-target-label">${escape(target.identity?.model||target.target)}</span> · ${escape(window?.description||measurementLabel(window))}${!window?.description?` · ${elapsed(window?.duration_s)}${window?.includes_startup?' · includes first-request startup':''}${window?.includes_drain?' · includes drain':''}`:''}</p>${target.scope_note?`<p class="hint performance-scope-note">${escape(target.scope_note)}</p>`:''}${availabilityNote([...(summary.kpis||[]).map(key=>metrics[key]),...distributionRows(timingKeys)])}<div class="performance-kpis">${kpis}</div>${performanceDistributions(summary,timingKeys,'All timing percentiles & definitions',{showNote:false})}</section>`;
    body+=scenarioSection();
    const timingSeries=[['response_latency_ms','Response latency','var(--text-2)'],['before_first_useful_output_ms','Before first useful output','var(--unknown)'],['answer_streaming_ms','Answer streaming time','var(--accent)'],['completion_tail_ms','Completion time (tail)','var(--pass)'],['client_ttft_ms','Client TTFT','var(--chart-ttft)']].map(([key,label,color])=>({key,label,color,scale:.001,unit:'s'}));
    body+=performanceSection('timing','Request timing','Each observation is a request, ordered by dispatch.',renderPerformanceLineChart('timing','Timing across requests','X: request number · Y: seconds. First useful output and client TTFT have distinct definitions.',rows,timingSeries)+`${availabilityNote([metrics.answer_streaming,metrics.longest_stream_pause,...distributionRows(timingDistributionKeys)])}<div class="performance-support-cards">${performanceCard(metrics.answer_streaming,'answer-streaming',{availability:summary.availability,seconds:true,note:metrics.answer_streaming?.value!=null?`Median · Max ${performanceNumber(summary.distributions?.answer_streaming?.value?.max*.001)} s`:''})}${performanceCard(metrics.longest_stream_pause,'longest-pause',{availability:summary.availability,note:'Maximum gap between answer reads; not token ITL.'})}</div>`+performanceDistributions(summary,timingDistributionKeys,'Timing distributions',{showNote:false}));
    const capacity=(summary.sections?.throughput_capacity||[]).filter(metric=>metric.id!=='completion_throughput'||!metric.semantically_identical_to_answer);
    body+=performanceSection('throughput','Throughput & capacity','Input, completion and normalized rates retain their populations.',`<div class="performance-throughput-layout">${renderPerformanceCompletions(summary)}<div>${availabilityNote(capacity)}<div class="performance-capacity-cards">${capacity.map(metric=>performanceCard(metric,`capacity-${metric.id}`,{availability:summary.availability})).join('')}</div></div></div>`);
    const stages=summary.schedule_intervals||[],view=performancePlotView('concurrency'),stage=stages.find((item,index)=>String(index)===view.zoom),bounds=stage?[stage.elapsed_s,stage.end_elapsed_s]:null;
    const actual=summary.actual_concurrency,actualRows=actual?.sample_count?actual.points.map(point=>({x:point.elapsed_s,values:{actual:point.in_flight}})):[],intended=(summary.intended_concurrency||[]).flatMap(item=>[{x:item.elapsed_s,values:{intended:item.intended_concurrency}},{x:item.end_elapsed_s,values:{intended:item.intended_concurrency}}]);
    const concurrencyRows=[...actualRows,...intended].sort((a,b)=>a.x-b.x),concurrencySeries=[{key:'actual',label:'Actual concurrency',color:'var(--accent)',unit:'requests'},{key:'intended',label:'Intended concurrency',color:'var(--text-2)',unit:'requests',dashed:true}];
    const controls=`<label class="performance-chart-view">Chart view <select id="performance-concurrency-stage"><option value="all" ${view.zoom==='all'?'selected':''}>Whole selected window</option>${stages.map((item,index)=>`<option value="${index}" ${String(index)===view.zoom?'selected':''}>${escape(item.label||'Stage')} · ${number(item.elapsed_s,2)}–${number(item.end_elapsed_s,2)} s</option>`).join('')}</select></label>`;
    const pauses=summary.client_pauses||[],pauseList=`<article class="performance-plot performance-pauses"><h3>When did the client pause?</h3><p class="performance-caption">Recorded scheduling delays${summary.client_pause_threshold_ms!=null?' above '+number(summary.client_pause_threshold_ms)+' ms':''}; these are client pauses, not server response times.</p>${pauses.length?`<div class="performance-pause-list"><div><span>Elapsed time</span><span>Scheduling delay</span></div>${pauses.slice(0,50).map(pause=>`<div><span>${performanceNumber(pause.elapsed_s)} s</span><strong>${number(pause.lag_ms,1)} ms</strong></div>`).join('')}</div>${pauses.length>50?`<p class="performance-caption">Showing the first 50 of ${number(pauses.length)} client pauses; complete evidence is retained in JSON.</p>`:''}`:`<p class="hint">${escape(summary.client_pause_threshold_ms==null?'Client scheduling-delay recording was not collected.':metrics.max_event_loop_delay?.reason||'No scheduling delays above the recording threshold were observed in this window.')}</p>`}</article>`;
    body+=performanceSection('delivery','Load delivery','Request lifetimes determine actual concurrency.',`${availabilityNote([...['peak_concurrency','average_concurrency','configured_ceiling'].map(key=>metrics[key]),...(summary.sections?.delivery||[])])}<div class="performance-load-cards">${['peak_concurrency','average_concurrency','configured_ceiling'].map(key=>performanceCard(metrics[key],key,{availability:summary.availability,emptyLabel:key==='configured_ceiling'?'Not set':''})).join('')}</div>`+renderPerformanceLineChart('concurrency','Actual and intended concurrency','X: elapsed seconds · Y: requests in flight. Actual lifetimes and recorded schedule transitions only.',concurrencyRows,concurrencySeries,{step:true,stages,bounds,controls,xlabel:'Elapsed seconds',ylabel:'requests in flight'})+(!intended.length?`<p class="hint">Intended concurrency: ${escape(summary.intended_reason||'No recorded schedule transitions; the configured ceiling is not intended history.')}</p>`:'')+pauseList+performanceMetricTable(summary.sections?.delivery,'',summary.availability,{showNote:false}));
    body+=performanceSection('outcomes','Outcomes & quality','Completion validity and answer correctness are distinct.',performanceMetricTable(summary.sections?.outcomes,'',summary.availability));
    const tokenSeries=[{key:'input_tokens',label:'Input tokens',color:'var(--text-2)',unit:'tokens'},{key:'answer_tokens',label:'Answer tokens',color:'var(--accent)',unit:'tokens'}];
    body+=performanceSection('tokens','Workload & tokens','Token counts and reported cache reuse; rates are shown above.',`<div class="performance-token-charts">${renderPerformanceLineChart('size','Input and answer size by request','All eligible request identities are retained; token usage comes from the endpoint.',rows,tokenSeries,{ylabel:'tokens'})}${renderPerformanceLineChart('cached','Cached prompt tokens by request','Reported cache reuse is a subset of input tokens, not a measured latency saving.',rows,[{key:'cached_prompt_tokens',label:'Cached prompt tokens',color:'var(--pass)',unit:'tokens'}],{ylabel:'cached prompt tokens'})}</div>`+promptSourceTable(summary.sections?.prompt_sources,'Prompt tokens by source','External transfers alone cannot distinguish RAM from disk.')+promptSourceTable(summary.sections?.cached_prompt_sources,'Cached prompt tokens by source','vLLM counts these tokens when it admits a request, so the two tables can differ while requests are in flight.')+availabilityNote([...(summary.sections?.token_accounting||[]),...distributionRows(tokenDistributionKeys)])+performanceMetricTable(summary.sections?.token_accounting,'Token accounting · selected window',summary.availability,{showNote:false})+performanceDistributions(summary,tokenDistributionKeys,'Token-length distributions',{showNote:false}));
    body+=performanceSection('effects','Conversations & workload effects','Workload-specific evidence remains qualified.',performanceMetricTable(summary.sections?.conversations,'',summary.availability));
    body+=performanceSection('server','Server observations','Server-wide telemetry may include other traffic; runner memory is separate.',performanceMetricTable(summary.sections?.server,'',summary.availability));
    body+=performanceSection('baseline','Baseline comparison','Comparability and measurement coverage govern every comparison.',source.detail.report?.baseline?`<div data-comparison-scope="performance">${renderComparison(source.detail.report,{scope:'performance'})}</div>`:'<p class="hint">No baseline selected.</p>');
  }else body=`<section id="performance-overview" class="performance-section"><h2>Performance overview</h2><div class="empty-state"><h3>${viewState.reportView.pending?'Loading measurements…':'No performance measurements available'}</h3><p>Request evidence and check verdicts remain available in Test results.</p>${!viewState.reportView.pending?'<button class="button small" data-action="refresh-performance">Load measurements</button>':''}</div></section>${reportSections.slice(1).map(([id,label])=>id==='scenarios'?scenarioSection():performanceSection(id,label,'','<p class="hint">No measurements available for this selection.</p>')).join('')}`;
  if(env.setTimeout!==undefined)env.setTimeout(observePerformanceCharts,0);
  return `<section id="report-performance" role="tabpanel" aria-labelledby="tab-performance" data-live-key="report-performance" ${viewState.reportView.tab==='performance'?'':'hidden'}>${terminal}${source.detail.report?renderPreparation(source.detail,'coverage'):''}${data?.coverage?.partial?notice(data.coverage.reason||'Live measurements cover only retained requests.','warning'):''}${viewState.reportView.error?notice(viewState.reportView.error,'warning'):''}${body}</section>`;
}
async function loadPerformance({force=false}={}) {
  if(!source.detail)return;
  if(viewState.reportView.pending){if(force)viewState.reportView.again=true;return;}
  const now=env.now();if(!force&&(viewState.reportView.performance||viewState.reportView.lastFetch))return;
  const t=reportToken(),id=source.detail.id,version=source.routeVersion,sequence=++viewState.reportView.sequence,target=viewState.reportView.target,window=viewState.reportView.window;
  viewState.reportView.pending=true;viewState.reportView.error='';viewState.reportView.lastFetch=now;
  if(source.reportRouteActive)env.rerender();
  try{
    const value=await data.loadPerformance(target,window);
    if(source.detail?.id!==id||version!==source.routeVersion||viewState.reportView.sequence!==sequence)return;
    if(target!==viewState.reportView.target||window!==viewState.reportView.window){viewState.reportView.again=true;return;}
    viewState.reportView.performance=value;viewState.reportView.error='';
  }catch(error){if(source.detail?.id===id&&version===source.routeVersion&&viewState.reportView.sequence===sequence)viewState.reportView.error=error.message;}
  finally{if(source.detail?.id===id&&version===source.routeVersion&&viewState.reportView.sequence===sequence){viewState.reportView.pending=false;if(viewState.reportView.again){viewState.reportView.again=false;loadPerformance({force:true});}else if(reportStillShown(t)){env.rerender();finishPendingReportReveal();}}}
}
function focusComparisonEvidence({section,evidenceId}) {
  const evidence=evidenceId?$(`#results-${evidenceId}`):null;
  const heading=evidence||$(`#results-${section} h3`);
  if(heading){heading.setAttribute('tabindex','-1');heading.scrollIntoView?.({block:'start'});heading.focus({preventScroll:true});}
}
function revealReportSection(section,{defer=true}={}) {
  if(defer&&viewState.reportView.tab==='performance'&&(!selectedPerformance().summary||viewState.reportView.pending)){
    viewState.pendingReportReveal={id:source.detail.id,version:source.routeVersion,hash:env.location.hash,section};return;
  }
  const panel=$(`#report-${viewState.reportView.tab}`);if(!panel||panel.hidden)return;
  if(['baseline','comparison'].includes(section)&&viewState.reportView.tab==='results'){
    viewState.tab='baseline';const reference=$('#report-baseline-reference',panel);if(reference){reference.open=true;reference.scrollIntoView?.({block:'start'});$('summary',reference)?.focus({preventScroll:true});}
  }else if(viewState.reportView.tab==='results'){
    scrollReportSection(section,'results');
  }else {
    const target=$(`#performance-${section}`,panel);if(!target)return;
    target.scrollIntoView?.({block:'start'});if(section==='baseline'){const heading=$('h2',target)||target;heading.setAttribute('tabindex','-1');heading.focus?.({preventScroll:true});}
  }
}
function finishPendingReportReveal() {
  const pending=viewState.pendingReportReveal;viewState.pendingReportReveal=null;
  const destination=reportRoute();
  if(pending&&pending.id===source.detail?.id&&pending.version===source.routeVersion&&pending.hash===env.location.hash&&destination?.section===pending.section&&destination.tab===viewState.reportView.tab)revealReportSection(pending.section,{defer:false});
}
function showFailingRequests() {
  chooseReportTab('results');
  const report=source.detail.report||summaryReport(source.detail);
  const check=report.checks.find(c=>c.id!=='baseline'&&['fail','blocked'].includes(c.status)&&checkHasFailingRequests(c,report));
  if(!check)return;
  viewState.selectedCheck=`${check.target}:${check.id}`;viewState.failingRequestsOnly=true;
  env.patch($('#result-content'),renderChecks(report));loadFindingEvidence();
  const table=$('.check-detail .evidence-table');table?.setAttribute('tabindex','-1');table?.scrollIntoView?.({block:'start'});table?.focus({preventScroll:true});
}
// The run's coverage and limitations caveats, one sentence each in the popover.
function renderCoverageLimits(report) {
  const warnings=(report.warnings||[]).filter(item=>typeof item==='string'&&item);
  if(!warnings.length)return '';
  return `<p class="hint coverage-limits">Coverage limits · ${number(warnings.length)} ${infoHelp('coverage_limits','Coverage limits',warnings[0],warnings.slice(1).map(item=>`<p>${escape(item)}</p>`).join(''))}</p>`;
}
// Which model names and backend ids answered a target, as the server reported them.
function renderAnsweredBy(report,target) {
  const row=(Array.isArray(report.observations?.replica_coverage)?report.observations.replica_coverage:[]).find(item=>item.target===target);
  const models=(row?.observed_models||[]).filter(Boolean),backends=(row?.observed_backend_ids||[]).filter(Boolean);
  const parts=[...(models.length?[models.join(', ')]:[]),...(backends.length?[`backend ${backends.join(', ')}`]:[])];
  const value=parts.length?`${parts.map((part,index)=>`<span class="mono">${index?'· ':''}${escape(part)}</span>`).join(' ')}${row.other_replicas?` <span class="hint">· other replicas ${escape(row.other_replicas)}</span>`:''}`:'<span class="hint">Not reported by the server</span>';
  return `<p class="deployment-answered-by"><strong>Answered by</strong> ${value}</p>`;
}
function renderStartingGpuMemory(report) {
  return Object.entries(report.observations?.targets || {}).map(([name,target])=>{
    const limit=target?.starting_gpu_memory;
    if(!Array.isArray(limit?.devices))return '';
    const rows=limit.devices.map(row=>{
      const sample=new Date(row.sample_timestamp_ms);
      const time=row.sample_timestamp_ms!=null&&Number.isFinite(sample.getTime())?sample.toISOString():'Unavailable';
      const identity=[row.gpu!=null?`GPU ${row.gpu}`:'',row.uuid].filter(Boolean).join(' · ')||row.device;
      const result=row.status==='pass'?'Within limit':row.status==='over_limit'?'Above limit':'Unverified';
      return `<tr><th scope="row">${escape(identity)}</th><td class="mono">${row.used_mib==null?'Unavailable':number(row.used_mib,10)+' MiB'}</td>
        <td>${result}${row.status==='unverified'?`<small>${escape(row.reason)}</small>`:''}</td><td>${time}<small>${escape(row.metric)}</small></td></tr>`;
    }).join('');
    return `<details class="report-reference starting-gpu-memory" ${limit.status==='blocked'?'open':''}>
      <summary>Starting GPU memory · ${escape(name)} · ${number(limit.max_mib)} MiB limit per device · ${escape(human(limit.status))}</summary>
      <div class="metric-table" tabindex="0" role="region" aria-label="Starting GPU memory for ${escape(name)}">
      <p class="hint">${escape(limit.source)}</p><table><thead><tr><th>Device</th><th>Used</th><th>Result</th><th>Source sample (UTC)</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
  }).join('');
}
function renderReport() {
  const d=source.detail,report=d.report;
  const config=reportConfig(report),checks=report.checks.filter(c=>c.id!=='baseline');
  const required=checks.filter(c=>c.required);
  const memoryInterrupted=report.observations?.resources?.memory_interrupted_checks || [];
  const requiredMemoryInterrupted=required.some(c=>memoryInterrupted.some(item=>item.target===c.target&&item.id===c.id));
  const absolute=d.state===RUN.ERROR?'error':checks.some(c=>c.status==='fail')?'fail':requiredMemoryInterrupted?'inconclusive':required.some(c=>c.status==='blocked')?'blocked':report.abort_reason||!required.length||required.some(c=>c.status==='inconclusive')||required.some(c=>c.status==='skipped'&&!unselectedCheck(c,report))?'inconclusive':required.every(c=>c.status==='skipped')?'skipped':'pass';
  const completePass=d.state===RUN.COMPLETED&&!report.abort_reason&&report.overall==='pass'&&checks.some(c=>c.status==='pass')&&checks.every(c=>c.status==='pass'||c.required===false&&c.status==='inconclusive'||unselectedCheck(c,report));
  const savedBaseline=(source.baselines || []).find(item=>item.run_id===d.id);
  const entering=viewState.enteredRun!==d.id;viewState.enteredRun=d.id;
  const compareButton=d.state===RUN.COMPLETED?`<button class="button" data-action="compare-saved">${report.baseline?'Change baseline':'Compare with baseline'}</button>`:'';
  env.patch($('#main'),`<div class="page-heading result-heading ${absolute}${entering?' is-entering':''}"><div><div class="eyebrow">Run <span class="mono">${escape(d.id)}</span></div><h1>${escape(absolute==='error'?'Run could not finish':mainFinding(report))}</h1>${renderGuidance(report,d)}<div class="run-meta"><span><strong>${escape((config.targets || []).map(t=>t.model).join(', '))}</strong></span><span>${date(report.started_at)}</span><span>${duration(report)}</span></div>${renderRequestCounts(report,d)}<p class="hint">${escape((config.targets || []).map(t=>t.url).filter(Boolean).join(' · '))}</p>${renderCoverageLimits(report)}</div><div class="actions">${savedBaseline?`<p class="baseline-saved"><span aria-hidden="true">✓</span> Saved as baseline <strong>${escape(savedBaseline.name)}</strong></p>`:''}${resultActions(report,{completePass,savedBaseline})}<button class="button" data-action="rerun">${icon('repeat')} Run again</button>${compareButton}</div></div>
  ${renderStartingGpuMemory(report)}
  ${renderBaselineSummary(report,absolute)}
  ${d.error?notice(d.error,d.state===RUN.ERROR?'error':'warning'):''}${storageOmission(report)}${d.auto_cleanup?.deleted?.length?notice(`Automatic cleanup deleted runs: ${d.auto_cleanup.deleted.map(escape).join(', ')}`):''}
  ${renderResponseWarnings(report.response_warning_summary)}
  ${actions.renderSavedAnalysis?.()||''}
  ${renderReportToolbar({preparation:'workload'})}${renderPerformance()}
  <section id="report-results" role="tabpanel" aria-labelledby="tab-results" data-live-key="report-results" ${viewState.reportView.tab==='results'?'':'hidden'}>${renderResultsJump()}
  <section id="results-checks" class="report-result-section"><section id="result-content">${renderChecks(report)}</section></section>
  <details id="report-baseline-reference" class="report-reference report-result-section comparison-container" ${report.baseline||viewState.tab==='baseline'?'open':''}><summary><h2>Baseline comparison</h2></summary><div id="baseline-content" data-comparison-scope="results">${renderComparison(report)}</div></details>
  <section id="results-configuration" class="report-result-section"><details id="report-config-reference" class="report-reference" ${viewState.tab==='config'?'open':''}><summary><h2>Run configuration</h2></summary>${renderConfig(report)}</details></section>
  <details class="report-reference condition-reference"><summary>Test conditions</summary>${renderTests(report.requests,{report})}</details>
  <section id="results-requests" class="report-result-section">${renderAllRequests(orderedRequests(report))}</section><section id="results-resources" class="report-result-section">${renderDiagnostics(report,d)}</section></section>
  <div class="actions" style="margin-top:24px">${keepButton()}${downloadLink('html','Download HTML report','button small')}${downloadLink('json','Download JSON','button small')}${savedBaseline?`<button class="button small" data-action="compare-run">Compare a new run with this baseline</button><button class="button small" data-action="baseline-dialog">Save again under another name</button>`:!completePass&&d.state===RUN.COMPLETED?'<button class="button small" data-action="baseline-dialog">Save as reference baseline</button>':''}</div>`);
  syncAllRequestsFilter();syncPerformanceSelection();syncComparisonFilters();refreshConditionDialog();loadFindingEvidence();
}
function renderChecks(report) {
  const checks=report.checks.filter(c=>c.id!=='baseline'),unselected=checks.filter(c=>unselectedCheck(c,report));
  const selected=checks.filter(c=>!unselectedCheck(c,report)).map(c=>inProgress(c.status)&&!activeState(source.detail)?{...c,status:'inconclusive'}:c).sort((a,b)=>(order[a.status]??5)-(order[b.status]??5));
  const attention=selected.filter(c=>c.status!=='pass'),passed=selected.filter(c=>c.status==='pass');
  const item=c=>{
    const key=`${c.target}:${c.id}`,excerpts=inlineAnswerRequests(c,report);
    const reason=shortReason(c.summary);
    return `<article class="panel finding-check ${escape(c.status)}" data-finding="${escape(key)}"><div class="finding-check-heading"><h2><button class="text-button" data-check="${escape(key)}" aria-pressed="${viewState.selectedCheck===key}">${escape(checkGuide[c.id]?.name || c.title)}${(reportConfig(report).targets||[]).length>1?` · ${escape(c.target)}`:''}</button></h2>${badge(c.status)}</div><p class="finding-check-reason">${escape(reason.summary)}</p>${renderReplyOverlap(c,key)}${reason.rest||c.detail?`<details><summary>Details</summary>${reason.rest?`<p>${escape(reason.rest)}</p>`:''}${detailBody(c.detail)}</details>`:''}${renderCaveat(c,key)}${excerpts.length?`<div class="finding-requests">${excerpts.map(r=>`<div class="finding-request"><div class="finding-question"><button class="text-button" data-request="${escape(r.id)}">${escape(requestQuestion(r,report))}</button><small>${escape(scenarioLabel(r,report))}</small>${findingOutcome(r,report)}</div>${renderInlineAnswer(r,report)}</div>`).join('')}</div>`:''}${c.id==='scale_down'?renderScaleDownResults(c,report):''}${c.id==='knee'?renderKneeResults(c):''}${viewState.selectedCheck===key&&c.id!=='scale_down'?`<div class="finding-expanded check-detail">${renderCheck(c,report)}</div>`:''}</article>`;
  };
  const available=checkGroups.flatMap(group=>group.checks).filter(id=>!source.bootstrap?.checks||source.bootstrap.checks.some(check=>check.id===id));
  const configured=reportConfig(report).checks;
  const chooseNext=source.detail?.state===RUN.COMPLETED&&source.detail.report&&(Array.isArray(configured)?available.some(id=>!configured.includes(id)):unselected.length>0);
  const notSelected=unselected.length?`<details class="checks-not-selected"><summary>Not selected: ${unselected.map(c=>escape(checkGuide[c.id]?.name || c.title)).join(', ')}</summary><p>No traffic was sent for these checks.</p></details>`:'';
  const nextChecks=chooseNext?`<div class="checks-not-selected-row">${notSelected}<button type="button" class="button" data-action="choose-next-checks">Choose checks for next run</button></div>`:notSelected;
  return `<div class="findings" id="failing-requests" tabindex="-1"><p class="hint check-count">${number(selected.length)} checks · ${number(attention.length)} need attention · ${number(passed.length)} passed</p>${attention.map(item).join('')}${renderServerErrors(report)}${passed.length?`<details class="passed-checks" ${!attention.length||passed.some(c=>`${c.target}:${c.id}`===viewState.selectedCheck)?'open':''}><summary>Passed checks · ${passed.length}</summary>${passed.map(item).join('')}</details>`:''}${nextChecks}${!selected.length?'<p>No selected checks produced a result.</p>':''}</div>`;
}
function renderServerErrors(report) {
  // Lines derived once in Python (server_errors.py), identical to the terminal summary's.
  const groups=Object.entries(report.server_errors||{}).filter(([,group])=>group.lines?.length);
  if(!groups.length)return '';
  return `<div class="notice warning server-errors">${groups.flatMap(([target,group])=>group.lines.map(line=>`<p>${escape(multiTarget(report)?`${target} · ${line}`:line)}</p>`)).join('')}</div>`;
}
async function loadFindingEvidence() {
  const t=reportToken(),detail=source.detail,report=detail?.report;
  if(!report?.requests_compact||viewState.reportView.tab!=='results')return;
  if(viewState.findingEvidence.id!==detail.id)viewState.findingEvidence={id:detail.id,records:new Map(),pending:new Set(),errors:new Map()};
  const evidence=viewState.findingEvidence,version=source.routeVersion,records=[...new Map(report.checks.flatMap(check=>inlineAnswerRequests(check,report)).map(r=>[r.id,r])).values()];
  const missing=records.filter(r=>!evidence.records.has(r.id)&&!evidence.pending.has(r.id)&&!evidence.errors.has(r.id));
  if(!missing.length)return;
  for(const record of missing)evidence.pending.add(record.id);
  const loads=data.loadFindingEvidence(missing.map(record=>record.id));
  await Promise.all(missing.map(async(record,index)=>{
    try{const value=await loads[index];if(source.detail?.id===detail.id&&source.routeVersion===version&&viewState.findingEvidence===evidence)evidence.records.set(record.id,value);}
    catch(error){if(viewState.findingEvidence===evidence)evidence.errors.set(record.id,error.message);}
    finally{evidence.pending.delete(record.id);}
  }));
  if(source.detail?.id===detail.id&&source.routeVersion===version&&viewState.findingEvidence===evidence&&reportStillShown(t))env.rerender();
}
function syncComparisonFilters(){for(const control of $$('[data-comparison-filter]'))control.value=control.dataset.comparisonFilter==='outcome'?viewState.comparisonFilter:viewState.comparisonCheck;}
function liveStopReasons(detail) {
  const events=detail.events||[],progress=detail.progress||{},stops=events.filter(event=>event.event==='run_stopping'),reasons=new Set();
  const add=(value,target='')=>{
    if(typeof value==='string'&&value.trim())reasons.add(target?`${target}: ${value}`:value);
    else if(Array.isArray(value))for(const item of value){if(typeof item==='string')add(item);else if(item)add(item.abort_reason||item.reason,item.target||'');}
    else if(value&&typeof value==='object')for(const [name,item] of Object.entries(value))add(typeof item==='string'?item:item?.abort_reason||item?.reason,name);
  };
  add(progress.abort_reason||events.at(-1)?.abort_reason||[...events].reverse().find(event=>event.abort_reason)?.abort_reason||detail.abort_reason);
  for(const event of stops)add(event.abort_reason);
  for(const source of [detail,progress,...stops,events.at(-1)||{}])for(const field of ['abort_reasons','target_abort_reasons','target_stop_reasons','stop_reasons','per_target_reasons'])add(source[field]);
  if(detail.id&&viewState.liveStopReasonState?.id===detail.id)add(viewState.liveStopReasonState.reasons);
  viewState.liveStopReasonState={id:detail.id,reasons:[...reasons]};
  return [...reasons];
}
function timeoutSettingLabel(warning,setting) {
  return [...new Set((setting?[setting]:(warning.settings || [warning.setting])).map(setting=>{
    if((warning.fixture_settings || []).some(item=>item.setting===setting))return 'Fixture request timeout';
    if(setting.startsWith('load_test.'))return 'Load request timeout';
    if(setting.startsWith('test_options.'))return `${catalogTitle(setting.split('.')[1])} request timeout`;
    return 'Request timeout';
  }))].join(' and ');
}
function timeoutBreakdown(warning) {
  return [['answer_started','had started answering'],['reasoning_only','produced reasoning only'],['no_output','received no output']].filter(([key])=>warning[key]>0).map(([key,label])=>`${number(warning[key])} ${label}`).join(' · ');
}
function timeoutWarnings(detail) {
  return activeState(detail)?detail.timeout_warnings || []:Object.values(detail.report?.observations?.targets || {}).flatMap(target=>target?.timeout_warnings || []);
}
function timeoutDeadline(seconds) {
  const value=seconds<1?seconds*1000:seconds,[mantissa,exponent]=value.toExponential(5).split('e'),power=Number(exponent);
  const formatted=power<-4||power>=6?`${Number(mantissa)}e${power<0?'-':'+'}${String(Math.abs(power)).padStart(2,'0')}`:String(Number(value.toPrecision(6)));
  return formatted+(seconds<1?' ms':'s');
}
function timeoutFixtureGroups(warning) {
  const groups=new Map();
  for(const item of warning.fixture_settings || []){
    const key=JSON.stringify([item.file,item.field]);
    if(!groups.has(key))groups.set(key,{file:item.file,field:item.field,ids:[]});
    const group=groups.get(key);if(!group.ids.includes(item.fixture_id))group.ids.push(item.fixture_id);
  }
  return [...groups.values()];
}
function renderTimeoutWarnings(detail,{live=activeState(detail)}={}) {
  const warnings=timeoutWarnings(detail);if(!warnings.length)return '';
  const title=live?'Requests are timing out':'Requests timed out',config=detail.config || detail.report?.manifest?.config,canChangeTimeout=Boolean(config?.targets?.length);
  const help=warnings.map(warning=>{const deadline=timeoutDeadline(warning.deadline_seconds),label=timeoutSettingLabel(warning),fixtures=warning.fixture_settings || [],other=(warning.settings || [warning.setting]).filter(setting=>!fixtures.some(item=>item.setting===setting)),remedy=fixtures.length?`${timeoutFixtureGroups(warning).map(item=>`edit ${item.field} on ${item.ids.length===1?'fixture':'fixtures'} ${item.ids.join(', ')} in ${item.file}`).join('; ')}${other.length?` and raise ${other.map(setting=>timeoutSettingLabel(warning,setting)).join(' and ')}, then ${live?'stop and rerun':'run again'}`:', then run again'}`:`run again with a higher ${label}`;return live?`Each request may take up to ${deadline}. Giraffe will not change this during the run. Stop run keeps the results collected so far. To give the server more time, ${remedy}. Keep it if responses slower than ${deadline} should count as failures. Intentional timeout tests are not counted here.`:`Each request could take up to ${deadline}. To give the server more time, ${remedy}. Keep it if responses slower than ${deadline} should count as failures. Intentional timeout tests are not counted here.`;}).join(' ');
  const row=warning=>{const fixtures=warning.fixture_settings || [],settings=(warning.settings || [warning.setting]).filter(setting=>!fixtures.some(item=>item.setting===setting));return `<li>${escape(warning.target)} · ${number(warning.timed_out)} of ${number(warning.finished)} requests hit the ${escape(timeoutDeadline(warning.deadline_seconds))} ${escape(timeoutSettingLabel(warning).toLowerCase())} · ${escape(timeoutBreakdown(warning))}${timeoutFixtureGroups(warning).map(item=>` · <span>Edit <code>${escape(item.field)}</code> on ${item.ids.length===1?'fixture':'fixtures'} ${item.ids.map(id=>`<code>${escape(id)}</code>`).join(', ')} in <span title="${escape(item.file)}">${escape(item.file.split(/[\\/]/).pop())}</span></span>`).join('')} ${(canChangeTimeout?settings:[]).map(setting=>`<button type="button" class="text-button" data-action="timeout-setting" data-timeout-key="${escape(warning.key)}" data-timeout-setting="${escape(setting)}">${settings.length>1?`Change ${escape(timeoutSettingLabel(warning,setting))}`:'Change timeout for next run'}</button>`).join(' ')}</li>`;};
  const expanded=viewState.timeoutWarningExpansion?.id===detail.id&&viewState.timeoutWarningExpansion.open;
  return `<section class="notice warning ${live?'live':'report'}-timeout-warning" role="status"${live?' aria-live="polite"':''}><strong>${title}</strong> ${infoHelp(`${live?'live':'report'}_timeout_warning`,title,help)}<ul>${warnings.slice(0,4).map(row).join('')}</ul>${warnings.length>4?`<details class="timeout-warning-more" data-timeout-more${expanded?' open':''}><summary><span class="when-closed">Show ${number(warnings.length-4)} more ${warnings.length===5?'target/setting':'targets/settings'}</span><span class="when-open">Show fewer</span></summary><ul>${warnings.slice(4).map(row).join('')}</ul></details>`:''}${(live?detail.live_requests:detail.report?.requests)?.some(record=>requestFilterStatus(record)==='timed_out')?'<div class="actions"><button type="button" class="text-button" data-action="show-timeouts">Show timed-out requests</button></div>':`<p class="hint">${live?'Timed-out requests have left the live request list. The saved report lists all of them.':'Timed-out request details were not kept in this report.'}</p>`}</section>`;
}
function showTimedOutRequests() {showFilteredRequests('timed_out');}
function showFilteredRequests(filter) {
  chooseReportTab('results');filterAllRequests(filter);
  $('.all-requests')?.scrollIntoView?.({block:'start'});
}
function requestEvaluation(record,report) {
  let evidence=record.evaluation;
  if(!evidence){
    const config=report.manifest?.config;
    const item=config?.request_source==='request_pack'?config.request_pack?.cases.find(item=>record.fixture_id===`pack:${item.fixture_id}`):null;
    if(item)evidence={...item,expected_provided:Object.hasOwn(item,'expected')};
  }
  return evidence;
}
function renderEvaluationEvidence(record,report) {
  const evidence=requestEvaluation(record,report);
  if(!evidence)return '<p class="hint">Input and answer-check details were not saved in this report.</p>';
  if(evidence.tool_expectation){
    const expected=evidence.tool_expectation,content=expected.expected_content;
    return `<h3 id="request-input-messages" tabindex="-1">Input messages</h3>${(evidence.messages || []).map(renderInputMessage).join('')}<h3>Expected assistant text</h3>${content?`<p class="hint">${escape(content.mode)} · ${content.normalization==='whitespace'?'Whitespace normalized':'No normalization'}. Compares combined assistant text.</p><div class="body-output"><pre>${escape(content.value)}</pre></div>`:'<p class="hint">No assistant text requirement. Tool-only responses are allowed.</p>'}${expected.choice?`<h3>Tool choice rule</h3><pre>${escape(JSON.stringify(expected.choice,null,2))}</pre>`:''}<h3>Expected tool calls</h3>${expected.expected_calls==null?'<p class="hint">No task-specific call expectation configured.</p>':`<p class="hint">Exact count and order. Null arguments require schema validity without a fixed value.</p><div class="body-output"><pre>${escape(JSON.stringify(expected.expected_calls,null,2))}</pre></div>`}${record.tool_request_options?`<details><summary>Sent tool options</summary><pre>${escape(JSON.stringify(record.tool_request_options,null,2))}</pre></details>`:''}<details><summary>Tool definitions</summary><pre>${escape(JSON.stringify(expected.tools || [],null,2))}</pre></details>`;
  }
  const expected=evidence.scorer==='json'?JSON.stringify(evidence.expected,null,2):String(evidence.expected ?? '');
  const purpose=evidence.scorer==='none'&&typeof evidence.expected?.purpose==='string'?evidence.expected.purpose:null;
  const schema=evidence.schema ?? evidence.schema_,exact=record.evaluation===evidence&&storedAnswerDiff(record);
  return `<h3 id="request-input-messages" tabindex="-1">Input messages</h3>${(evidence.messages || []).map(renderInputMessage).join('')}<h3>Answer check</h3><p>${escape(answerCheckLabel(evidence))}</p>${evidence.scorer==='json'?'<p class="hint">JSON accepts one complete Markdown code fence; surrounding prose is rejected. Expected values are compared structurally.</p>':''}${evidence.scorer==='none'?(purpose?`<h3>Purpose</h3><p>${escape(purpose)}</p>`:''):`<h3>Expected answer</h3>${evidence.expected_provided?`<div class="body-output"><pre>${exact?markedAnswer(exact.expected,exact.diff.expected,'Expected',exact.diff):escape(expected)}</pre></div>`:'<p class="hint">No expected answer configured.</p>'}`}${evidence.must_not_contain?.length?`<h3>Must not contain</h3><ul>${evidence.must_not_contain.map(text=>`<li><code>${escape(text)}</code>${record.forbidden_matches?.includes(text)?' · <strong>Found in the answer</strong>':''}</li>`).join('')}</ul>`:''}${evidence.rubric?`<h3>Judge rubric</h3><div class="body-output"><pre>${escape(evidence.rubric)}</pre></div>`:''}${schema!=null?`<details><summary>JSON schema</summary><pre>${escape(JSON.stringify(schema,null,2))}</pre></details>`:''}`;
}
function renderAnswerDiff(exact) {
  if(!exact)return '';
  return `<section class="answer-diff" aria-labelledby="answer-diff-title"><h3 id="answer-diff-title">Where the answers differ</h3>${exact.diff.summary?`<p>${escape(exact.diff.summary)}</p>`:''}<dl class="answer-diff-lines"><dt>Expected</dt><dd>${markedAnswer(exact.expected,exact.diff.expected,'Expected',exact.diff,{preview:true})}</dd><dt>Received</dt><dd>${markedAnswer(exact.output,exact.diff.received,'Received',exact.diff,{preview:true,spans:exact.spans})}</dd></dl></section>`;
}
function conditionEvidenceIdentityText(context) {
  const width=Math.max(4,String(context.total||context.number).length);
  return `<strong>Request #${String(context.number).padStart(width,'0')} of ${number(context.total)} · ${escape(context.label)}</strong>`;
}
function renderConditionEvidenceIdentity(context) {return `<p class="request-identity condition-evidence-identity">${conditionEvidenceIdentityText(context)}</p>`;}
function renderRequestWarning(record) {
  return hasResponseWarning(record)?notice(`${responseWarningText(record)}. Finish reason: ${record.finish_reason}.`,'warning'):'';
}
// The request asked for no reasoning: what it sent beside what the reply showed. Python decides the result.
const reasoningOffResults={
  mismatch:['Mismatch','The server or model may not support this setting.'],
  not_observed:['No reasoning observed',''],
  unverified_setting:['Unverified','Giraffe cannot confirm what this setting does on this server, alone or with the other reasoning settings in the request.'],
  unverified_reply:['Unverified','The reply did not complete with an answer.'],
  unverified_usage:['Unverified','The server reported reasoning tokens but returned no reasoning text.']
};
function renderReasoningOff(record) {
  const check=record.reasoning_off;if(!check)return '';
  const places={field:'Reasoning in a separate field',inline:'Reasoning inside the answer text'};
  const [result,detail]=reasoningOffResults[check.result] || ['Unverified',''];
  const reply=check.evidence.map(place=>places[place]).join(' · ') || 'No reasoning text found';
  return `<section class="request-reasoning-off"><h3>Reasoning setting ${infoHelp('request-reasoning-off','Reasoning setting','The request asked the server not to reason. This compares that setting with the reasoning the reply shows. It does not change the answer score. A server can also reason without showing it.')}</h3>${check.result==='mismatch'?notice('The request asked for no reasoning, but the reply contains reasoning.','warning'):''}<dl class="metrics-grid">${metric('Requested',check.setting)}${metric('Reply',reply)}${metric('Result',result,detail)}</dl></section>`;
}
function renderReasoningOutput(record,retention) {
  if(record.reasoning)return `<pre>${escape(record.reasoning)}</pre>`;
  const evidence=record.reasoning_off?.evidence || [];
  const message=evidence.includes('field')?`This report does not contain the reasoning text (retention: ${retention}).`
    :evidence.includes('inline')?'The reasoning was inside the answer text.'
    :retention==='all'?'No reasoning text was recorded.':'No reasoning body retained. This does not establish whether the model reasoned.';
  return `<p class="body-not-retained">${escape(message)}</p>`;
}
function renderRequestEvidenceContext(record,report,context,historical) {
  const content=renderRequestWarning(record)+renderRequestContext(record,report.requests,report,historical);
  return context?content.replace(/<p class="request-identity">[\s\S]*?<\/p>/,renderConditionEvidenceIdentity(context)):content;
}
function closeRequestEvidence() {
  viewState.requestEvidenceSequence++;$('#request-dialog')?.close();
  const back=$('#test-dialog')?.open?$$('[data-condition-request]',$('#test-dialog')).find(node=>node.dataset.conditionRequest===viewState.requestEvidenceFocus?.id):null;
  const previous=viewState.requestEvidenceFocus?.element,retained=previous?.isConnected===false?null:previous;
  const fallback=$('#test-dialog')?.open?$('#condition-filter')||$('[data-condition-action="close"]'):$(`#tab-${viewState.reportView.tab}`);
  (back||retained||fallback)?.focus?.({preventScroll:true});
}
function optionalProbeRejection(r){const field=r?.workload?.rejected_evidence_field;return r?.scenario==='performance_evidence_probe'&&r.workload?.performance_evidence_probe===true&&r.status==='failed'&&[400,422].includes(r.http_status)&&['logprobs','top_logprobs','stream_options'].includes(field)?field:null;}
async function openRequest(id,baselineTrigger) {
  const detail=source.detail,report=detail?.report,conditionContext=baselineTrigger?null:conditionRequestContext(id);
  if(!detail)return;
  if(!report){
    const record=detail.live_requests?.find(record=>record.id===id);
    if(record?.slot!=null){viewState.requestEvidenceFocus={id,element:env.document.activeElement};env.openLiveRequest(record.slot);if(conditionContext){const identity=$('#request-dialog .request-identity');if(identity){identity.innerHTML=conditionEvidenceIdentityText(conditionContext);identity.setAttribute('data-condition-request-context',JSON.stringify(conditionContext));}}const footer=$('#request-dialog .dialog-footer');if(footer&&$('#test-dialog')?.open)footer.innerHTML='<button class="button" data-action="back-to-test">Back to test details</button>';return;}
  }
  const compact=report?.requests?.find(x=>x.id===id);
  let r=compact;
  if(!r&&!baselineTrigger&&!activeState(detail))return;
  const dialog=$('#request-dialog');viewState.requestEvidenceFocus={id,element:baselineTrigger||env.document.activeElement};
  const sequence=++viewState.requestEvidenceSequence;
  let evidenceReport=report||{requests:detail.live_requests||[],manifest:{config:detail.config}};
  if(baselineTrigger){
    dialog.innerHTML='<div class="dialog-head"><h2 id="request-title">Baseline request evidence</h2></div><div class="dialog-body"><p role="status">Loading baseline request evidence…</p></div><div class="dialog-footer"><button class="button" data-action="close-dialog">Close</button></div>';
    if(!dialog.open)dialog.showModal();
    try{
      const result=await data.loadBaselineRequest(id);
      if(sequence!==viewState.requestEvidenceSequence||!dialog.open)return;
      r=result.record;
      evidenceReport={requests:[r],manifest:{config:{retention:result.retention}},observations:{targets:{[r.target]:{conditions:result.conditions}}}};
    }catch{
      if(sequence!==viewState.requestEvidenceSequence||!dialog.open)return;
      $('[role=status]',dialog).textContent='Baseline request evidence is unavailable.';
      return;
    }
  }else if(report?.requests_compact||!report){
    const key=JSON.stringify([detail.id,id]);
    r=viewState.requestEvidenceCache.get(key);
    if(!r){
      dialog.innerHTML='<div class="dialog-head"><h2 id="request-title">Request evidence</h2></div><div class="dialog-body"><p role="status">Loading request evidence…</p></div><div class="dialog-footer"><button class="button" data-action="close-dialog">Back</button></div>';
      if(!dialog.open)dialog.showModal();
      try{r=await data.loadRequest(id);if(source.detail?.id!==detail.id||sequence!==viewState.requestEvidenceSequence||!dialog.open)return;viewState.requestEvidenceCache.set(key,r);while(viewState.requestEvidenceCache.size>3)viewState.requestEvidenceCache.delete(viewState.requestEvidenceCache.keys().next().value);}
      catch(error){
        if(source.detail?.id!==detail.id||sequence!==viewState.requestEvidenceSequence||!dialog.open)return;
        // Standalone reports embed only a subset of full records. Compact rows retain timings and warnings.
        const summary=compact?`${renderRequestWarning(compact)}
          <p class="request-identity">${requestIdentityContent(compact,report.requests)}</p>
          <p>${escape(compact.target)} · Response: ${escape(compact.status)}</p>
          ${renderReasoningOff(compact)}
          <dl class="metrics-grid">${renderRequestTimings(compact,report.baseline)}</dl>`:'';
        dialog.innerHTML=`<div class="dialog-head"><h2 id="request-title">${summary?'Request summary':'Request evidence unavailable'}</h2></div>
          <div class="dialog-body">${summary}${notice(error.message,'warning')}</div>
          <div class="dialog-footer"><button class="button" data-action="close-dialog">${$('#test-dialog')?.open?'Back to test details':'Close'}</button></div>`;
        return;
      }
    }
  }
  if(!r)return;
  const retention=reportConfig(evidenceReport).retention || 'failures',exact=storedAnswerDiff(r);
  const condition=conditionInfo(r,evidenceReport,!baselineTrigger);
  // Render a full record only after the explicit inspection action; compact rows stay compact.
  dialog.innerHTML=`<div class="dialog-head"><div><div class="eyebrow">${baselineTrigger?'Baseline request evidence':'Request evidence'}</div><h2 id="request-title">${escape(condition.label)}</h2><p class="hint">${escape(condition.purpose)}</p></div><button class="button ghost" data-action="close-dialog" aria-label="Close request evidence">✕</button></div><div class="dialog-body">${renderRequestEvidenceContext(r,evidenceReport,conditionContext,!!baselineTrigger)}${renderRequestTermination(r)}<div class="statline"><span class="pill">${escape(r.target)}</span><span>Response: ${escape(r.status)}</span>${r.score===false?badge('fail','Incorrect answer'):r.score===true?badge('pass','Correct answer'):'<span class="dim">Answer unscored</span>'}</div>${renderReasoningOff(r)}${isProbe(r)?'<div class="notice" style="margin-top:20px">This request is an intentional cancellation or deadline probe. Its transport status alone does not indicate a failed suite check.</div>':''}${optionalProbeRejection(r)?`<div class="notice" style="margin-top:20px">Unsupported optional capability: the endpoint rejected <code>${escape(optionalProbeRejection(r))}</code> (HTTP ${r.http_status}). This setup probe is not a serving failure${optionalProbeRejection(r)==='stream_options'?'.':'; per-token timing stays unavailable.'}</div>`:''}${r.error?`<div class="notice ${isProbe(r)||optionalProbeRejection(r)?'':'error'}${r.server_message?' server-error-detail':''}" style="margin-top:20px">${escape(r.error)}${r.server_message?`<br>Server message: ${escape(r.server_message)}`:''}</div>`:''}${r.score_message&&!exact&&!(r.score_message==='No semantic scorer.'&&requestEvaluation(r,evidenceReport)?.scorer==='none'&&!requestEvaluation(r,evidenceReport)?.tool_expectation)?`<p class="hint" style="margin-top:18px">${escape(r.score_message)}</p>`:''}${renderToolEvaluation(r)}${renderAnswerDiff(exact)}<div class="request-comparison"><section>${renderEvaluationEvidence(r,evidenceReport)}</section><section><h3>Actual answer <span class="hint">${number(r.output_chars)} recorded characters</span></h3><div class="body-output">${toolCallReply(r)?`<p><strong>${TOOL_CALL_REPLY}</strong></p>${r.tool_calls?.length?`<pre>${escape(toolCallsText(r.tool_calls))}</pre>`:`<p class="body-not-retained">Tool calls not retained (retention: ${escape(retention)}).</p>`}${r.output?.trim()?`<pre>${escape(r.output)}</pre>`:''}`:r.output?`<pre>${exact?markedAnswer(exact.output,exact.diff.received,'Received',exact.diff,{spans:exact.spans}):escape(r.output)}</pre>`:r.output_chars>0?`<p class="body-not-retained">Body not retained (retention: ${escape(retention)}). Measurements and scoring are preserved.</p>`:'<p class="body-not-retained">No answer text was recorded for this request.</p>'}</div>${renderLogprobEvidence(r)}${renderActualToolCalls(r)}</section></div>${renderResponseEvents(r)}${renderJudgement(r.judgement)}<details class="request-timing"><summary>Timing & transport details</summary><dl class="metrics-grid" style="margin-top:24px">${r.traffic_rate_rps!=null?metric('Arrival rate',`${number(r.traffic_rate_rps,2)} requests/s`,r.traffic_class || '')+metric('Local dispatch delay',ms(r.dispatch_lag_ms),'Measured from planned arrival; not server queue time'):''}${metric('Elapsed',ms(r.elapsed_ms))}${renderRequestTimings(r,evidenceReport.baseline)}${metric('Last answer',ms(r.last_output_ms))}${metric('First reasoning',ms(r.first_reasoning_ms))}${metric('Longest stream gap',ms(r.max_stream_gap_ms))}${metric('Input / output tokens',`${r.load_point&&r.input_tokens==null?'not reported':number(r.input_tokens)} / ${r.load_point&&r.output_tokens==null?'not reported':number(r.output_tokens)}`,'Server-reported usage')}${metric('HTTP / finish reason',`${r.http_status ?? '—'} / ${r.finish_reason || '—'}`)}</dl></details><details class="request-reasoning"><summary>Reasoning output</summary><div class="body-output">${renderReasoningOutput(r,retention)}</div></details><p class="hint" style="margin-top:18px">${r.valid?'Valid non-empty completion':'Completion not validated'} · ${r.stream?'Streaming':'Non-streaming'} · ${r.stream_terminated?'Stream termination observed':'Stream termination not recorded'}</p></div><div class="dialog-footer"><button class="button" data-action="close-dialog">${$('#test-dialog')?.open?'Back to test details':'Close'}</button></div>`;
  if(!dialog.open)dialog.showModal();
  else if(baselineTrigger)$('[data-action="close-dialog"]',dialog)?.focus({preventScroll:true});
}
function handleReportNavigationClick(event) {
  const reportTab=event.target.closest('[data-report-tab]');if(reportTab){event.preventDefault();chooseReportTab(reportTab.dataset.reportTab,{focus:reportTab.getAttribute?.('role')==='tab'});return true;}
  const summaryLink=event.target.closest('[data-comparison-summary-section]');if(summaryLink){
    event.preventDefault();viewState.comparisonFilter='all';viewState.comparisonCheck='all';
    const section=summaryLink.dataset.comparisonSummarySection;
    chooseReportTab('results',{anchor:false});revealReportSection(section);
    const evidenceId=summaryLink.dataset.comparisonSummaryEvidence;
    const focus={id:source.detail.id,section,evidenceId,hash:summaryLink.getAttribute('href'),version:source.routeVersion};
    focusComparisonEvidence(focus);
    if(env.location!==undefined){
      viewState.pendingComparisonFocus=env.location.hash!==focus.hash?focus:null;
      env.location.hash=focus.hash;
    }
    return true;
  }
  const section=event.target.closest('[data-report-section]');if(section){event.preventDefault();if(env.location!==undefined)env.location.hash=section.getAttribute('href');revealReportSection(section.dataset.reportSection);return true;}
  return false;
}
function handleMosaicAction(shellAction) {
  if(shellAction==='mosaic-prev'||shellAction==='mosaic-next'){viewState.mosaicPage=Math.max(0,(viewState.mosaicPage || 0)+(shellAction==='mosaic-next'?1:-1));if(activeState(source.detail))viewState.mosaicFollow=viewState.mosaicPage===viewState.mosaicLivePage;env.rerender();focusMosaicStart();return true;}
  if(shellAction==='mosaic-live'){viewState.mosaicFollow=true;viewState.mosaicPage=viewState.mosaicLivePage;env.rerender();focusMosaicStart();return true;}
  return false;
}
function handleReportSelectionClick(event) {
  const tab=event.target.closest('[data-tab]');if(tab){event.preventDefault?.();viewState.tab=tab.dataset.tab;chooseReportTab('results',{anchor:false});revealReportSection(viewState.tab);env.location.hash=`${linkRun(source.detail.id)}/results/${viewState.tab==='baseline'?'comparison':viewState.tab}`;return true;}
  const check=event.target.closest('[data-check]');if(check){
    // Keep the user's place: the list keeps its scroll, the clicked check stays marked, and the page only moves enough to show its details.
    const list=$('.check-list'),listScroll=list?.scrollTop || 0;
    // Clicking the open check again closes it; any other check opens instead.
    const key=check.dataset.check,closing=viewState.selectedCheck===key;
    viewState.selectedCheck=closing?null:key;viewState.failingRequestsOnly=false;viewState.checkNavigatorOpen=false;env.patch($('#result-content'),renderChecks(source.detail.report||summaryReport(source.detail)));
    if(closing){const nextList=$('.check-list');if(nextList)nextList.scrollTop=listScroll;$$('[data-check]').find(node=>node.dataset.check===key)?.focus({preventScroll:true});return true;}
    const disclosure=$('.check-detail')?.closest('details');if(disclosure)disclosure.open=true;
    const nextList=$('.check-list');if(nextList)nextList.scrollTop=listScroll;
    const detail=$('.check-detail'),top=detail?.getBoundingClientRect?.().top;
    if(Number.isFinite(top)&&(top<64||top>env.window.innerHeight*.6))env.window.scrollTo?.({top:env.window.scrollY+top-76,behavior:'smooth'});
    const heading=$('.check-detail h2');heading?.setAttribute('tabindex','-1');heading?.focus({preventScroll:true});return true;}
  const baseline=event.target.closest('[data-baseline-request]');if(baseline){openRequest(baseline.dataset.baselineRequest,baseline);return true;}
  const request=event.target.closest('[data-request]');if(request){openRequest(request.dataset.request);return true;}
  return false;
}
// One shared tooltip for spots and dots: instant, and it reads the same label assistive tech hears.
function showSpotTip(target,x,y) {
  const tip=$('#spot-tip'),label=target?.getAttribute('aria-label');if(!tip||!label)return;
  viewState.spotTipTarget=target;viewState.spotTipPosition={x,y};
  const outcome=['pass','fail','timeout','cancelled','skipped','inconclusive',RUN.RUNNING,RUN.QUEUED,'reserved',RUN.STOPPING,'idle'].find(name=>target.classList.contains(name)) || 'idle';
  const lines=label.split('\n').map(line=>line.trim()).filter(Boolean);
  let head=label,rest=[];
  if(lines.length>1){[head,...rest]=lines;}
  else{const split=label.indexOf('. Request ');head=split<0?label:label.slice(0,split);rest=split<0?[]:[label.slice(split+2).replace(/\.\s+/g,' · ').replace(/\.$/,'')];}
  tip.innerHTML=`<span class="status-icon" aria-hidden="true">${statusIcons[outcome]}</span><span><strong>${escape(head.replace(/[.:]$/,''))}</strong>${rest.map(line=>`<small>${escape(line)}</small>`).join('')}</span>`;
  tip.hidden=false;
  const bounds=tip.getBoundingClientRect(),left=Math.min(env.window.innerWidth-bounds.width-12,Math.max(12,x+14)),top=y-bounds.height-14<12?y+18:y-bounds.height-14;
  tip.style.transform=`translate(${Math.round(left)}px,${Math.round(top)}px)`;
}
function hideSpotTip() {const tip=$('#spot-tip');if(tip)tip.hidden=true;viewState.spotTipTarget=null;viewState.spotTipPosition=null;}
function refreshSpotTip() {if($('#spot-tip')?.hidden===false){if(viewState.spotTipTarget?.isConnected)showSpotTip(viewState.spotTipTarget,viewState.spotTipPosition.x,viewState.spotTipPosition.y);else hideSpotTip();}}
function positionFieldHelp(popover) {
  const trigger=env.document.getElementById(popover.dataset.helpFor);if(!trigger)return;
  const bounds=trigger.getBoundingClientRect(),gutter=12,width=Math.min(360,env.document.documentElement.clientWidth-gutter*2);
  popover.style.width=`${width}px`;
  const height=popover.getBoundingClientRect().height;
  popover.style.left=`${Math.max(gutter,Math.min(bounds.left,env.document.documentElement.clientWidth-width-gutter))}px`;
  popover.style.top=`${bounds.bottom+8+height<=env.window.innerHeight-gutter?bounds.bottom+8:Math.max(gutter,bounds.top-height-8)}px`;
}
// Arrow keys move between request spots; Enter or Space opens the focused one.
function handleSpotKeydown(event) {
  const spot=event.target.closest('.request-spot, .swarm-dot');
  if(!spot||!['Enter',' ','ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End'].includes(event.key))return false;
  event.preventDefault();if(event.key==='Enter'||event.key===' '){spot.dispatchEvent(new MouseEvent('click',{bubbles:true}));return true;}
  const svg=spot.closest('svg'),spots=$$('[tabindex]',svg),index=spots.indexOf(spot),cols=Number(svg.dataset.columns || 1);
  const delta=event.key==='ArrowLeft'?-1:event.key==='ArrowRight'?1:event.key==='ArrowUp'?-cols:cols;
  const next=event.key==='Home'?0:event.key==='End'?spots.length-1:Math.max(0,Math.min(spots.length-1,index+delta));
  spot.setAttribute('tabindex','-1');spots[next].setAttribute('tabindex','0');spots[next].focus();return true;
}
const reportActions=new Set(['answer-change-page','refresh-performance','keep-run','request-input','toggle-checks','compare-saved','compare-run','show-timeouts','show-response-warnings','timeout-setting','show-failing','show-inconclusive','rerun','choose-next-checks','baseline-dialog']);
async function runReportAction(action,event) {
  if(action==='answer-change-page'){changeAnswerChangePage(event);return true;}
  if(action==='refresh-performance'){loadPerformance({force:true});return true;}
  if(action==='keep-run'){await actions.keepRun();return true;}
  if(action==='request-input'){const heading=$('#request-input-messages');heading?.scrollIntoView({block:'start'});heading?.focus({preventScroll:true});return true;}
  if(action==='toggle-checks'){viewState.checkNavigatorOpen=!viewState.checkNavigatorOpen;$('#result-content').innerHTML=renderChecks(source.detail.report);$('[data-action="toggle-checks"]')?.focus({preventScroll:true});return true;}
  if(action==='compare-saved'){await actions.compareWithBaseline();return true;}
  if(action==='compare-run'){const saved=(source.baselines || []).find(item=>item.run_id===source.detail?.id);await actions.runAgain({baseline:saved?.id});return true;}
  if(action==='show-timeouts'){showTimedOutRequests();return true;}
  if(action==='show-response-warnings'){showFilteredRequests('response_warnings');return true;}
  if(action==='timeout-setting'){const {timeoutKey:key,timeoutSetting:setting}=event.target.closest('[data-action]').dataset,warning=timeoutWarnings(source.detail).find(warning=>warning.key===key);if(warning&&(warning.settings || [warning.setting]).includes(setting)&&!(warning.fixture_settings || []).some(item=>item.setting===setting))await actions.runAgain({focusPath:setting});return true;}
  if(action==='show-failing')showFailingRequests();if(action==='show-inconclusive'){chooseReportTab('results',{anchor:false});const findings=$('#failing-requests');findings?.scrollIntoView?.({block:'start'});findings?.focus({preventScroll:true});}if(action==='rerun')await actions.runAgain();if(action==='choose-next-checks')await actions.chooseNextChecks();if(action==='baseline-dialog')actions.saveBaseline();
  return true;
}
// Returns false for actions outside the run report; otherwise a promise that settles when the action is done.
function handleReportAction(action,event) {return reportActions.has(action)&&runReportAction(action,event);}
function handleReportChange(event) {
  const comparisonFilter=event.target.dataset?.comparisonFilter;
  if(['outcome','check'].includes(comparisonFilter)){
    const container=event.target.closest('[data-comparison-scope]'),report=source.detail?.report;if(!container||!report)return true;
    const scope=container.dataset.comparisonScope;
    if(comparisonFilter==='outcome')viewState.comparisonFilter=event.target.value;else viewState.comparisonCheck=event.target.value;
    for(const content of $$('[data-comparison-scope]'))content.innerHTML=renderComparison(report,{scope:content.dataset.comparisonScope});
    syncComparisonFilters();$(`[data-comparison-scope="${scope}"] [data-comparison-filter="${comparisonFilter}"]`)?.focus({preventScroll:true});return true;
  }
  if(event.target.id==='results-section-jump'){
    env.location.hash=`${linkRun(source.detail.id)}/results/${event.target.value}`;
    scrollReportSection(event.target.value,'results');return true;
  }
  if(event.target.id==='all-requests-filter'){filterAllRequests(event.target.value);return true;}
  if(handleConditionChange(event))return true;
  if(handlePerformanceChange(event))return true;
  if(event.target.id==='performance-target'||event.target.id==='performance-window'){
    if(event.target.id==='performance-target'){viewState.reportView.target=event.target.value;viewState.reportView.window=null;}else viewState.reportView.window=event.target.value;
    loadPerformance({force:true});return true;
  }
  return false;
}
function handleReportKeydown(event) {
  if(handleConditionKeydown(event))return true;
  if(handlePerformanceKeydown(event))return true;
  const reportTab=event.target.closest?.('[data-report-tab]');
  if(reportTab&&['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){
    event.preventDefault();chooseReportTab(event.key==='Home'?'results':event.key==='End'?'performance':reportTab.dataset.reportTab==='performance'?'results':'performance',{focus:true});return true;
  }
  return false;
}
function handleReportToggle(event) {
  if(event.target.matches('[data-timeout-more]'))viewState.timeoutWarningExpansion={id:source.detail?.id,open:event.target.open};
  if(event.target.matches('.all-requests'))viewState.allRequestsOpen=event.target.open;
}
function hoverCondition(spot) {
  if(spot){viewState.conditionHover=spot.dataset.conditionKey;updateConditionFocus(spot);}else{viewState.conditionHover=null;refreshConditionSelection();}
}
// Document and window events of the run report, shared by every page that shows it.
// Each page registers these and adds only its own work around them.
function handleFocusOut(event) {
  if(event.target.closest?.('.request-spot, .swarm-dot'))hideSpotTip();
  if(event.target.closest?.('[data-performance-chart]'))hidePerformanceTooltip();
}
function handlePointerOut(event) {
  if(event.target.closest?.('[data-performance-chart]')&&!event.relatedTarget?.closest?.('[data-performance-chart]'))hidePerformanceTooltip();
  if(event.target.closest?.('.condition-spot')&&!event.relatedTarget?.closest?.('.condition-spot'))hoverCondition(null);
  if(event.target.closest?.('.request-spot, .swarm-dot')&&!event.relatedTarget?.closest?.('.request-spot, .swarm-dot'))hideSpotTip();
}
function handlePointerOver(event) {
  const spot=event.target.closest?.('.request-spot, .swarm-dot');
  if(spot){if(spot.classList?.contains('condition-spot'))hoverCondition(spot);showSpotTip(spot,event.clientX,event.clientY);}else hideSpotTip();
}
function handleFocusIn(event) {
  if(event.target.dataset?.liveSlot!==viewState.mosaicAutoFocus)viewState.mosaicAutoFocus=null;
  const spot=event.target.closest?.('.request-spot, .swarm-dot');
  if(!spot){hideSpotTip();refreshConditionSelection();const plot=event.target.closest?.('[data-performance-chart]');if(plot)inspectPerformanceChart(plot.dataset.performanceChart,performancePlotView(plot.dataset.performanceChart).index??0);return;}
  if(!spot.classList?.contains('condition-spot'))refreshConditionSelection();
  if(spot.classList?.contains('condition-spot'))updateConditionFocus(spot);
  const box=spot.getBoundingClientRect();showSpotTip(spot,box.left+box.width/2,box.top);
}
// True when a performance chart consumed the pointer move.
function handlePointerMove(event) {
  if(handlePerformancePointer(event))return true;
  if(!$('#spot-tip')?.hidden&&event.target.closest?.('.request-spot, .swarm-dot'))showSpotTip(event.target.closest('.request-spot, .swarm-dot'),event.clientX,event.clientY);
  return false;
}
function handleToggle(event) {
  handleReportToggle(event);
  if(event.target.matches('.field-help')&&event.newState==='open')positionFieldHelp(event.target);
}
function handleResize() {$$('.field-help:popover-open').forEach(positionFieldHelp);}
function handleScroll(event) {
  if(event.target.closest?.('.field-help'))return;
  for(const popover of $$('.field-help:popover-open'))popover.hidePopover();
}
function handleDialogClose(event) {if(event.target.id==='test-dialog'&&viewState.conditionDialog)conditionDialogClosed();}
// True when the cancelled dialog belongs to the run report.
function handleDialogCancel(event) {
  if(event.target.id==='test-dialog'){event.preventDefault();closeConditionDialog();return true;}
  if(event.target.id==='request-dialog'){event.preventDefault();closeRequestEvidence();return true;}
  return false;
}
return {displayStatus,badge,probeCondition,probePassed,renderProbeReason,requestStatus,requestOutcome,renderCancellationResults,renderJudgement,renderToolEvaluation,conditionStatus,conditionLimits,conditionInfo,testLabel,scenarioLabel,requestIdentity,requestTiming,requestLabel,requestIdentityContent,renderRequestContext,renderPhases,renderScaleDownResults,renderLoadTestResults,renderGatewayAccessResults,renderMultiUserScenarioResults,renderMultiUserResults,renderPackResults,reportConfig,mainFinding,headlineDetail,runIssues,unfinishedByStop,stopLabel,sameValueAs,unselectedCheck,userStopped,bestKnownCounts,countedRequests,resultGuidance,keyMetric,timingFailureReason,inlineAnswerRequests,responseSavingNote,requestAnswerDifference,renderLoadAcceptance,renderLogprobResults,renderRequestCounts,requestWithEvidence,requestQuestion,renderInlineAnswer,renderCheck,renderServerErrors,renderBaselineSummary,comparisonGroup,baselineIdentity,renderComparison,renderDeployment,renderConfig,renderMosaic,renderAllRequests,renderBeeswarm,conditionSelection,currentConditionView,refreshConditionSelection,updateConditionFocus,conditionGeometry,conditionResults,renderTests,conditionDialogCounts,conditionRequestContext,renderConditionDialog,refreshConditionDialog,openConditionDialog,conditionDialogClosed,closeConditionDialog,jumpConditionPage,handleConditionClick,handleConditionChange,handleConditionKeydown,syncAllRequestsFilter,filterAllRequests,focusMosaicStart,keepButton,renderGuidance,reportSections,reportResultSections,reportRoute,reportRouteKey,reportToken,reportStillShown,sameReportVisit,resetPerformance,syncReportView,announceRunComplete,replaceReportAnchor,chooseReportTab,resultsSections,renderResultsJump,scrollReportSection,updateReportSections,selectedPerformance,syncPerformanceSelection,renderPreparation,renderReportToolbar,observePerformanceCharts,performanceDistributions,performanceSection,performancePlotView,renderPerformanceLineChart,renderPerformanceCompletions,hidePerformanceTooltip,showPerformanceTooltip,inspectPerformanceChart,handlePerformanceKeydown,handlePerformancePointer,handlePerformanceClick,handlePerformanceChange,renderPerformance,loadPerformance,focusComparisonEvidence,revealReportSection,finishPendingReportReveal,showFailingRequests,renderReport,renderChecks,loadFindingEvidence,syncComparisonFilters,liveStopReasons,timeoutSettingLabel,timeoutBreakdown,timeoutWarnings,timeoutDeadline,timeoutFixtureGroups,renderTimeoutWarnings,showTimedOutRequests,requestEvaluation,renderEvaluationEvidence,conditionEvidenceIdentityText,renderConditionEvidenceIdentity,renderRequestEvidenceContext,closeRequestEvidence,optionalProbeRejection,openRequest,$,$$,handleReportNavigationClick,handleMosaicAction,handleReportSelectionClick,handleReportAction,handleReportChange,handleReportKeydown,handleReportToggle,hoverCondition,showSpotTip,hideSpotTip,refreshSpotTip,positionFieldHelp,handleSpotKeydown,handleFocusOut,handlePointerOut,handlePointerOver,handleFocusIn,handlePointerMove,handleToggle,handleResize,handleScroll,handleDialogClose,handleDialogCancel};
}
