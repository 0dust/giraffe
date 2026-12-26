"""The reordered report preserves main's deployment and telemetry evidence."""

import json

import pytest

from giraffe.run_wire import api_report
from tests.test_reporting_merged_features import (
    LAUNCH_EVIDENCE_CASES,
    deployment_comparison,
    gpu_series_limited_report,
    saved_launch_evidence_comparison,
)
from tests.test_spec_decode_reporting import saved_report
from tests.test_ux_results import run_render_checks


@pytest.mark.parametrize("confounded", [False, True])
def test_baseline_explains_deployment_changes_outside_diagnostics(confounded):
    value = api_report(deployment_comparison(confounded=confounded))
    run_render_checks('const value=' + json.dumps(value) + ';const confounded=' + json.dumps(confounded) + r''';
detail(value);
$('#report-baseline-reference').open=true;
const section=$('#baseline-content .comparison-section');
const summary=section.querySelector('.deployment-change');
assert(summary);assert(!summary.closest('details.comparison-support'));
assert.match(summary.textContent,/Deployment change: extension.requested_speculative_config, serving.launch_arguments/);
if(confounded){
 assert.match(section.textContent,/Confounded: multiple unrelated changes/);
 assert.doesNotMatch(summary.textContent,/one intended change/);
}else{
 assert.match(summary.textContent,/\(one intended change\)/);
 assert.doesNotMatch(section.querySelector('.deployment-change').textContent,/Confounded/);
}
assert.match(section.textContent,/not evidence of causality/);
''', dom=True)


@pytest.mark.parametrize("mode", ["speculation", "batching", "whole", "legacy", "unverified", "mixed", "legacy_redaction"])
def test_launch_setting_details_are_visible_beside_the_comparison(mode):
    from tests.test_reporting_merged_features import launch_setting_comparison

    value = api_report(launch_setting_comparison(mode))
    run_render_checks("const value=" + json.dumps(value) + ";const mode=" + json.dumps(mode) + r''';
detail(value);
$('#report-baseline-reference').open=true;
const section=$('#baseline-content .comparison-section');
if(mode==='whole'||mode==='legacy'){
 assert.match(section.textContent,/additional changes within that field are not checked separately/);
}else if(['unverified','mixed','legacy_redaction'].includes(mode)){
 assert.match(section.textContent,/Launch setting comparison unverified/);
 if(mode==='mixed')assert.match(section.textContent,/additional changes within that field are not checked separately/);
 assert.doesNotMatch(section.querySelector('.deployment-change').textContent,/one intended change/);
}else{
 assert.match(section.textContent,/--speculative-config/);
 if(mode==='batching'){
  assert.match(section.textContent,/--max-num-seqs/);
  assert.match(section.textContent,/additional change/);
  assert.match(section.textContent,/16.*32/);
 }
}
''', dom=True)


@pytest.mark.parametrize("mode", LAUNCH_EVIDENCE_CASES)
async def test_saved_launch_evidence_controls_app_deployment_summary(tmp_path, mode):
    redacted, confounded = LAUNCH_EVIDENCE_CASES[mode]
    value = api_report(await saved_launch_evidence_comparison(tmp_path, mode))
    run_render_checks(
        "const value=" + json.dumps(value) + "; const redacted=" + json.dumps(redacted)
        + "; const confounded=" + json.dumps(confounded) + r''';
detail(value);
$('#report-baseline-reference').open=true;
const section=$('#baseline-content .comparison-section');
const summary=section.querySelector('.deployment-change');
assert.match(summary.textContent,/Deployment change: runtime.image/);
assert.equal(/one intended change/.test(summary.textContent),!(redacted||confounded),summary.textContent);
assert.equal(/Confounded: multiple unrelated changes/.test(section.textContent),confounded);
assert.equal(/Launch setting comparison unverified/.test(section.textContent),redacted);
if(redacted){
 const {warnings}=value.baseline.targets[0].configuration_diff.launch_comparison;
 assert(warnings.some(warning=>warning.includes('redacted')&&section.textContent.includes(warning)));
}
''', dom=True)


def test_speculative_metrics_remain_in_active_performance_panel_after_checks():
    value = saved_report(partial=True).model_dump(mode='json')
    run_render_checks('const value=' + json.dumps(value) + r''';
detail(value);
assert(!$('#report-results').hidden);assert($('#report-performance').hidden);
chooseReportTab('performance');
assert(!$('#report-performance').hidden);
const server=$('#performance-server');
assert.match(server.textContent,/Speculative decoding acceptance rate/);
assert.match(server.textContent,/84\.2.*%/);
assert.match(server.textContent,/Partial coverage/i);
assert.match(server.textContent,/Accepted speculative tokens by position/);
assert.match(server.textContent,/zero-based/);
''', dom=True)


def test_series_limited_gpu_failure_remains_in_findings_check_and_performance():
    value = gpu_series_limited_report().model_dump(mode='json')
    run_render_checks('const value=' + json.dumps(value) + r''';
detail(value);
assert.match($('#failing-requests').textContent,/GPU 7: XID changed during observation \(value 79.0\)/);
runViewState.selectedCheck='test:gpu';renderDetail();
const gpuDetails=$('.check-detail');
assert.match(gpuDetails.textContent,/DCGM_FI_DEV_XID_ERROR/);
assert.match(gpuDetails.textContent,/79/);
chooseReportTab('performance');
const server=$('#performance-server');
const errors=server.querySelectorAll('tr').find(row=>row.textContent.startsWith('GPU device errors'));
assert(errors);assert.match(errors.textContent,/79 code/);
assert.match(server.textContent,/Speculative decoding acceptance rate/);
assert(!$('#report-performance').hidden);
''', dom=True)


@pytest.mark.realtime(reason="renders the GPU check in a Node subprocess")
def test_gpu_snapshot_rows_keep_raw_units_device_labels_and_clock_limitations():
    run_render_checks(r''';
const snapshots=[
 {phase:'start',samples:[
  {name:'DCGM_FI_DEV_GPU_UTIL_RATIO',value:.42,unit:'ratio',labels:{UUID:'GPU-7',gpu:'7'}},
  {name:'DCGM_FI_DEV_FB_USED_BYTES',value:1048576,unit:'bytes',stale:true},
  {name:'DCGM_FI_DEV_GPU_TEMP_CELSIUS',value:9223372036854775794,unit:'celsius',invalid_value:true,age_seconds:1},
  {name:'DCGM_FI_DEV_XID_ERROR',value:0,unit:'code'}
 ]},
 {phase:'end',unavailable:['memory','utilization'],gpu_clock_counts:[
  {name:'DCGM_EXP_CLOCK_EVENTS_COUNT',value:0,labels:{gpu:'7',window_size_in_ms:'300000'}},
  {name:'DCGM_EXP_CLOCK_EVENTS_COUNT',value:2,stale:true,
   labels:{gpu:'7',clock_event:'hw_thermal',window_size_in_ms:'300000'}},
  {name:'DCGM_EXP_CLOCK_EVENTS_COUNT',value:9223372036854775794,invalid_value:true,stale:true,
   labels:{gpu:'7',clock_event:'hw_slowdown',window_size_in_ms:'300000'}},
  {name:'DCGM_EXP_CLOCK_EVENTS_COUNT',value:0,
   labels:{gpu:'7',clock_event:'hw_power_brake',window_size_in_ms:'300000'}}
 ]}
];
detail(report([check('gpu','inconclusive',{summary:'The final GPU scrape has no fresh measurements.',
 metrics:{snapshots,completed:1,attempted:2}})]));
runViewState.selectedCheck='local:gpu';renderDetail();
const [start,end]=$('.check-detail').querySelectorAll('.metric-table');
assert.match(start.textContent,/UUID=GPU-7 · gpu=7/);
assert.match(start.textContent,/0\.42 ratioScrape only/);
assert.match(start.textContent,/1048576 bytesStale/);
assert.match(start.textContent,/DCGM_FI_DEV_GPU_TEMP_CELSIUSUnavailable1 s old/);
assert.match(start.textContent,/DCGM_FI_DEV_XID_ERROR0 codeScrape only/);
assert.doesNotMatch(start.textContent,/922337/);
assert.match(end.textContent,/Unavailable: Memory, Utilization/);
assert.match(end.textContent,/Count unavailableExporter placeholder/);
assert.match(end.textContent,/2 samplesStale · Rolling count over 300 s/);
assert.match(end.textContent,/window_size_in_ms=300000Count unavailableStale · Rolling count over 300 s/);
assert.match(end.textContent,/window_size_in_ms=3000000 samplesRolling count over 300 s/);
assert.doesNotMatch(end.textContent,/922337/);
assert.match($('.metrics-grid').textContent,/Telemetry snapshots1 \/ 2/);
''', dom=True)
