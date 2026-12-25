"""Launch notes and traffic headlines preserve warning and count semantics."""


import pytest

from tests.test_ux_catalogue import browser_logic


@pytest.mark.realtime(reason="browser_logic runs node")
def test_setting_warnings_keep_warning_styles():
    browser_logic(r'''
assert.match(renderSettingIssues([{msg:'Real warning',fields:['concurrency']}],'warning'),/notice warning setting-issue/);
''')


def test_unknown_request_headline_and_other_count_labels():
    browser_logic(r'''
for(const count_kind of ['bounded','exact','estimate']){
 assert.equal(setupPlanCount({request_count_label:'Unknown',count_kind}),'Requests depend on response time');
}
for(const [plan,expected] of [
 [{request_count_label:'1',count_kind:'exact',planned_total:1},'1 request planned'],
 [{request_count_label:'20',count_kind:'exact',planned_total:20},'20 requests planned'],
 [{request_count_label:'≈20',count_kind:'estimate'},'≈20 requests'],
 [{request_count_label:'Unknown + 20',count_kind:'bounded'},'20 known planned requests + adaptive checks'],
 [{request_count_label:'Unknown + ≈20',count_kind:'bounded'},'≈20 expected requests + adaptive checks'],
 [{count_kind:'exact',planned_total:1},'1 request planned'],
 [{count_kind:'estimate',planned_total:20},'About 20 requests'],
 [{count_kind:'bounded',known_total:20},'20 known planned requests + adaptive checks'],
])assert.equal(setupPlanCount(plan),expected);
''')
