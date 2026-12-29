"""app.js is a real ES module: it uses only what it imports, and imports only what it uses."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[1] / "src/giraffe/static"


def _imports(source: str, module: str) -> list[str]:
    match = re.search(r"^import \{([^}]*)\} from '\./" + re.escape(module) + r"[^']*';$", source, re.M)
    return [name.strip() for name in match.group(1).split(",")]


def _view_names(source: str) -> list[str]:
    return re.search(r"^const \{([^}]*)\}=runView;$", source, re.M).group(1).split(",")


def _uses(source: str, name: str) -> bool:
    body = "\n".join(line for line in source.split("\n")
                     if not line.startswith("import {") and not line.endswith("}=runView;")).replace("...", " ")
    return re.search(r"(?<![\w$.])" + re.escape(name) + r"(?![\w$])", body) is not None


def test_app_imports_and_view_names_are_all_used():
    source = (STATIC / "app.js").read_text()
    for module in ("form-config.mjs", "run-view.mjs"):
        unused = [name for name in _imports(source, module) if not _uses(source, name)]
        assert unused == [], f"app.js imports unused names from {module}: {unused}"
    unused = [name for name in _view_names(source) if not _uses(source, name)]
    assert unused == [], f"app.js takes unused names from the run view: {unused}"


def test_run_view_module_has_no_imports():
    assert not re.search(r"^\s*import\s", (STATIC / "run-view.mjs").read_text(), re.M)


def _node(script: str) -> subprocess.CompletedProcess:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to load app.js")
    return subprocess.run([node, "--input-type=module", "-"], input=script, capture_output=True, text=True, timeout=60)


@pytest.mark.realtime(reason="runs the UI modules in a Node subprocess")
def test_a_name_app_js_does_not_import_is_a_reference_error_under_the_test_loader():
    source = (STATIC / "app.js").read_text()
    assert "keepButton" in _view_names(source)
    broken = re.sub(r"(^const \{[^}]*?),keepButton(,[^}]*\}=runView;$)", r"\1\2", source, flags=re.M)
    assert broken != source
    # app.js's own code calls keepButton while rendering a run without a report; without the name it throws.
    render = r"""
import assert from 'node:assert/strict';
const {loadApp}=await import(process.env.GIRAFFE_TEST_APP_VM);
const outcomes=[];
for(const source of [ORIGINAL,BROKEN]){
  const main={innerHTML:''};
  const context={assert,structuredClone,document:{querySelector:q=>q==='#main'?main:null,querySelectorAll:()=>[],addEventListener(){}},window:{addEventListener(){}}};
  const app=await loadApp(context,{source});
  outcomes.push(app.run(`(()=>{patchHTML=(element,html)=>{element.innerHTML=html;};
    state.detail={id:'stopped',state:'interrupted',error:'Stopped',stop_kind:'user',report:null,summary:{overall:'inconclusive',abort_reason:'Cancelled by user',checks:[],request_counts:null}};
    try{renderDetail();return 'rendered';}catch(error){return error.name+': '+error.message;}})()`));
}
assert.equal(outcomes[0],'rendered');
assert.equal(outcomes[1],'ReferenceError: keepButton is not defined');
""".replace("ORIGINAL", json.dumps(source)).replace("BROKEN", json.dumps(broken))
    result = _node(render)
    assert result.returncode == 0, result.stderr


@pytest.mark.realtime(reason="runs the UI modules in a Node subprocess")
def test_test_code_cannot_replace_run_view_functions_that_app_js_does_not_hold():
    script = r"""
import assert from 'node:assert/strict';
const {loadApp}=await import(process.env.GIRAFFE_TEST_APP_VM);
const app=await loadApp({document:{querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){}},window:{addEventListener(){}}});
assert.equal(app.run('typeof renderComparison'),'function');
assert.throws(()=>app.run('renderComparison=()=>""'),{name:'TypeError'});
assert.throws(()=>app.run('keepButton=()=>""'),{name:'TypeError'});
"""
    result = _node(script)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("event, handler", [
    ("focusout", "handleFocusOut"), ("pointerout", "handlePointerOut"), ("pointerover", "handlePointerOver"),
    ("focusin", "handleFocusIn"), ("scroll", "handleScroll"), ("close", "handleDialogClose"),
    ("cancel", "handleDialogCancel"), ("toggle", "handleToggle"), ("pointermove", "handlePointerMove"),
    ("resize", "handleResize")])
def test_both_pages_register_the_run_views_own_event_handler(event, handler):
    """The UI and the exported report share one implementation of each run report event."""
    run_view = (STATIC / "run-view.mjs").read_text()
    assert re.search(rf"^function {handler}\(", run_view, re.M)
    for page, prefix in (("app.js", ""), ("report-view.mjs", "view.")):
        source = (STATIC / page).read_text()
        # Each registration up to the next one; a listener may add its own work around the handler.
        registrations = re.findall(rf"addEventListener\('{event}',(.*?)(?=addEventListener\(|\Z)", source, re.S)
        assert len(registrations) == 1, (page, event, registrations)
        assert f"{prefix}{handler}" in registrations[0], (page, registrations[0])


def test_the_export_page_holds_no_copy_of_run_view_event_logic():
    page = (STATIC / "report-view.mjs").read_text()
    for selector in (".request-spot, .swarm-dot", ".field-help:popover-open", "[data-performance-chart]", ".condition-spot"):
        assert selector not in page
