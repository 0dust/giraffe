import json
import re
import shlex
from pathlib import Path

import httpx
import pytest
import yaml

from giraffe.cli import main, parser
from giraffe.models import CHECK_NAMES, DEFAULT_CHECKS, RunConfig
from giraffe.planning import request_plan
from giraffe.open_files import open_file_guard
from tests.fake_endpoint import FakeEndpoint


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / 'examples').iterdir())
README = (ROOT / 'README.md').read_text()
RUNNING = (ROOT / 'docs' / 'running.md').read_text()
DOCUMENTS = [README, RUNNING, *((ROOT / 'docs' / name).read_text()
                               for name in ('workloads.md', 'resources.md', 'offline.md'))]


@pytest.mark.parametrize('path', EXAMPLES, ids=lambda path: path.name)
def test_examples_validate_and_preview_without_traffic(path, monkeypatch, capsys):
    def no_traffic(*args, **kwargs):
        pytest.fail('Documentation validation sent traffic')

    monkeypatch.setattr(httpx.AsyncClient, 'send', no_traffic)
    assert main(['validate', '--config', str(path)]) == 0
    validated = capsys.readouterr()
    assert 'Configuration is valid. No traffic was sent.' in validated.out
    assert 'Warning:' not in validated.out
    assert not validated.err
    assert main(['validate', '--config', str(path), '--output-format', 'json']) == 0
    validation = json.loads(capsys.readouterr().out)
    assert 'migration_notes' not in validation
    assert validation['warnings'] == []
    assert main(['preview', '--config', str(path)]) == 0
    preview = json.loads(capsys.readouterr().out)
    config = RunConfig.model_validate(yaml.safe_load(path.read_text()))
    assert preview['config'] == config.model_dump(mode='json')
    plan = request_plan(config)
    guard = open_file_guard(config)
    expected = {**plan, "open_files": guard, "resource_warnings": guard["warnings"],
                "resource_issues": [dict(issue, blocking=True) for issue in guard["errors"]]
                + [dict(issue, blocking=False) for issue in guard["warnings"]]}
    expected["warnings"] = plan["warnings"] + [issue["msg"] for issue in guard["warnings"]]
    assert preview['request_plan'] == expected
    assert all(quota is None or quota >= plan['conservative_requests_per_target']
               for quota in plan['target_quotas'].values()), plan['warnings']
    notices = [notice for name in ('time_warnings', 'request_warnings', 'load_warnings',
                                  'concurrency_warnings') for notice in plan[name]]
    assert set(plan['warnings']) == {notice['msg'] for notice in notices}
    assert all(notice['fields'] for notice in notices)
    assert {notice['kind'] for notice in plan['request_warnings']} <= {'adaptive_risk', 'incomplete_coverage'}
    assert {notice['kind'] for notice in plan['time_warnings']} <= {'estimate_risk', 'incomplete_coverage'}



def test_readme_quickstart_uses_shared_defaults_and_model_discovery():
    install = README.split('### 1. Install\n', 1)[1].split('\n### ', 1)[0]
    assert 'git clone' not in install
    assert 'python3 -m venv .venv' in install
    assert 'source .venv/bin/activate' in install
    assert 'python -m pip install "giraffe-llm==0.1.0a3"' in install
    block = README.split('### 2. Start your run\n', 1)[1].split('\n### ', 1)[0]
    command = next(line for line in block.splitlines() if line.startswith('giraffe run '))
    assert command == 'giraffe run --url http://127.0.0.1:11434/v1'
    args = parser().parse_args(shlex.split(command)[1:])
    assert args.model is None
    assert args.checks is None
    assert ', '.join(DEFAULT_CHECKS) in block
    assert 'auto-detected when only one is served' in block
    assert '--model MODEL_ID' in block
    assert '10,000 ms' in block and '--first-output-ms' in block


@pytest.mark.realtime(reason='Runs the README command against a loopback server that answers one request at a time')
@pytest.mark.parametrize(('product', 'exit_code', 'correct'), [('36', 0, 4), ('It is 36', 1, 2)], ids=['right', 'wrong'])
def test_readme_request_pack_example_scores_answers(product, exit_code, correct, tmp_path, monkeypatch):
    section = README.split('### 3. Test your own prompts\n', 1)[1].split('\n### ', 1)[0]
    assert '(#3-test-your-own-prompts)' in README
    pack = re.search(r'```json\n(.*?)```', section, re.DOTALL).group(1)
    # One line: Windows users paste this into PowerShell, which has no backslash continuation.
    command, = re.search(r'```sh\n(.*?)```', section, re.DOTALL).group(1).splitlines()
    args = shlex.split(command)[1:]
    url, path = args.index('--url') + 1, args[args.index('--request-pack') + 1]
    assert f'Save this example as `{path}`' in section
    monkeypatch.chdir(tmp_path)
    Path(path).write_text(pack)
    # Fixed replies, so a wrong scorer or expected answer in the README fails here.
    replies = {'What is 3 times 12?': product, 'Where is the Eiffel Tower?': 'The Eiffel Tower is in Paris.'}
    monkeypatch.setattr(FakeEndpoint, '_answer', staticmethod(
        lambda prompt: next((reply for start, reply in replies.items() if prompt.startswith(start)), 'OK')))
    # One slot: the command must reach a verdict without overlapping responses.
    with FakeEndpoint(service_slots=1) as endpoint:
        args[url] = endpoint.url
        assert main([*args, '--output', 'run']) == exit_code
    report = json.loads(Path('run', 'report.json').read_text())
    scores = [request['score'] for request in report['requests'] if request['fixture_id'].startswith('pack:')]
    assert (len(scores), scores.count(True)) == (4, correct)


def test_docs_use_current_flags_and_describe_output_controls():
    # Runnable examples teach the current interface; removed flags are not documented.
    for document in DOCUMENTS:
        for block in re.findall(r'```sh\n(.*?)```', document, re.DOTALL):
            assert '--concurrency' not in block
    for document in (README, RUNNING):
        for flag in ('--concurrency ', '--nonstream', '--structured-output', '--tool-calling', '`--metrics`'):
            assert flag not in document
    assert '--output-format json' in README and '--json' in README
    assert '--checks' in README and '--verbose' in README


@pytest.mark.parametrize('command', ['run', 'cold-start'])
def test_running_guide_exit_codes_match_cli_help(command, capsys):
    with pytest.raises(SystemExit) as result:
        main([command, '--help'])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert 'request_options' in help_text
    assert 'https://github.com/0dust/giraffe/blob/main/examples/reasoning.yaml' in help_text
    rows = re.findall(r'^\| `([0-4])` \| ([^|]+) \|$', RUNNING, re.MULTILINE)
    assert len(rows) == 5
    for code, meaning in rows:
        assert re.search(rf'^  {code}  {re.escape(meaning.lower())}$', help_text, re.MULTILINE)


@pytest.mark.parametrize('block', [block for document in DOCUMENTS
                                  for block in re.findall(r'```yaml\n(.*?)```', document, re.DOTALL)],
                         ids=lambda block: 'targets' if block.startswith('targets:') else 'traffic')
def test_documented_yaml_settings_validate_and_cover_fixed_work(block):
    values = yaml.safe_load(block)
    if 'steps' in values:
        # The Action example is workflow YAML, rather than a run config.
        action = next(step for step in values['steps'] if step.get('uses', '').startswith('0dust/giraffe@'))
        inputs = action['with']
        parser().parse_args(['run', '--url', inputs['url'], '--checks', inputs['checks'],
                             '--fail-on', inputs['fail-on']])
        return
    values.setdefault('targets', [{'name': 'local', 'url': 'http://localhost/v1', 'model': 'example'}])
    config = RunConfig.model_validate(values)
    plan = request_plan(config)
    assert all(quota is None or quota >= plan['known_per_target'] for quota in plan['target_quotas'].values())


@pytest.mark.parametrize('command', [line for document in DOCUMENTS
                                     for block in re.findall(r'```sh\n(.*?)```', document, re.DOTALL)
                                     for line in block.replace('\\\n', ' ').splitlines()
                                     if line.startswith('giraffe ')])
def test_documented_shell_commands_use_supported_cli_flags(command):
    args = shlex.split(command)[1:]
    if '>' in args:
        args = args[:args.index('>')]
    parser().parse_args(args)


def test_readme_catalog_matches_available_checks():
    section = README.split('## Tests\n', 1)[1].split('\n## ', 1)[0]
    rows = re.findall(r'^\| ([^|]+) · `([a-z_]+)` \|', section, re.MULTILINE)
    assert len(rows) == len(CHECK_NAMES)
    assert {check_id: title.strip() for title, check_id in rows} == CHECK_NAMES


@pytest.mark.parametrize('name', ['local', 'vllm', 'llamacpp', 'lmdeploy', 'tgi', 'tensorrt-llm', 'sglang', 'mlx-lm'])
def test_engine_examples_inherit_shared_defaults(name):
    values = yaml.safe_load((ROOT / 'examples' / f'{name}.yaml').read_text())
    assert 'checks' not in values
    config = RunConfig.model_validate(values)
    assert config.checks == list(DEFAULT_CHECKS)
    assert not request_plan(config)['warnings']


def test_mlx_lm_example_uses_default_port_and_metrics_profile():
    values = yaml.safe_load((ROOT / 'examples' / 'mlx-lm.yaml').read_text())
    target = RunConfig.model_validate(values).targets[0]
    assert target.url == 'http://127.0.0.1:8080/v1'
    assert target.metrics_profile == 'mlx-lm'
    assert 'examples/mlx-lm.yaml' in README


def test_llamacpp_example_uses_default_port_and_metrics_profile():
    values = yaml.safe_load((ROOT / 'examples' / 'llamacpp.yaml').read_text())
    target = RunConfig.model_validate(values).targets[0]
    assert target.url == 'http://127.0.0.1:9931/v1'
    assert target.metrics_url == 'http://127.0.0.1:9931/metrics'
    assert target.metrics_profile == 'llamacpp'


def test_sglang_example_uses_default_port_and_metrics_profile():
    values = yaml.safe_load((ROOT / 'examples' / 'sglang.yaml').read_text())
    target = RunConfig.model_validate(values).targets[0]
    assert target.url == 'http://127.0.0.1:30000/v1'
    assert target.metrics_profile == 'sglang'
    assert 'examples/sglang.yaml' in README


def test_reasoning_example_preserves_request_options():
    values = yaml.safe_load((ROOT / 'examples' / 'reasoning.yaml').read_text())
    config = RunConfig.model_validate(values)
    assert config.request_options == {'reasoning_effort': 'low'}
    assert config.max_output_tokens == 2048

    values.update(yaml.safe_load(
        'request_options: {chat_template_kwargs: {enable_thinking: false}}'))
    config = RunConfig.model_validate(values)
    assert config.request_options == {'chat_template_kwargs': {'enable_thinking': False}}


def test_reasoning_example_is_linked_from_readme_and_running_guide():
    assert 'examples/reasoning.yaml' in README
    assert 'https://github.com/0dust/giraffe/blob/main/examples/reasoning.yaml' in RUNNING
    example = (ROOT / 'examples' / 'reasoning.yaml').read_text()
    for document in (example, RUNNING):
        text = ' '.join(document.replace('`', '').replace('#', '').split())
        assert 'GPT-OSS takes low, medium or high' in text
        assert 'none falls back to low and still reasons' in text
        assert 'request_options are defaults for ordinary requests' in text
        assert 'case can override a matching key' in text
        assert 'Gateway access probes use their own options.' in text


def test_scale_down_example_resolves_existing_fixtures_and_keeps_followup_capacity():
    from giraffe.fixtures import builtin_fixtures
    from giraffe.models import required_concurrency
    from giraffe.scale_down import resolve_fixtures

    values = yaml.safe_load((ROOT / 'examples' / 'scale-down.yaml').read_text())
    config = RunConfig.model_validate(values)
    long, followup = resolve_fixtures(config.scale_down, builtin_fixtures(config))
    assert long.fixture_id == config.scale_down.long_fixture
    assert followup.fixture_id == config.scale_down.followup_fixture
    assert required_concurrency(config)['peak'] > config.scale_down.long_cohort_size
    assert config.scale_down.max_duration_seconds <= config.max_duration_seconds


def test_documented_scale_down_custom_fixtures_load_with_existing_scorers(tmp_path):
    from giraffe.fixtures import load_custom_fixtures

    workloads = (ROOT / 'docs' / 'workloads.md').read_text()
    section = workloads.split('## Scale-down continuity\n', 1)[1]
    block = re.search(r'```json\n(.*?)```', section, re.DOTALL).group(1)
    path = tmp_path / 'representative.json'
    path.write_text(block)
    fixtures = load_custom_fixtures(str(path))
    assert [(fixture.fixture_id, fixture.scorer) for fixture in fixtures] == [
        ('representative.long', 'contains'), ('representative.short', 'exact')]
