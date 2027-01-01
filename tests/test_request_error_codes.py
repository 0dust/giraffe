"""Request diagnostic codes: static pairing gate, closed list, coverage gate."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import httpx
import pytest

import giraffe
from giraffe import clock
from giraffe import reason_codes as rc
from giraffe.client import LLMClient
from giraffe.models import RequestSpec, RunConfig, Target
from tests.virtual_clock import run_virtual

SRC = Path(giraffe.__file__).parent
TESTS = Path(__file__).parent

# Codes whose sentence names an exception class; every other code writes exception_class=None.
CLASS_CODES = {rc.REQUEST_FAILED, rc.TRANSPORT_TIMEOUT, rc.NOT_PREPARED, rc.CLIENT_FAILURE}
# Writes of an attribute or key named ``error`` that are not request records: (module, receiver source).
NOT_REQUEST_RECORDS = {
    ("logprobs.py", "self"),        # LogprobCollector.error, an evidence outcome
    ("storage.py", "self"),         # run lock holder
    ("storage.py", "fields"),       # run metadata dict
    ("storage.py", "target"),       # run metadata dict
    ("web.py", "work"),             # run metadata dict
    ("web.py", "meta"),             # run metadata dict
    ("web.py", "job['meta']"),      # run metadata dict
}
# Code expressions that are not literal codes, keyed by (module, source text), each with its reason.
NON_LITERAL_CODES = {
    ("client.py", "exc.code"): "_ProtocolError carries a code checked at every raise",
    ("request_engine.py", "stop_code"): "computed by the three-way condition just above the constructor",
    ("request_engine.py", "latched_code"): "looked up in _REQUEST_STOPS, whose codes the stop ladder test asserts",
    ("request_engine.py", "record.error_code"): "live snapshot copies the record's own code",
}
# The live snapshot is a dict of selected fields; it copies the code, not the class (enum-request section 4).
NO_CLASS_WRITES = {("request_engine.py", "request_snapshot")}


def _code_value(node: ast.AST) -> str | None:
    """The code a literal or ``rc.NAME`` / ``reason_codes.NAME`` reference names."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id in {"rc", "reason_codes"}):
        value = getattr(rc, node.attr, None)
        return value if isinstance(value, str) else None
    return None


def _check_pair(module: str, where: str, code: ast.AST | None, cls: ast.AST | None,
                lineno: int, need_class=True) -> list[str]:
    problems = []
    if code is None:
        return [f"{module}:{lineno}: {where} writes error without error_code"]
    if need_class and cls is None:
        problems.append(f"{module}:{lineno}: {where} writes error without exception_class")
    if isinstance(code, ast.IfExp):
        return [*_check_pair(module, where, code.body, cls, lineno, False),
                *_check_pair(module, where, code.orelse, cls, lineno, False), *problems]
    value = _code_value(code)
    if value is None:
        if (module, ast.unparse(code)) not in NON_LITERAL_CODES:
            problems.append(f"{module}:{lineno}: {where} uses unregistered code expression {ast.unparse(code)!r}")
        return problems
    no_class = isinstance(cls, ast.Constant) and cls.value is None
    if value not in rc.REQUEST_ERROR_CODES:
        problems.append(f"{module}:{lineno}: {where} uses unknown code {value!r}")
    elif cls is not None and value not in CLASS_CODES and not no_class:
        problems.append(f"{module}:{lineno}: {where} sets exception_class with {value!r}")
    elif no_class and value in CLASS_CODES:
        problems.append(f"{module}:{lineno}: {where} writes {value!r} with exception_class=None")
    return problems


def _tuple_rows(value: ast.AST, width: int) -> list[list[ast.AST]] | None:
    """Each alternative row of a tuple value (a conditional value has one per arm)."""
    if isinstance(value, ast.Tuple) and len(value.elts) == width:
        return [value.elts]
    if isinstance(value, ast.IfExp):
        body, orelse = _tuple_rows(value.body, width), _tuple_rows(value.orelse, width)
        if body is not None and orelse is not None:
            return body + orelse
    return None


def _assignment(module: str, node: ast.Assign) -> list[str]:
    problems = []
    for target in node.targets:
        elts = target.elts if isinstance(target, ast.Tuple) else [target]
        names = {}
        for index, elt in enumerate(elts):
            if isinstance(elt, ast.Attribute):
                names.setdefault(ast.unparse(elt.value), {})[elt.attr] = index
        for receiver, fields in names.items():
            if (module, receiver) in NOT_REQUEST_RECORDS or not {"error", "error_code"} & fields.keys():
                continue
            where = f"{receiver}.error assignment"
            if "error" not in fields:
                problems.append(f"{module}:{node.lineno}: {receiver}.error_code assignment writes error_code without error")
                continue
            if "error_code" not in fields:
                problems.append(f"{module}:{node.lineno}: {where} writes error without error_code")
                continue
            if "exception_class" not in fields:
                problems.append(f"{module}:{node.lineno}: {where} writes error without exception_class")
                continue
            rows = _tuple_rows(node.value, len(elts)) if isinstance(target, ast.Tuple) else None
            if rows is None:
                problems.append(f"{module}:{node.lineno}: {where} value is not a same-width tuple")
                continue
            for row in rows:
                problems += _check_pair(module, where, row[fields["error_code"]],
                                        row[fields["exception_class"]], node.lineno)
    return problems


def _call(module: str, node: ast.Call) -> list[str]:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
    keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
    if name == "_ProtocolError":
        if len(node.args) != 2 or node.keywords:
            return [f"{module}:{node.lineno}: _ProtocolError needs (code, message)"]
        return _check_pair(module, "_ProtocolError", node.args[0], None, node.lineno, False)
    if name in {"RequestRecord", "update"} and "error_code" in keywords and "error" not in keywords:
        return [f"{module}:{node.lineno}: {name}(error_code=…) writes error_code without error"]
    if name == "RequestRecord" and "error" in keywords:
        return _check_pair(module, "RequestRecord(error=…)", keywords.get("error_code"),
                           keywords.get("exception_class"), node.lineno)
    if name == "setattr" and len(node.args) >= 2 and _code_value(node.args[1]) == "error":
        return [f"{module}:{node.lineno}: setattr(..., 'error', ...) bypasses the code pairing"]
    if isinstance(func, ast.Attribute) and name == "update" and "error" in keywords:
        receiver = ast.unparse(func.value)
        if (module, receiver) in NOT_REQUEST_RECORDS:
            return []
        return _check_pair(module, f"{receiver}.update(error=…)", keywords.get("error_code"),
                           keywords.get("exception_class"), node.lineno,
                           (module, receiver) not in NO_CLASS_WRITES)
    if name == "model_copy" and isinstance(keywords.get("update"), ast.Dict):
        update = {_code_value(key): value for key, value in zip(keywords["update"].keys, keywords["update"].values)
                  if key is not None}
        if "error_code" in update and "error" not in update:
            return [f"{module}:{node.lineno}: model_copy(update={{'error_code': …}}) writes error_code without error"]
        if "error" in update:
            return _check_pair(module, "model_copy(update={'error': …})", update.get("error_code"),
                               update.get("exception_class"), node.lineno)
    return []


def pairing_violations(source: str, module: str) -> list[str]:
    """Every write of a request ``error`` names a registered code and exception_class in the same statement."""
    problems = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign):
            problems += _assignment(module, node)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and isinstance(node.target, ast.Attribute) \
                and node.target.attr in {"error", "error_code"} and (module, ast.unparse(node.target.value)) not in NOT_REQUEST_RECORDS:
            problems.append(f"{module}:{node.lineno}: annotated or augmented error write")
        elif isinstance(node, ast.Call):
            problems += _call(module, node)
    return problems


def test_every_request_error_write_carries_a_registered_code_and_class():
    problems, protocol_raises = [], 0
    for path in sorted(SRC.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        problems += pairing_violations(source, path.name)
        protocol_raises += source.count("raise _ProtocolError(")
    assert problems == []
    assert protocol_raises == 51


@pytest.mark.parametrize(("source", "problem"), [
    ("record.error = 'x'", "without error_code"),
    ("record.status, record.error = 'failed', 'x'", "without error_code"),
    ("record.error, record.error_code = 'x', rc.REQUEST_FAILED", "without exception_class"),
    ("record.error, record.error_code, record.exception_class = 'x', 'made_up', None", "unknown code"),
    ("record.error, record.error_code, record.exception_class = 'x', rc.USER_STOP, 'ConnectError'",
     "sets exception_class"),
    ("record.error, record.error_code, record.exception_class = ('a', rc.USER_STOP, None) if x else ('b', 'nope', None)",
     "unknown code"),
    ("record.error, record.error_code, record.exception_class = 'x', some_code, None", "unregistered code expression"),
    ("record.error, record.error_code, record.exception_class = values", "same-width tuple"),
    ("RequestRecord(id='a', error='x')", "without error_code"),
    ("RequestRecord(id='a', error='x', error_code=rc.CLIENT_FAILURE)", "without exception_class"),
    ("record.model_copy(update={'error': 'x'})", "without error_code"),
    ("row.update(error='x')", "without error_code"),
    ("setattr(record, 'error', 'x')", "bypasses"),
    ("raise _ProtocolError('message only')", "needs (code, message)"),
    ("raise _ProtocolError('not_a_code', 'message')", "unknown code"),
    # A code that names an exception class needs a class expression, not None.
    *[(f"record.error, record.error_code, record.exception_class = 'x', rc.{name}, None", "exception_class=None")
      for name in ("REQUEST_FAILED", "TRANSPORT_TIMEOUT", "NOT_PREPARED", "CLIENT_FAILURE")],
    ("RequestRecord(id='a', error='x', error_code=rc.NOT_PREPARED, exception_class=None)", "exception_class=None"),
    ("record.model_copy(update={'error': 'x', 'error_code': 'request_failed', 'exception_class': None})",
     "exception_class=None"),
    ("record.error, record.error_code, record.exception_class = 'x', rc.REQUEST_FAILED if a else rc.USER_STOP, None",
     "exception_class=None"),
    # A code written without its sentence in the same statement.
    ("record.error_code = rc.USER_STOP", "error_code without error"),
    ("record.status, record.error_code = 'failed', rc.USER_STOP", "error_code without error"),
    ("RequestRecord(id='a', error_code=rc.USER_STOP)", "error_code without error"),
    ("record.model_copy(update={'error_code': rc.USER_STOP})", "error_code without error"),
    ("row.update(error_code=rc.USER_STOP)", "error_code without error"),
    ("record.error_code += 'x'", "annotated or augmented"),
])
def test_pairing_gate_rejects_unpaired_writes(source, problem):
    found = pairing_violations(source, "synthetic.py")
    assert found and all(problem in item for item in found[:1]), found


@pytest.mark.parametrize("source", [
    "record.error, record.error_code, record.exception_class = 'x', rc.REQUEST_FAILED, type(exc).__name__",
    "record.error, record.error_code, record.exception_class = ('a', rc.USER_STOP, None) if x else ('b', rc.REQUEST_DEADLINE, None)",
    "RequestRecord(id='a', error='x', error_code=rc.NOT_PREPARED, exception_class=kind)",
    "raise _ProtocolError(rc.INVALID_JSON, 'malformed JSON in response')",
    "self.error = None",
])
def test_pairing_gate_accepts_paired_writes(source):
    module = "logprobs.py" if source.startswith("self.") else "synthetic.py"
    assert pairing_violations(source, module) == []


def test_pairing_gate_fails_when_a_real_site_loses_its_code():
    # Mutant of the real client: drop the code from one tuple write.
    source = (SRC / "client.py").read_text(encoding="utf-8")
    original = 'record.status, record.error, record.error_code, record.exception_class = (\n                "cancelled", "run cancelled", rc.EXTERNAL_CANCELLATION, None)'
    assert original in source
    mutant = source.replace(original, 'record.status, record.error = "cancelled", "run cancelled"')
    assert any("without error_code" in item for item in pairing_violations(mutant, "client.py"))


EXPECTED_REQUEST_ERROR_CODES = [
    "client_failure", "content_after_finish", "context_length_rejected", "endpoint_error_reported",
    "endpoint_unresponsive", "error_threshold", "external_cancellation", "gateway_probe_reply_unusable",
    "http_error_status", "identity_changed", "identity_unavailable", "intentional_cancellation",
    "intentional_deadline", "invalid_assistant_message", "invalid_choices", "invalid_finish_reason",
    "invalid_gateway_usage", "invalid_json", "invalid_request_id", "invalid_text", "invalid_tool_call",
    "load_stage_cancelled", "malformed_stream", "memory_limit", "no_answer_output", "not_prepared",
    "rate_limit_threshold", "reasoning_budget_exhausted", "request_deadline", "request_failed",
    "response_too_large", "run_duration_limit", "server_rejected", "server_shutdown", "transport_timeout",
    "unexpected_content_encoding", "unexpected_content_type", "unusable_finish_reason", "user_stop",
]


def test_request_error_codes_are_a_closed_snapshot():
    assert sorted(rc.REQUEST_ERROR_CODES) == EXPECTED_REQUEST_ERROR_CODES
    assert len(EXPECTED_REQUEST_ERROR_CODES) == 39
    assert sorted(rc.CLIENT_SETUP_ERROR_CODES) == ["api_key_env_not_set", "header_env_not_set"]
    assert not rc.CLIENT_SETUP_ERROR_CODES & rc.REQUEST_ERROR_CODES


def _reads_error_code(node: ast.AST) -> bool:
    """``x.error_code``, ``x["error_code"]`` or ``x.get("error_code")``."""
    return any(isinstance(part, ast.Attribute) and part.attr == "error_code"
               or isinstance(part, ast.Subscript) and _code_value(part.slice) == "error_code"
               or isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and part.func.attr == "get"
               and part.args and _code_value(part.args[0]) == "error_code"
               for part in ast.walk(node))


def _parametrized_values(function: ast.AST, module_values: dict, name: str) -> list[ast.AST]:
    """The values ``pytest.mark.parametrize`` feeds to one argument, when written out literally."""
    values = []
    for decorator in function.decorator_list:
        if not (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "parametrize" and len(decorator.args) >= 2):
            continue
        names, rows = decorator.args[:2]
        names = ([part.strip() for part in names.value.split(",")] if isinstance(names, ast.Constant)
                 else [_code_value(part) for part in getattr(names, "elts", [])])
        if name not in names:
            continue
        rows = module_values.get(rows.id, rows) if isinstance(rows, ast.Name) else rows
        if isinstance(rows, ast.Starred):
            rows = rows.value
        for row in getattr(rows, "elts", []):
            if isinstance(row, ast.Starred):
                row = module_values.get(row.value.id, row.value) if isinstance(row.value, ast.Name) else row.value
                values += [part for part in getattr(row, "elts", [])]
                continue
            if isinstance(row, ast.Call) and isinstance(row.func, ast.Attribute) and row.func.attr == "param":
                row = ast.Tuple(elts=row.args) if len(names) > 1 else (row.args[0] if row.args else None)
            if len(names) == 1:
                values.append(row)
            elif isinstance(row, ast.Tuple) and len(row.elts) == len(names):
                values.append(row.elts[names.index(name)])
    return values


def _asserted_codes(tree: ast.AST) -> set[str]:
    """Codes compared with an ``error_code`` value inside an assert, directly or through a parametrized argument."""
    codes = set()
    module_values = {target.id: node.value for node in getattr(tree, "body", [])
                     if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)}
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {arg.arg for arg in function.args.args}
        for statement in ast.walk(function):
            if not isinstance(statement, ast.Assert):
                continue
            for compare in ast.walk(statement.test):
                if not (isinstance(compare, ast.Compare) and _reads_error_code(compare)):
                    continue
                for node in ast.walk(compare):
                    value = _code_value(node)
                    if value in rc.REQUEST_ERROR_CODES:
                        codes.add(value)
                    elif isinstance(node, ast.Name) and node.id in params:
                        codes |= {value for fed in _parametrized_values(function, module_values, node.id)
                                  for part in ast.walk(fed) if (value := _code_value(part)) in rc.REQUEST_ERROR_CODES}
    return codes


@pytest.mark.parametrize(("source", "expected"), [
    # Counted: compared with an error_code value in an assert.
    ("def test_a():\n    assert record.error_code == 'user_stop'", {"user_stop"}),
    ("def test_a():\n    assert (r.error_code, r.exception_class) == (rc.REQUEST_FAILED, 'OSError')",
     {"request_failed"}),
    ("def test_a():\n    assert row['error_code'] in {'user_stop', rc.MEMORY_LIMIT}", {"user_stop", "memory_limit"}),
    ("def test_a():\n    assert row.get('error_code') == 'user_stop'", {"user_stop"}),
    ("@pytest.mark.parametrize(('x', 'code'), [(1, rc.USER_STOP), pytest.param(2, 'memory_limit')])\n"
     "def test_a(x, code):\n    assert record.error_code == code", {"user_stop", "memory_limit"}),
    ("CASES = [(rc.USER_STOP, 1)]\n@pytest.mark.parametrize(('code', 'x'), CASES)\n"
     "def test_a(code, x):\n    assert (record.error_code, 1) == (code, x)", {"user_stop"}),
    # Not counted: the code is written or mentioned, but never compared with an error_code value.
    ("def test_a():\n    record = RequestRecord(error='x', error_code='user_stop')\n"
     "    assert record.error_code", set()),
    ("def test_a():\n    record.error_code = 'user_stop'\n    assert record.error_code == record.error_code", set()),
    ("def test_a():\n    assert record.status == 'user_stop'\n    assert record.error_code is None", set()),
    ("@pytest.mark.parametrize(('code', 'other'), [('user_stop', 'memory_limit')])\n"
     "def test_a(code, other):\n    assert record.error_code == code", {"user_stop"}),
    ("@pytest.mark.parametrize('code', ['user_stop'])\ndef test_a(code):\n"
     "    record = make(code)\n    assert record.status == code", set()),
])
def test_coverage_gate_counts_only_codes_compared_with_an_error_code(source, expected):
    assert _asserted_codes(ast.parse(source)) == expected


def test_every_request_error_code_is_asserted_by_a_test():
    asserted = set()
    for path in TESTS.rglob("test_*.py"):
        asserted |= _asserted_codes(ast.parse(path.read_text(encoding="utf-8")))
    assert sorted(rc.REQUEST_ERROR_CODES - asserted) == []


# --- Client write sites: one representative per code -------------------------------------------

def _sse(*events):
    return b"".join(("data: " + json.dumps(item) + "\n\n").encode() if isinstance(item, dict) else item
                    for item in events)


def _delta(content=None, finish=None, **fields):
    delta = {**({"content": content} if content is not None else {}), **fields}
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def _tool_delta(call, finish=None):
    return {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": finish}]}


_DONE = b"data: [DONE]\n\n"
_CALL = {"index": 0, "id": "call-1", "type": "function", "function": {"name": "f", "arguments": "{}"}}


def _stream(body):
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


# (code, response, spec changes, client stream mode, expected status)
CLIENT_CASES = [
    (rc.MALFORMED_STREAM, _stream(_sse(_delta("42", "stop"))), {}, True, "failed"),
    (rc.INVALID_JSON, _stream(b"data: {oops}\n\n"), {}, True, "failed"),
    (rc.INVALID_TEXT, _stream(b"data: \xff\xfe\n\n"), {}, True, "failed"),
    (rc.ENDPOINT_ERROR_REPORTED, _stream(b'event: error\ndata: {"message":"SECRET"}\n\n'), {}, True, "failed"),
    (rc.UNEXPECTED_CONTENT_TYPE, httpx.Response(200, json={"choices": [
        {"message": {"content": "42"}, "finish_reason": "stop"}]}), {}, True, "failed"),
    (rc.INVALID_REQUEST_ID, _stream(_sse({"id": "a", **_delta("4")}, {"id": "b", **_delta("2", "stop")}, _DONE)),
     {"cancel_after_chunks": 5}, True, "failed"),
    (rc.INVALID_CHOICES, httpx.Response(200, json={"choices": []}), {}, False, "failed"),
    (rc.INVALID_ASSISTANT_MESSAGE, httpx.Response(200, json={"choices": [{"message": "42", "finish_reason": "stop"}]}),
     {}, False, "failed"),
    (rc.CONTENT_AFTER_FINISH, _stream(_sse(_tool_delta(_CALL, "tool_calls"), _delta("late"), _DONE)),
     {"scorer": "tool"}, True, "failed"),
    (rc.INVALID_TOOL_CALL, _stream(_sse(_tool_delta({**_CALL, "index": -1}, "tool_calls"), _DONE)),
     {"scorer": "tool"}, True, "failed"),
    (rc.INVALID_FINISH_REASON, _stream(_sse(_delta("42"), _DONE)), {}, True, "failed"),
    (rc.UNUSABLE_FINISH_REASON, _stream(_sse(_delta("42", "content_filter"), _DONE)), {}, True, "failed"),
    (rc.NO_ANSWER_OUTPUT, _stream(_sse(_delta(" ", "stop"), _DONE)), {}, True, "failed"),
    (rc.REASONING_BUDGET_EXHAUSTED, _stream(_sse(_delta(finish="length", reasoning_content="thinking"), _DONE)),
     {}, True, "completed"),
    (rc.HTTP_ERROR_STATUS, httpx.Response(503, json={"error": {"message": "busy"}}), {}, True, "failed"),
    (rc.SERVER_REJECTED, httpx.Response(400, json={"error": {"message": "SECRET"}}),
     {"workload": {"request_source": "request_pack"}}, True, "failed"),
    (rc.CONTEXT_LENGTH_REJECTED, httpx.Response(400, text="maximum context length exceeded"),
     {"scenario": "context"}, True, "failed"),
]


@pytest.mark.parametrize(("code", "response", "changes", "stream", "status"), CLIENT_CASES,
                         ids=[case[0] for case in CLIENT_CASES])
def test_client_write_sites_record_their_code(monkeypatch, code, response, changes, stream, status):
    async def scenario():
        original = httpx.AsyncClient
        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **options: original(
            transport=httpx.MockTransport(lambda request: response), **options))
        target = Target(name="local", url="http://local", model="test")
        config = RunConfig(targets=[target], stream=stream)
        request = RequestSpec(**{"fixture_id": "answer", "scenario": "serving", "check_ids": ["serving"],
                                 "messages": [{"role": "user", "content": "Return 42"}], **changes})
        async with LLMClient(target, config) as client:
            record = await client.execute(request)
        assert (record.status, record.error_code, record.exception_class) == (status, code, None), record.error
        assert "SECRET" not in record.error

    run_virtual(monkeypatch, scenario())


def test_response_size_limit_records_its_code(monkeypatch):
    async def scenario():
        monkeypatch.setattr("giraffe.client._MAX_RESPONSE_BYTES", 100)
        original = httpx.AsyncClient
        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **options: original(
            transport=httpx.MockTransport(lambda request: _stream(b"data: " + b"x" * 200)), **options))
        target = Target(name="local", url="http://local", model="test")
        async with LLMClient(target, RunConfig(targets=[target])) as client:
            record = await client.execute(RequestSpec(fixture_id="answer", scenario="serving", check_ids=["serving"],
                                                      messages=[{"role": "user", "content": "Return 42"}]))
        assert record.error_code == rc.RESPONSE_TOO_LARGE and "safety limit" in record.error

    run_virtual(monkeypatch, scenario())


def test_request_deadline_records_its_code(monkeypatch):
    async def scenario():
        original = httpx.AsyncClient

        async def stall(request):
            await asyncio.sleep(1)
            return _stream(_DONE)

        monkeypatch.setattr("giraffe.client.httpx.AsyncClient", lambda **options: original(
            transport=httpx.MockTransport(stall), **options))
        target = Target(name="local", url="http://local", model="test")
        async with LLMClient(target, RunConfig(targets=[target], request_timeout_seconds=0.05)) as client:
            record = await client.execute(RequestSpec(fixture_id="answer", scenario="serving", check_ids=["serving"],
                                                      messages=[{"role": "user", "content": "Return 42"}]))
        assert (record.status, record.error, record.error_code) == ("timeout", "request deadline exceeded",
                                                                     rc.REQUEST_DEADLINE)

    run_virtual(monkeypatch, scenario())


@pytest.mark.parametrize(("target", "code"), [
    ({"api_key_env": "GIRAFFE_TEST_UNSET_KEY_ENV"}, rc.API_KEY_ENV_NOT_SET),
    ({"headers_env": {"X-Key": "GIRAFFE_TEST_UNSET_HEADER_ENV"}}, rc.HEADER_ENV_NOT_SET),
])
def test_client_setup_errors_carry_a_code_and_the_runner_reads_it(monkeypatch, target, code):
    from giraffe import runner
    from giraffe.client import _headers

    monkeypatch.delenv("GIRAFFE_TEST_UNSET_KEY_ENV", raising=False)
    monkeypatch.delenv("GIRAFFE_TEST_UNSET_HEADER_ENV", raising=False)
    with pytest.raises(ValueError) as caught:
        _headers(Target(name="t", url="http://t", model="m", **target))
    assert type(caught.value) is ValueError and caught.value.code == code
    assert runner._expected_setup_error(caught.value)
    # The same words without the code are not a setup failure: nothing reads the wording.
    assert not runner._expected_setup_error(ValueError(str(caught.value)))


@pytest.mark.parametrize(("code", "advice"), [(rc.API_KEY_ENV_NOT_SET, False), (rc.HEADER_ENV_NOT_SET, True),
                                              (None, True)])
def test_model_discovery_reads_the_setup_code(monkeypatch, code, advice):
    import argparse

    from giraffe import cli_parser, preflight
    from giraffe.cli_parser import ModelSelectionError
    from giraffe.preflight import PreflightError

    async def discover(body, **kwargs):
        raise PreflightError("API key environment variable X is not set", code=code)

    monkeypatch.setattr(preflight, "discover_models", discover)
    args = argparse.Namespace(url="http://t", api_key_env=None, ca_bundle=None, proxy=None)
    with pytest.raises(ModelSelectionError) as caught:
        cli_parser.discover_model(args)
    assert ("Provide --model" in str(caught.value)) is advice


# --- Runner stop ladder: the run's stop cause relabels a cancelled record --------------------------

def _memory(run, target):
    from giraffe import states
    run.memory_limit_reached = True
    run._latch_stop(states.STOP_KIND_MEMORY, "memory limit reached: RAM grew by 2 MiB, over the 1 MiB limit")


def _deadline(run, target):
    run.deadline = clock.monotonic() - 1


def _errors(run, target):
    run.errors = run.config.stop_after_errors


def _rate_limit(run, target):
    run.rate_limit_threshold_reached = True


def _shutdown(run, target):
    run.stop.request("shutdown")


def _unresponsive(run, target):
    run.endpoint_health[target]["abort_reason"] = "Endpoint t unresponsive: no response"


STOP_CASES = [
    (lambda run, target: run.stop.set(), rc.USER_STOP, "user_stop"),
    (_shutdown, rc.SERVER_SHUTDOWN, "server_shutdown"),
    (_deadline, rc.RUN_DURATION_LIMIT, "run_duration_limit"),
    (_memory, rc.MEMORY_LIMIT, "memory_limit"),
    (_errors, rc.ERROR_THRESHOLD, "error_threshold"),
    (_rate_limit, rc.RATE_LIMIT_THRESHOLD, "rate_limit_threshold"),
    (_unresponsive, rc.ENDPOINT_UNRESPONSIVE, "endpoint_unresponsive"),
]


@pytest.mark.parametrize(("arrange", "code", "termination"), STOP_CASES, ids=[case[1] for case in STOP_CASES])
def test_stop_ladder_relabels_the_record_code(monkeypatch, arrange, code, termination):
    from giraffe import runner
    from giraffe.fixtures import builtin_fixtures
    from tests.test_check_intent_core import FakeClient, cfg
    from tests.test_concurrent_load import run_load_virtual

    async def virtual_body():
        config = cfg(checks=["access", "serving"], stop_after_errors=50)
        run = runner._Run(config, None, None)
        target = config.targets[0]

        class Cancelled(FakeClient):
            async def execute(self, spec, **kw):
                record = await super().execute(spec, **kw)
                record.error, record.error_code, record.exception_class = "run cancelled", rc.EXTERNAL_CANCELLATION, None
                arrange(run, target.name)
                return record

        await run.group(target, Cancelled(status="cancelled"), builtin_fixtures(config)["short"], "warm", count=1)
        record = run.records[-1]
        assert (record.error_code, record.exception_class, record.termination_reason) == (code, None, termination)

    run_load_virtual(monkeypatch, virtual_body())


def test_run_view_probe_label_reads_the_code_not_the_sentence():
    import subprocess

    from giraffe.run_wire import COMPACT_REQUEST_FIELDS

    assert "error_code" in COMPACT_REQUEST_FIELDS and "exception_class" not in COMPACT_REQUEST_FIELDS
    rows = [{"scenario": "serving", "error_code": rc.INTENTIONAL_CANCELLATION, "error": "edited"},
            {"scenario": "serving", "error": "intentional cancellation"},
            {"scenario": "serving", "error_code": rc.REQUEST_DEADLINE, "error": "intentional request deadline"},
            {"scenario": "client_cancel"}]
    module = (SRC / "static/run-view.mjs").as_uri()
    script = (f"import {{isProbe}} from {json.dumps(module)}; "
              f"console.log(JSON.stringify({json.dumps(rows)}.map(isProbe)))")
    shown = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True,
                                      text=True, check=True).stdout)
    assert shown == [True, False, False, True]


async def test_changed_access_identity_records_its_code(monkeypatch):
    monkeypatch.setenv("DENY_KEY", "rotated-secret")
    target = Target(name="proxy", url="http://proxy", model="test",
                    test_identities={"deny": {"api_key_env": "DENY_KEY"}})
    seen = []
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(lambda request: seen.append(request) or httpx.Response(401)), **kw))
    request = RequestSpec(fixture_id="access", scenario="gateway", check_ids=["gateway_access"],
                          messages=[{"role": "user", "content": "Say OK"}], identity="deny")
    request._gateway_access_credential_digest = b"digest of the credential seen at preflight"
    async with LLMClient(target, RunConfig(targets=[target])) as client:
        record = await client.execute(request)
    assert not seen and record.not_dispatched
    assert (record.error_code, record.exception_class) == (rc.IDENTITY_CHANGED, None)
