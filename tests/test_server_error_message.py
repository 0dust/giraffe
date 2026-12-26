"""Issue 337: a sanitized excerpt of the server's own error message next to the HTTP status.

The excerpt is a response body: kept under retention all/failures, removed under none and by storage eviction,
never on identity probes, and never in check text, JUnit, CI Markdown or --json.
"""
import json

import httpx
import pytest

from giraffe import reason_codes as rc, states
from giraffe.caps import MAX_SERVER_MESSAGE_CHARS
from giraffe.client import LLMClient, server_error_message
from giraffe.models import CheckResult, JudgeEndpoint, RequestRecord, RequestSpec, RunConfig, RunReport, Target
from giraffe.server_errors import server_error_lines, server_error_text
from tests.virtual_clock import run_virtual

TESTER_MESSAGE = 'llama runner process has terminated: error loading model: timed out waiting for "qwen3"'


NODE = pytest.mark.realtime(reason="renders the run view in a Node subprocess")


def mock_http(monkeypatch, handler):
    actual = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: actual(**kw, transport=httpx.MockTransport(handler)))


def record(index=0, **updates):
    values = dict(id=f"r{index}", target="local", fixture_id="short", scenario="initial", check_ids=["access"],
                  started_at="2026-12-12T10:00:00Z", status="failed", http_status=500, error="HTTP 500",
                  error_code=rc.HTTP_ERROR_STATUS, server_message="model failed to load")
    return RequestRecord(**(values | updates))


def report(requests, checks=None, retention="failures"):
    return RunReport(run_id="run", started_at="2026-12-12T10:00:00Z", finished_at="2026-12-12T10:00:01Z",
                     overall="fail", requests=requests, manifest={"config": {"retention": retention}},
                     checks=checks if checks is not None else [CheckResult(
                         id="access", target="local", title="Access", status="fail", summary="1 of 1 requests failed.",
                         evidence_ids=[row.id for row in requests])])


# Extraction

@pytest.mark.parametrize("body,content_type,expected", [
    (b'{"error":"model failed to load"}', "application/json", "model failed to load"),  # Ollama
    (b'{"error":{"message":"The model `x` does not exist.","type":"invalid_request_error"}}', None,
     "The model `x` does not exist."),  # OpenAI / vLLM / SGLang / LiteLLM
    (b'{"detail":"Not Found"}', None, "Not Found"),
    (b'{"detail":[{"msg":"Field required","loc":["body","model"],"input":{}},{"msg":"bad type"}]}', None,
     "Field required; bad type"),  # FastAPI 422
    (b'{"message":"upstream unavailable"}', None, "upstream unavailable"),
    (b'"plain JSON string"', None, "plain JSON string"),
    (b'{"code":500,"data":{"error":"nested"}}', None, None),
    (b'[{"error":{"message":"Gemini quota exceeded"}}]', None, "Gemini quota exceeded"),  # Gemini
    (b'[{"error":"one"},{"error":"two"}]', None, None),
    (b'{"statusCode":400,"message":"model qwen not loaded","error":"Bad Request"}', None,
     "model qwen not loaded"),  # NestJS / Spring
    (b'{"error":{"message":"dict message"},"message":"top level"}', None, "dict message"),
    (b'data: {"error":{"message":"first"}}\n\ndata: [DONE]\n\n', None, "first"),
    (b'event: error\ndata: {"detail":[{"msg":"Field required","input":"PROMPT"}]}\n\n', None, "Field required"),
    (b'event: error\ndata: PROMPT as plain text\n\n', None, None),
    ("model \u202eloaded\u2066 not\u200b found".encode(), "text/plain", "model loaded not found"),
    (b'{"error":"bad \\ud83d surrogate"}', None, "bad \ufffd surrogate"),
    (b'{"error": "unterminated', None, None),
    (b'\xef\xbb\xbf{"detail":[{"msg":"Field required","input":"echo"}]}', None, "Field required"),
    (b'data: {"error":{"message":"stream setup failed"}}', None, "stream setup failed"),
    (b"Internal Server Error\n\n  while loading\tweights", "text/plain", "Internal Server Error while loading weights"),
    (b"<html><head><title>502 Bad Gateway &amp; proxy</title></head><body>nginx secret page</body></html>",
     "text/html", "502 Bad Gateway & proxy"),
    (b"<html><body>no title</body></html>", "text/html", None),
    (b"\x00\x01\x02\x89PNG binary", "application/octet-stream", None),
    (bytes(range(128, 256)) * 4, None, None),
    (b"", None, None),
    (b'{"error":"   "}', None, None),
])
def test_extraction_reads_only_documented_message_fields(body, content_type, expected):
    assert server_error_message(body, content_type) == expected


def test_fastapi_validation_echo_never_carries_request_input():
    prompt = "SECRET PROMPT TEXT " * 500  # ~9 KiB echoed back by FastAPI/Pydantic
    body = json.dumps({"detail": [{"type": "missing", "loc": ["body", "model"], "msg": "Field required",
                                   "input": {"messages": [{"role": "user", "content": prompt}]},
                                   "ctx": {"prompt": prompt}}]}).encode()
    assert len(body) > 9 * 1024
    assert server_error_message(body, "application/json") == "Field required"


@pytest.mark.parametrize("text", [
    "denied: Bearer abcdefghijklmnop", "bad key sk-live-1234567890abcdef", "api_key=abcdefgh123 rejected",
    "see http://user:pass@internal.host/v1?key=private-query", "Authentication Error, API Key = sk-...wxyz",
    "Key Hash (Token)=0123456789abcdef0123456789abcdef",
])
def test_credentials_and_masked_keys_are_redacted(text):
    message = server_error_message(text.encode(), "text/plain")
    assert "[redacted]" in message
    for secret in ("abcdefghijklmnop", "1234567890abcdef", "abcdefgh123", "pass@", "private-query", "wxyz", "0123456789abcdef"):
        assert secret not in message


@pytest.mark.parametrize("text,expected", [
    ("Invalid api key: please check", "Invalid api key: please check"),
    ("Token: expired", "Token: expired"),
    ("Authentication Error, API Key = sk-...wxyz", "Authentication Error, [redacted]"),
    ("Key Hash (Token)=0123456789abcdef", "[redacted]"),
])
def test_labelled_keys_need_a_credential_length_value(text, expected):
    assert server_error_message(text.encode(), "text/plain") == expected


def test_huge_json_message_is_bounded_before_redaction():
    secret = "Zq9-straddling-credential-value"
    body = json.dumps({"error": "x " * 4090 + secret + " tail" * 1_000_000}).encode()
    message = server_error_message(body, None, secrets=[secret])
    assert len(message) == MAX_SERVER_MESSAGE_CHARS and "Zq9" not in message


def test_sent_credentials_are_redacted_bare_after_any_scheme_and_percent_encoded():
    from giraffe.client import _credential_values

    target = Target(name="local", url="http://server", model="m", headers_env={"X-Custom-Auth": "CUSTOM_AUTH"})
    values = _credential_values(target, httpx.Headers({"Authorization": "Basic dXNlcjpwYXNz/w==",
                                                      "X-Custom-Auth": "Api-Key q9 custom/secret+value"}))
    assert {"dXNlcjpwYXNz/w==", "dXNlcjpwYXNz%2Fw%3D%3D", "q9 custom/secret+value"} <= set(values)
    assert "Accept" not in " ".join(values)
    message = server_error_message(b'{"error":"bad token dXNlcjpwYXNz%2Fw%3D%3D for dXNlcjpwYXNz/w=="}', None,
                                   secrets=values)
    assert message == "bad token [redacted] for [redacted]"


def test_exact_sent_credentials_without_known_prefix_are_redacted():
    message = server_error_message(b'{"error":"key Zq9-custom-credential-77 is not allowed"}', None,
                                   secrets=["Zq9-custom-credential-77"])
    assert message == "key [redacted] is not allowed"


def test_long_bodies_are_one_bounded_line_and_never_split_a_marker():
    message = server_error_message(("line\n" * 1_000_000).encode()[:4 * 1024 * 1024], "text/plain")
    assert len(message) <= MAX_SERVER_MESSAGE_CHARS and message.endswith("…") and "\n" not in message
    big = json.dumps({"error": "x" * (4 * 1024 * 1024 - 100)}).encode()
    assert len(server_error_message(big, None)) == MAX_SERVER_MESSAGE_CHARS
    for offset in range(225, 240):
        message = server_error_message(("a" * offset + " sk-abcdefghijkl tail" * 5).encode(), None)
        assert len(message) <= MAX_SERVER_MESSAGE_CHARS and message.endswith("…")
        assert "[redacted]" in message or "[" not in message
        assert message.count("[") == message.count("]")


# Client

def test_non_2xx_keeps_status_error_and_adds_sanitized_message(monkeypatch):
    monkeypatch.setenv("SERVER_ERROR_KEY", "Zq9-target-api-key-777")
    mock_http(monkeypatch, lambda request: httpx.Response(500, json={
        "error": f"{TESTER_MESSAGE} (key Zq9-target-api-key-777)"}))
    target = Target(name="local", url="http://server", model="qwen3", api_key_env="SERVER_ERROR_KEY")

    async def scenario():
        async with LLMClient(target, RunConfig(targets=[target], stream=False)) as client:
            return await client.execute(RequestSpec(fixture_id="short", scenario="initial", check_ids=["access"],
                                                    messages=[{"role": "user", "content": "Say OK"}]))

    result = run_virtual(monkeypatch, scenario())
    assert (result.status, result.error, result.error_code) == ("failed", "HTTP 500", rc.HTTP_ERROR_STATUS)
    assert result.server_message == f"{TESTER_MESSAGE} (key [redacted])"
    assert "Zq9-target-api-key-777" not in result.model_dump_json()


def test_headers_env_credential_echoed_by_the_server_is_redacted(monkeypatch):
    monkeypatch.setenv("CUSTOM_AUTH", "Zq9customHeaderValue42")
    mock_http(monkeypatch, lambda request: httpx.Response(403, json={
        "error": f"header {request.headers['X-Custom-Auth']} is not allowed"}))
    target = Target(name="local", url="http://server", model="m", headers_env={"X-Custom-Auth": "CUSTOM_AUTH"})

    async def scenario():
        async with LLMClient(target, RunConfig(targets=[target], stream=False)) as client:
            return await client.execute(RequestSpec(fixture_id="short", scenario="initial", check_ids=["access"],
                                                    messages=[{"role": "user", "content": "Say OK"}]))

    result = run_virtual(monkeypatch, scenario())
    assert result.server_message == "header [redacted] is not allowed"


def test_identity_request_never_carries_a_message(monkeypatch):
    monkeypatch.setenv("ALICE", "sk-alice-0123456789")
    mock_http(monkeypatch, lambda request: httpx.Response(401, json={"error": {
        "message": "Authentication Error, API Key = sk-...6789, Key Hash (Token)=" + "ab" * 32}}))
    target = Target(name="proxy", url="http://proxy", model="test", test_identities={"alice": {"api_key_env": "ALICE"}})

    async def scenario():
        async with LLMClient(target, RunConfig(targets=[target], stream=False)) as client:
            return await client.execute(RequestSpec(fixture_id="identity", scenario="gateway", check_ids=[],
                                                    messages=[{"role": "user", "content": "Say OK"}], identity="alice"))

    result = run_virtual(monkeypatch, scenario())
    assert result.http_status == 401 and result.server_message is None
    assert "6789" not in result.model_dump_json() and "ab" * 32 not in result.model_dump_json()


def test_discarding_an_identity_response_clears_the_message():
    from giraffe.identities import discard_identity_response

    row = record()
    discard_identity_response(row)
    assert row.server_message is None


def test_existing_classification_is_unchanged(monkeypatch):
    def respond(request):
        content = json.loads(request.content)["messages"][0]["content"]
        if content == "context":
            return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 4096 tokens"}})
        if content == "option":
            return httpx.Response(400, json={"error": {"message": "temperature: must be at most 2", "param": "temperature"}})
        return httpx.Response(404, json={"error": {"message": "The model `ghost` does not exist.", "code": "model_not_found"}})

    mock_http(monkeypatch, respond)
    target = Target(name="local", url="http://server", model="ghost")

    def spec(scenario, content):
        return RequestSpec(fixture_id=scenario, scenario=scenario, check_ids=["access"],
                           messages=[{"role": "user", "content": content}])

    async def scenario():
        async with LLMClient(target, RunConfig(targets=[target], stream=False,
                                               request_options={"temperature": 9})) as client:
            return [await client.execute(spec(*args)) for args in
                    (("context", "context"), ("connection", "missing"), ("connection", "option"))]

    context, missing, option = run_virtual(monkeypatch, scenario())
    assert context.error_code == rc.CONTEXT_LENGTH_REJECTED and context.error == "HTTP 400: context length rejection"
    assert context.server_message == "This model's maximum context length is 4096 tokens"
    assert missing.error == "HTTP 404" and missing.workload["model_not_served"] is True
    assert missing.server_message == "The model `ghost` does not exist."
    assert option.error_code == rc.HTTP_ERROR_STATUS and option.workload["rejected_request_option"] == "temperature"
    assert option.server_message == "temperature: must be at most 2"


# Retention and storage

def test_retention_none_removes_the_message_and_eviction_counts_it():
    from giraffe.reporting import _has_response, _retained, _without_response

    assert _has_response(record(output=""))
    assert _without_response(record()).server_message is None
    assert "server_message" not in record(server_message=None).model_dump(mode="json")
    assert _retained(report([record()], retention="failures")).requests[0].server_message == "model failed to load"
    assert _retained(report([record()], retention="none")).requests[0].server_message is None


@pytest.mark.parametrize("retention,kept", [("none", False), ("failures", True), ("all", True)])
def test_evidence_journal_follows_retention(tmp_path, retention, kept):
    from giraffe.evidence import EvidenceWriter

    writer = EvidenceWriter(tmp_path, {"config": {"retention": retention}}, run_id="journal")
    writer.record_finished(record())
    writer.close()
    assert ("model failed to load" in (tmp_path / "evidence.jsonl").read_text()) is kept


@pytest.mark.parametrize("retention,kept", [("none", False), ("failures", True)])
def test_saved_report_and_export_payload_follow_retention(tmp_path, retention, kept):
    from giraffe import report_export
    from giraffe.reporting import write_report

    directory = tmp_path / "run"
    path = write_report(report([record()], retention=retention), directory)
    saved = path.read_text()
    assert ("model failed to load" in saved) is kept
    payload = report_export.export_payload(RunReport.model_validate_json(saved), directory, source_sha256="0" * 64)
    text = json.dumps(payload)
    assert ("model failed to load" in text) is kept
    if kept:
        assert payload["requests"]["r0"]["server_message"] == "model failed to load"
        assert payload["detail"]["report"]["server_errors"]["local"]["lines"] == [
            "Server said (HTTP 500): model failed to load"]


@pytest.mark.parametrize("message,expected", [
    ("é" * MAX_SERVER_MESSAGE_CHARS, "é" * MAX_SERVER_MESSAGE_CHARS),
    ("é" * (MAX_SERVER_MESSAGE_CHARS + 1), None),
    ({"message": "old malformed value"}, None),
])
def test_saved_report_reader_keeps_request_when_excerpt_is_invalid(message, expected):
    result = report([record(elapsed_ms=42)])
    data = result.model_dump(mode="json")
    data["requests"][0]["server_message"] = message
    saved = RunReport.model_validate_json(json.dumps(data))
    (failed,) = saved.requests
    assert failed.server_message == expected
    assert (failed.status, failed.http_status, failed.error_code, failed.elapsed_ms) == (
        "failed", 500, rc.HTTP_ERROR_STATUS, 42,
    )
    assert saved.checks == result.checks
    if expected is None:
        assert "server_message" not in failed.model_dump(mode="json")


def test_storage_eviction_omits_message_from_saved_report_and_export(tmp_path):
    from giraffe import report_export
    from giraffe.reporting import write_report
    from giraffe.run_wire import api_report

    result = report([record()])
    path = write_report(result, tmp_path / "limited", max_run_storage=1)
    saved_data = path.read_text()
    saved = RunReport.model_validate_json(saved_data)
    (failed,) = saved.requests
    assert saved.manifest["storage"]["response_bodies_omitted"] == 1
    assert (failed.http_status, failed.error_code) == (500, rc.HTTP_ERROR_STATUS)
    assert saved.checks == result.checks
    assert "model failed to load" not in saved_data
    assert failed.server_message is None
    assert not api_report(saved).get("server_errors")
    payload = report_export.export_payload(saved, path.parent, source_sha256="0" * 64)
    assert "model failed to load" not in json.dumps(payload)
    assert "server_message" not in payload["requests"][failed.id]
    assert not payload["detail"]["report"].get("server_errors")


# One derivation for terminal and run page

def test_lines_select_failed_evidence_of_non_passing_checks_and_dedupe():
    rows = [record(0), record(1), record(2, server_message="CUDA out of memory", http_status=503),
            record(3, check_ids=["serving", "access"], server_message="passing check only"),
            record(4, scenario="deadline_probe", server_message="probe"),
            record(5, intentional=True, server_message="intentional"),
            record(6, check_ids=[], scenario=states.SETUP_PROBE_PERFORMANCE_EVIDENCE, server_message="optional probe"),
            record(7, status="completed", server_message="completed"),
            record(8, server_message="skipped check"),
            record(9, check_ids=[], server_message="selected by evidence only"),
            *[record(10 + index, server_message=f"distinct {index}") for index in range(3)]]
    checks = [
        CheckResult(id="access", target="local", title="Access", status="fail", summary="failed",
                    evidence_ids=["r0", "r1", "r2", "r4", "r5", "r7", "r10", "r11", "r12"]),
        CheckResult(id="serving", target="local", title="Serving", status="pass", summary="ok", evidence_ids=["r3"]),
        CheckResult(id="generation", target="local", title="Generation", status="skipped", summary="skipped",
                    evidence_ids=["r8"]),
        CheckResult(id="first_output", target="local", title="First answer", status="inconclusive",
                    summary="inconclusive", evidence_ids=["r9"]),
    ]
    groups = server_error_lines(report(rows, checks))
    assert groups == {"local": {"entries": [
        {"http_status": 500, "message": "model failed to load", "count": 2},
        {"http_status": 503, "message": "CUDA out of memory", "count": 1},
        {"http_status": 500, "message": "selected by evidence only", "count": 1}], "omitted": 3}}
    assert server_error_text(groups["local"]) == [
        "Server said (HTTP 500): model failed to load ×2", "Server said (HTTP 503): CUDA out of memory",
        "Server said (HTTP 500): selected by evidence only", "3 more server messages in the request evidence."]
    assert server_error_lines(report(rows, checks[1:3])) == {}
    assert server_error_lines(report([record(check_ids=["serving", "access"])], checks))["local"]["entries"][0][
        "message"] == "model failed to load"
    assert server_error_lines(report([record(server_message=None)])) == {}


def test_cold_start_readiness_failure_shows_the_server_message(monkeypatch):
    from giraffe.runner import run_suite

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "qwen3"}]})
        return httpx.Response(500, json={"error": TESTER_MESSAGE})

    mock_http(monkeypatch, respond)
    target = Target(name="local", url="http://server", model="qwen3", restart_command=["true"])
    config = RunConfig(targets=[target], checks=["access"], restart_target="local", stream=False, metrics=False,
                       max_duration_seconds=10, readiness_timeout_seconds=2, request_timeout_seconds=2)
    result = run_virtual(monkeypatch, run_suite(config))
    assert result.observations["targets"]["local"]["restart"]["status"] == states.RESTART_BLOCKED
    readiness = [row for row in result.requests if row.scenario == states.SETUP_PROBE_READINESS]
    assert readiness and readiness[0].check_ids == []
    assert server_error_text(server_error_lines(result)["local"]) == [f"Server said (HTTP 500): {TESTER_MESSAGE}"]
    # A readiness excerpt is specific to the restart blocker, even with another non-passing result.
    result.observations["targets"]["local"]["restart"]["status"] = states.RESTART_READY
    assert server_error_lines(result) == {}


def access_failure(monkeypatch, tmp_path, retention="failures", body=None):
    """The alpha tester's case: Ollama answers every inference with HTTP 500 and its own error text."""
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite

    mock_http(monkeypatch, lambda request: httpx.Response(404) if request.method == "GET"
              else httpx.Response(500, content=body) if body else httpx.Response(500, json={"error": TESTER_MESSAGE}))
    target = Target(name="local", url="http://server", model="qwen3")
    config = RunConfig(targets=[target], checks=["access"], retention=retention, stream=False, metrics=False,
                       max_duration_seconds=10, request_timeout_seconds=2)
    result = run_virtual(monkeypatch, run_suite(config))
    path = write_report(result, tmp_path / "run")
    return RunReport.model_validate_json(path.read_text()), path


@pytest.mark.realtime(reason="exercises Ollama's HTTP 500 response over loopback")
async def test_ollama_error_excerpt_and_access_verdict_survive_report_roundtrip(tmp_path, monkeypatch, capsys):
    from giraffe.reporting import write_report
    from giraffe.runner import run_suite
    from giraffe.terminal_summary import print_run_summary
    from tests.fake_endpoint import FakeEndpoint, _Scenario

    message = "model startup timed out"

    def completion(self, payload):
        yield from self._json(500, {"error": message})

    monkeypatch.setattr(_Scenario, "_completion", completion)
    decisions = []
    with FakeEndpoint() as endpoint:
        for retention in ("none", "failures"):
            config = RunConfig(
                targets=[{"name": "local", "url": endpoint.url, "model": "fake-model"}],
                checks=["access"], retention=retention, stream=False, metrics=False, request_timeout_seconds=2,
            )
            path = write_report(await run_suite(config), tmp_path / retention)
            saved = RunReport.model_validate_json(path.read_text())
            check = next(check for check in saved.checks if check.id == "access")
            failed = next(row for row in saved.requests if row.id in check.evidence_ids)
            assert (failed.status, failed.http_status, failed.error, failed.error_code) == (
                "failed", 500, "HTTP 500", rc.HTTP_ERROR_STATUS,
            )
            assert (saved.overall, check.status) == ("inconclusive", "inconclusive")
            assert [reason.code for reason in check.reasons] == ["no_valid_access_response"]
            decisions.append((check.reasons, check.summary))
            print_run_summary(saved, path, None)
            terminal = capsys.readouterr().out
            if retention == "failures":
                assert failed.server_message == message
                assert f"Server said (HTTP 500): {message}" in terminal
            else:
                assert failed.server_message is None
                assert message not in terminal and message not in path.read_text()
        assert len(endpoint.requests) == 2
    assert decisions[0] == decisions[1]


def test_mixed_checks_select_warm_failure_and_exclude_failed_initial_request(tmp_path, monkeypatch):
    from giraffe.reporting import write_report
    from giraffe.run_wire import api_report
    from giraffe.runner import run_suite

    cold_message = "model cold start timed out"
    warm_message = "warm worker unavailable"
    responses = iter([
        httpx.Response(500, json={"error": cold_message}),
        httpx.Response(503, json={"error": warm_message}),
        httpx.Response(200, json={"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}]}),
    ])
    posts = []

    def respond(request):
        if request.method == "GET":
            return httpx.Response(404)
        posts.append(request.url.path)
        return next(responses)

    mock_http(monkeypatch, respond)
    config = RunConfig(
        targets=[{"name": "local", "url": "http://server", "model": "qwen3"}],
        checks=["access", "first_output"], samples=2, retention="failures", stream=False, metrics=False,
        limits={"first_output_ms": 2000, "min_samples": 2},
    )
    result = run_virtual(monkeypatch, run_suite(config))
    path = write_report(result, tmp_path / "mixed")
    saved = RunReport.model_validate_json(path.read_text())
    assert posts == ["/v1/chat/completions"] * 3
    initial, warm_failure, completed = saved.requests
    assert [row.scenario for row in saved.requests] == ["initial", "warm", "warm"]
    assert initial.server_message == cold_message
    assert set(initial.check_ids) == {"access", "first_output"}
    assert warm_failure.server_message == warm_message
    assert completed.status == "completed"
    checks = {check.id: check for check in saved.checks}
    access, first_answer = checks["access"], checks["first_output"]
    assert saved.overall == "inconclusive" and access.status == "pass" and not access.reasons
    assert access.evidence_ids == [initial.id, warm_failure.id, completed.id]
    assert first_answer.status == "inconclusive"
    assert [reason.code for reason in first_answer.reasons] == ["too_few_samples"]
    assert first_answer.evidence_ids == [warm_failure.id, completed.id]
    assert api_report(saved)["server_errors"]["local"]["lines"] == [
        f"Server said (HTTP 503): {warm_message}",
    ]


def test_tester_case_one_line_in_terminal_identical_on_the_wire_and_never_in_ci_files(tmp_path, monkeypatch, capsys):
    from giraffe.ci_output import write_junit, write_summary_md
    from giraffe.run_wire import api_report
    from giraffe.terminal_summary import print_run_summary

    saved, path = access_failure(monkeypatch, tmp_path)
    assert any(row.server_message == TESTER_MESSAGE for row in saved.requests)
    print_run_summary(saved, path, None)
    output = capsys.readouterr().out
    assert "HTTP 500" in output and output.count("Server said") == 1
    # The terminal wraps long lines; unwrapped, it is the wire's line.
    lines = output.splitlines()
    start = next(index for index, line in enumerate(lines) if "Server said" in line)
    end = next(index for index in range(start + 1, len(lines) + 1)
               if index == len(lines) or not lines[index].startswith("    "))
    shown = " ".join(line.strip() for line in lines[start:end])
    expected = server_error_text(server_error_lines(saved)["local"])
    assert len(expected) == 1 and expected[0].startswith(f"Server said (HTTP 500): {TESTER_MESSAGE}")
    assert shown == expected[0]
    assert api_report(saved)["server_errors"]["local"]["lines"] == expected
    for check in saved.checks:
        assert TESTER_MESSAGE not in check.summary + (check.detail or "")
    write_junit(saved, tmp_path / "junit.xml")
    write_summary_md(saved, tmp_path / "summary.md")
    for name in ("junit.xml", "summary.md"):
        text = (tmp_path / name).read_text()
        assert TESTER_MESSAGE not in text and "Server said" not in text


def test_json_output_of_a_failed_run_never_carries_the_message(tmp_path, monkeypatch, capsys):
    from giraffe.cli import main

    saved, _ = access_failure(monkeypatch, tmp_path)

    async def run(config, **kwargs):
        return saved

    monkeypatch.setattr("giraffe.cli._run", run)
    assert main(["run", "--url", "http://server", "--model", "qwen3", "--checks", "access", "--skip-preflight",
                 "--json", "--output", str(tmp_path / "cli")]) != 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["outcome"] and TESTER_MESSAGE not in captured.out


def test_targets_are_selected_independently():
    rows = [record(0), record(1, target="other", server_message="behind a passing check")]
    checks = [
        CheckResult(id="access", target="local", title="Access", status="fail", summary="failed",
                    evidence_ids=["r0", "r1"]),
        CheckResult(id="access", target="other", title="Access", status="pass", summary="ok", evidence_ids=["r1"]),
        CheckResult(id="serving", target="other", title="Serving", status="fail", summary="failed"),
    ]
    assert list(server_error_lines(report(rows, checks))) == ["local"]


def test_surrogate_message_survives_report_terminal_and_web_response(tmp_path, monkeypatch, capsys):
    from giraffe.preflight import PreflightError
    from giraffe.terminal_summary import print_run_summary
    from giraffe.web import ConnectionTestFailed

    saved, path = access_failure(monkeypatch, tmp_path, body=b'{"error":"bad \\ud83d byte"}')
    assert any(row.server_message == "bad \ufffd byte" for row in saved.requests)
    print_run_summary(saved, path, None)
    assert "Server said (HTTP 500): bad \ufffd byte" in capsys.readouterr().out
    response = ConnectionTestFailed(PreflightError("HTTP 500", server_message=saved.requests[0].server_message)).response()
    assert json.loads(response.body)["server_message"] == "bad \ufffd byte"


def test_retention_none_run_shows_and_saves_no_message(tmp_path, monkeypatch, capsys):
    from giraffe import report_export
    from giraffe.terminal_summary import print_run_summary

    saved, path = access_failure(monkeypatch, tmp_path, retention="none")
    print_run_summary(saved, path, None)
    assert "Server said" not in capsys.readouterr().out
    assert TESTER_MESSAGE not in path.read_text()
    payload = report_export.export_payload(saved, path.parent, source_sha256="0" * 64)
    assert TESTER_MESSAGE not in json.dumps(payload)


# Preflight

@pytest.mark.parametrize("blocking", [True, False])
def test_preflight_message_is_stderr_only(tmp_path, monkeypatch, capsys, blocking):
    from giraffe.cli import main
    from giraffe.preflight import PreflightError

    async def check_target(target, config):
        raise PreflightError("The server returned HTTP 500. Check the model name and OpenAI-compatible endpoint.",
                             blocking=blocking, server_message=TESTER_MESSAGE)

    async def run(config, **kwargs):
        return RunReport(run_id="advisory", started_at="now", finished_at="now", overall="fail",
                         manifest={"config": config.model_dump(mode="json")})

    monkeypatch.setattr("giraffe.preflight.check_target", check_target)
    monkeypatch.setattr("giraffe.cli._run", run)
    junit, summary = tmp_path / "junit.xml", tmp_path / "summary.md"
    main(["run", "--url", "http://server", "--model", "qwen3", "--checks", "access", "--json",
          "--output", str(tmp_path / "run"), "--junit", str(junit), "--summary-md", str(summary)])
    captured = capsys.readouterr()
    value = json.loads(captured.out)
    if blocking:
        assert value["outcome"] == "blocked" and "HTTP 500" in value["message"]
    else:
        assert any(warning.startswith("preflight for local:") for warning in value["warnings"])
    assert TESTER_MESSAGE not in captured.out
    assert f"Server said: {TESTER_MESSAGE}" in " ".join(captured.err.split())
    assert junit.exists() and summary.exists()
    for path in (junit, summary):
        assert TESTER_MESSAGE not in path.read_text()


@pytest.mark.parametrize("retention,shown", [("failures", True), ("none", False)])
def test_preflight_error_keeps_the_message_apart(monkeypatch, retention, shown):
    from giraffe.preflight import PreflightError, check_target

    mock_http(monkeypatch, lambda request: httpx.Response(500, json={"error": TESTER_MESSAGE}))
    target = Target(name="local", url="http://server", model="qwen3")

    async def scenario():
        with pytest.raises(PreflightError) as error:
            await check_target(target, RunConfig(targets=[target], retention=retention))
        return error.value

    error = run_virtual(monkeypatch, scenario())
    assert "HTTP 500" in str(error) and TESTER_MESSAGE not in str(error)
    assert error.server_message == (TESTER_MESSAGE if shown else None)


def test_web_connection_test_returns_the_message_beside_the_detail(tmp_path, monkeypatch):
    from giraffe.preflight import PreflightError
    from tests.test_web import browser

    async def check_connection(body):
        raise PreflightError("The server returned HTTP 500. Check the model name and OpenAI-compatible endpoint.",
                             server_message=TESTER_MESSAGE)

    monkeypatch.setattr("giraffe.web._check_connection", check_connection)

    async def scenario():
        async with browser(tmp_path / "runs") as client:
            return await client.post("/api/targets/test-connection", json={"url": "http://server", "model": "qwen3"})

    response = run_virtual(monkeypatch, scenario())
    assert response.status_code == 422
    body = response.json()
    assert "HTTP 500" in body["detail"] and TESTER_MESSAGE not in body["detail"]
    assert body["server_message"] == TESTER_MESSAGE


# Judging

def test_judge_http_error_vote_keeps_its_status_only():
    from giraffe.judging import _vote

    judge = JudgeEndpoint(name="judge", url="http://judge", model="j")
    vote = _vote(judge, record(scenario="judging", check_ids=[], http_status=503))
    assert (vote.error_category, vote.http_status) == ("http_error", 503)
    assert "model failed" not in vote.model_dump_json()
    assert "http_status" not in _vote(judge, record(http_status=None)).model_dump(mode="json")


# Rendering (run page and exported HTML share run-view.mjs)

@NODE
def test_run_page_renders_wire_lines_dialog_message_and_judge_status_escaped():
    from tests.test_ux_results import run_render_checks

    run_render_checks(r"""
const value=report([check('access','fail',{evidence_ids:['r1']})],{overall:'fail',
  server_errors:{local:{entries:[],omitted:0,lines:['Server said (HTTP 500): <b>boom</b> ×2']}},
  manifest:{config:{retention:'failures',targets:[{name:'local',model:'m',url:'http://x'}],checks:['access']}},
  requests:[{id:'r1',target:'local',scenario:'initial',fixture_id:'short',status:'failed',error:'HTTP 500',http_status:500,
    server_message:'<i>model failed</i>',output_chars:0,valid:false,check_ids:['access'],
    judgement:{status:'inconclusive',votes:[{judge:'j',url:'http://judge',model:'jm',status:'error',error_category:'http_error',http_status:503}]}}]});
state.detail={report:value};
let html=renderChecks(value);
assert.match(html,/server-errors/);assert.match(html,/Server said \(HTTP 500\): &lt;b&gt;boom&lt;\/b&gt; ×2/);
assert.doesNotMatch(html,/<b>boom/);
assert.doesNotMatch(renderChecks({...value,server_errors:{}}),/server-errors/);
assert.equal(responseSavingNote(value.requests[0],value),
  'No answer received: HTTP 500 · Server message: <i>model failed</i>');
nodes['#request-dialog']={innerHTML:'',showModal(){this.open=true;}};
openRequest('r1');html=nodes['#request-dialog'].innerHTML;
assert.match(html,/HTTP 500<br>Server message: &lt;i&gt;model failed&lt;\/i&gt;/);
assert.match(html,/Evaluation error: http_error · HTTP 503/);
""")


@NODE
def test_setup_form_shows_the_server_message_beside_the_connection_error():
    from tests.test_ux_setup import run_browser_logic

    run_browser_logic(r"""
const form={elements:{url:element({value:'http://server/v1',checkValidity(){return true;},setCustomValidity(){}}),model:element({value:'qwen3',setCustomValidity(){}}),api_key_env:element({value:''})}};
nodes['#new-run-form']=form;
for(const id of ['model-discovery-status','config-error','manual-model-field','model-options','model-options-label'])nodes['#'+id]=element();
nodes['#connection-model-choice']=element({previousElementSibling:element()});
nodes['[data-action="test-connection"]']=element();
state.config={targets:[{headers_env:{}}],request_options:{}};state.jsonDraft=state.jsonBase='synced';
syncSetupStep=updateBounds=()=>{};
globalThis.fetch=async()=>({status:422,ok:false,json:async()=>({detail:'The server returned HTTP 500.',server_message:'<b>model failed to load</b>'})});
await testConnection();
assert.equal(nodes['#model-discovery-status'].textContent,'The server returned HTTP 500. Server said: <b>model failed to load</b>');
globalThis.fetch=async()=>({status:422,ok:false,json:async()=>({detail:'The server returned HTTP 500.'})});
await testConnection();
assert.equal(nodes['#model-discovery-status'].textContent,'The server returned HTTP 500.');
""")
