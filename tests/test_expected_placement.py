"""``deployment.expected_placement``: an observed placement becomes a verdict only for targets that declare one."""

import asyncio
import itertools
import json
from types import SimpleNamespace

import httpx
import pytest
import yaml
from pydantic import ValidationError

from giraffe import states
from giraffe.cli import main
from giraffe.cli_parser import configuration, parser
from giraffe.dataset_import import try_example_config
from giraffe.deployment import unknown_placement
from giraffe.invocation import cli_invocation
from giraffe.models import ConfigDraft, Deployment, RunConfig
from giraffe.placement_check import evaluate_placement
from giraffe.preflight import PreflightError
from tests.reasons import assert_reasons
from tests.test_judge_interfaces import judged_config
from tests.test_model_placement import (
    UNSUPPORTED, _stop_during_collection, _virtual_run, device, llamacpp, ollama, sglang,
)

WANTED = {"gpu": "Expected full GPU placement", "partial": "Expected at least partial GPU placement",
          "cpu": "Expected CPU-only placement"}
SAID = {"gpu": "full GPU", "mixed": "a CPU/GPU split", "cpu": "CPU"}
DIGEST = "ab" * 32
READ_AT = "2026-12-26T10:05:00+00:00"
REPLICAS = "the placement reading cannot be tied to the server that answered. Test each server as its own target."
MISMATCH = "This shows a mismatch, not its cause."
RUN = pytest.mark.usefixtures("local_tokenizer")


def config(expected="gpu", discovery="ollama", others=(), **target):
    return RunConfig(targets=[{"name": "local", "model": "tiny", "url": "http://server/v1", **target,
                               "deployment": {"discovery": discovery, "expected_placement": expected}}, *others],
                     checks=["correctness"])


def reading(placement="gpu", *, digest=None, basis="total_allocation", **changes):
    share = {"gpu": 1.0, "mixed": .75, "cpu": 0.0}[placement]
    return {"target": "local", "state": "observed", "placement": placement, "gpu_share": share, "share_basis": basis,
            "runtime": "ollama", "model": "tiny:latest", "requested_model": "tiny", "source": "ollama /api/ps",
            "collected_at": READ_AT, "scope": "configured endpoint; other replicas unverified",
            "memory": [{"measure": "total_allocation", "device": None, "location": None, "bytes": 1 << 30}],
            "reason": "Runtime reported placement for the requested model.",
            **({"digest": digest} if digest else {}), **changes}


def digest_fact(*loaded, named=None):
    return {"path": "model.digest", "value": list(loaded), "named": named or {}}


def version_fact(value, named=None):
    return {"path": "runtime.version", "value": value, "named": named or {}}


def evaluate(record, cfg=None, *, declared=None, start=(), facts=(), records=(), read=None):
    """``start`` and ``facts`` are what the runtime reported at the start and at the end of the run."""
    cfg = cfg or config()
    fields = {} if declared is None else {"model.digest": {"configured": {"value": declared}}}
    observation = {"deployment": {"fields": fields, "model_placement": record}}
    return evaluate_placement(cfg, cfg.targets[0], observation, records,
                              {"model": {record["model"]}} if read is None else read,
                              {"start": list(start), "end": list(facts)})


def assert_unverified(check, cause, why, expected="gpu"):
    assert check.status == "inconclusive"
    assert check.summary == f"{WANTED[expected]}; not verified: {why}"
    assert_reasons(check, "placement_unverified", sentence="not verified", expected=expected, cause=cause)
    assert ".." not in check.summary and "None" not in check.detail


# --- Evaluator ----------------------------------------------------------------------------------

@pytest.mark.parametrize(("expected", "observed", "passes"), [
    ("gpu", "gpu", True), ("gpu", "mixed", False), ("gpu", "cpu", False),
    ("partial", "gpu", True), ("partial", "mixed", True), ("partial", "cpu", False),
    ("cpu", "gpu", False), ("cpu", "mixed", False), ("cpu", "cpu", True)])
def test_observed_placement_is_compared_with_the_expectation(expected, observed, passes):
    check = evaluate(reading(observed), config(expected))
    assert (check.id, check.title, check.required, check.evidence_ids) == ("placement", "Expected placement", True, [])
    sentence = f"{WANTED[expected]}; the runtime reported {SAID[observed]}."
    if passes:
        assert (check.status, check.summary, check.reasons) == ("pass", sentence, [])
    else:
        assert (check.status, check.summary) == ("fail", f"{sentence} {MISMATCH}")
        assert_reasons(check, "placement_mismatch", sentence="This shows a mismatch", expected=expected,
                       observed=observed)


def test_detail_and_metrics_state_the_evidence():
    check = evaluate(reading("mixed", digest="sha256:" + DIGEST), declared=DIGEST[:12],
                     facts=[version_fact("0.12.5")])
    assert check.detail.split("\n") == [
        "Expected: full GPU placement", "Observed: Mixed · 25% CPU / 75% GPU",
        f"Model: tiny:latest (requested tiny), digest sha256:{DIGEST}", f"Declared digest: {DIGEST[:12]}",
        "Runtime: ollama, version 0.12.5", "Source: ollama /api/ps · 2026-12-26 10:05 UTC",
        "Memory: Total allocation 1 GiB", "Scope: configured endpoint; other replicas unverified"]
    assert check.metrics == {
        "expected": "gpu", "observed": "mixed", "gpu_share": .75, "share_basis": "total_allocation",
        "model": "tiny:latest", "digest": "sha256:" + DIGEST, "runtime": "ollama", "runtime_version": "0.12.5",
        "source": "ollama /api/ps", "collected_at": READ_AT}


@pytest.mark.parametrize("basis", ["weights", "total_allocation"])
def test_llamacpp_split_cannot_disprove_full_gpu(basis):
    check = evaluate(reading("mixed", basis=basis))
    if basis == "weights":
        assert_unverified(check, "split_not_conclusive", "llama.cpp keeps some weights in host memory even with every "
                                                         "layer on the GPU. Use partial for this runtime.")
    else:
        assert check.status == "fail"
    assert evaluate(reading("cpu", basis=basis)).status == "fail"
    assert evaluate(reading("mixed", basis=basis), config("partial")).status == "pass"


@pytest.mark.parametrize(("compute", "passes"), [(0, True), (2 << 30, False)])
def test_llamacpp_weights_on_host_do_not_prove_cpu_only_while_it_holds_gpu_memory(compute, passes):
    memory = [{"measure": "compute_buffers", "device": "CUDA0", "location": "gpu", "bytes": compute},
              {"measure": "weights", "device": "Host", "location": "cpu", "bytes": 1 << 30}]
    check = evaluate(reading("cpu", basis="weights", memory=memory), config("cpu"))
    if passes:
        assert check.status == "pass"
    else:
        assert_unverified(check, "split_not_conclusive", "llama.cpp keeps the weights in host memory but also allocated "
                                                         "GPU memory for this model.", expected="cpu")


@pytest.mark.parametrize("reason", [
    "Requested model was not loaded when placement was observed.",
    "Runtime listed the requested model more than once; placement is ambiguous.",
    "Runtime reported invalid placement values.", "Runtime placement inventory unavailable or invalid.",
    "Run stopped before placement could be observed.",
    "No inference request succeeded, so placement was not observed.", *UNSUPPORTED.values()])
@pytest.mark.parametrize("expected", ["gpu", "cpu"])
def test_missing_evidence_is_never_a_placement(reason, expected):
    cfg = config(expected)
    assert_unverified(evaluate(unknown_placement(cfg.targets[0], reason), cfg), "not_observed", reason, expected)


@pytest.mark.parametrize("observation", [{"deployment": None, "deployment_history": []}, {},
                                         {"deployment": {"fields": {}}}])
def test_a_target_without_a_placement_record_is_unverified(observation):
    cfg = config()
    check = evaluate_placement(cfg, cfg.targets[0], observation, [], {}, {"start": [], "end": []})
    assert_unverified(check, "not_observed", "Placement was not read for this target.")


def response(target="local", named=None, status=200, body=None):
    """A reply that carried these names, by where it named them; ``body`` is its ``backend_id``."""
    named = named or {}
    header = next((name for source in ("x-backend-id", "x-replica-id") for name in named.get(source, ())), None)
    return SimpleNamespace(target=target, _named=named, http_status=status, backend_id=body or header)


def ids(backend=None, replica=None):
    named = {"x-backend-id": backend, "x-replica-id": replica}
    return {source: {name} for source, name in named.items() if name}


def test_one_reading_cannot_cover_several_servers():
    behind = {"name": "replica", "model": "tiny", "url": "http://replica/v1", "route": "replica", "parent": "local"}
    for cfg, records in [(config(route="gateway"), ()), (config(others=[behind]), ()),
                         (config(), [response(named=ids("a")), response(named=ids("b"))])]:
        assert_unverified(evaluate(reading("cpu"), cfg, records=records), "replicas_unresolved", REPLICAS)
    # One backend, or another target's backends, leave this endpoint a single server.
    records = [response(named=ids("a")), response("other", ids("b"))]
    assert evaluate(reading("gpu"), records=records, read=ids("a")).status == "pass"


@pytest.mark.parametrize(("reply", "read", "tied"), [
    # No reply and no reading names a server: Ollama and llama.cpp reached directly.
    ({}, {}, True),
    # Only one side names a server.
    (ids("a"), {}, False), (ids(replica="a"), {}, False),
    ({}, ids("a"), False), ({}, ids(replica="a"), False),
    # Both name one, in the same place.
    (ids("a"), ids("a"), True), (ids("a"), ids("b"), False),
    (ids(replica="a"), ids(replica="a"), True), (ids(replica="a"), ids(replica="b"), False),
    # Both name one, in different places.
    (ids(replica="a"), ids("a"), False),
    # A shared proxy or pool ID says nothing about an ID that only one side carries.
    (ids("worker", "edge"), ids(replica="edge"), False), (ids("pool", "a"), ids("pool"), False),
    (ids(replica="edge"), ids("worker", "edge"), False),
    # Two IDs on both sides.
    (ids("pool", "a"), ids("pool", "a"), True), (ids("pool", "a"), ids("pool", "b"), False),
    (ids("a", "edge"), ids("b", "edge"), False),
    # Different IDs that redaction would make equal.
    (ids("sk-worker-1"), ids("sk-worker-2"), False)])
def test_reply_and_reading_must_carry_the_same_server_ids(reply, read, tied):
    check = evaluate(reading("gpu"), records=[response(named=reply)], read=read)
    if tied:
        assert check.status == "pass"
    else:
        assert_unverified(check, "replicas_unresolved", REPLICAS)
        assert "sk-" not in check.model_dump_json()


@pytest.mark.parametrize(("other", "tied"), [
    (response(named=ids("a")), True), (response(named=ids("b")), False), (response(), False),
    # A proxy can answer an error, or nothing at all, without reaching a server.
    (response(status=503), True), (response(status=None), True), (response(named=ids("b"), status=503), False)])
def test_every_reply_must_come_from_the_server_behind_the_reading(other, tied):
    check = evaluate(reading("gpu"), records=[response(named=ids("a")), other], read=ids("a"))
    if tied:
        assert check.status == "pass"
    else:
        assert_unverified(check, "replicas_unresolved", REPLICAS)


@pytest.mark.parametrize("vram", ["gpu", "cpu"])
@pytest.mark.parametrize(("bodies", "named", "tied"), [
    (("worker2", "worker3"), {}, False), (("worker2", "worker3"), ids(replica="edge"), False),
    # One server's body ID needs no confirmation from the reading, which never carries one.
    (("worker2", "worker2"), {}, True), (("worker2", None), {}, True)])
def test_replies_answered_by_different_servers_are_never_judged(vram, bodies, named, tied):
    check = evaluate(reading(vram), records=[response(named=named, body=body) for body in bodies], read=named)
    if tied:
        assert check.status == ("pass" if vram == "gpu" else "fail")
    else:
        assert_unverified(check, "replicas_unresolved", REPLICAS)


def test_only_the_same_servers_version_and_digest_count():
    def check(*facts):
        return evaluate(reading("gpu", digest=DIGEST), records=[response(named=ids("a"))], read=ids("a"), facts=facts)
    other = check(version_fact("1", ids("a")), digest_fact("cd" * 32, named=ids("b")), version_fact("2", ids("b")),
                  digest_fact("cd" * 32), version_fact("3"))
    assert other.status == "pass" and other.metrics["runtime_version"] == "1" and "cd" * 32 not in other.detail
    assert "version not reported" in check(version_fact("2", ids("b"))).detail
    assert_unverified(check(digest_fact("cd" * 32, named=ids("a"))), "identity_mismatch",
                      "the runtime listed another digest for this model at the end of the run.")


@pytest.mark.parametrize(("names", "runtime", "matches"), [
    # Ollama repeats the requested name; llama.cpp's router answers with the canonical one it listed.
    ((), "ollama", True), (("tiny",), "ollama", True), (("library/Tiny:latest", "tiny"), "ollama", True),
    (("tiny:latest",), "llamacpp", True), (("other",), "ollama", False), (("tiny:1b",), "ollama", False),
    (("TINY",), "llamacpp", False), (("other", "tiny"), "ollama", False)])
def test_responses_must_name_the_model_whose_placement_was_read(names, runtime, matches):
    records = [response(named={"model": set(names)}), response(target="other", named={"model": {"unrelated"}})]
    check = evaluate(reading("gpu", runtime=runtime), records=records)
    if matches:
        assert check.status == "pass" and "Model named in responses" not in check.detail
    else:
        assert_unverified(check, "identity_mismatch",
                          "responses named a different model than the one whose placement was read.")
        assert f"Model named in responses: {names[0]!r}" in check.detail


def test_model_names_are_compared_before_redaction():
    record = reading("gpu", runtime="llamacpp", model="[redacted]")
    check = evaluate(record, records=[response(named={"model": {"sk-model-b"}})], read={"model": {"sk-model-a"}})
    assert_unverified(check, "identity_mismatch",
                      "responses named a different model than the one whose placement was read.")
    assert "Model named in responses: '[redacted]'" in check.detail


@pytest.mark.parametrize(("declared", "matches"), [
    (None, True), ("", True), ("  ", True), (DIGEST, True), ("SHA256:" + DIGEST.upper(), True), (DIGEST[:12], True),
    (DIGEST[:11], False), ("cd" * 32, False), (123456789012, False), ("model-digest", False)])
def test_declared_digest_must_be_the_loaded_model(declared, matches):
    check = evaluate(reading("gpu", digest="sha256:" + DIGEST), declared=declared)
    if matches:
        assert check.status == "pass"
    else:
        assert_unverified(check, "identity_mismatch", "the loaded model's digest differs from the declared one.")


def test_unquoted_integer_digest_can_match():
    assert evaluate(reading("gpu", digest="123456789012" + "0" * 52), declared=123456789012).status == "pass"


def test_missing_loaded_digest_is_not_a_mismatch():
    check = evaluate(reading("gpu"), declared=DIGEST, facts=[digest_fact("cd" * 32)])
    assert check.status == "pass" and "Model: tiny:latest (requested tiny), digest not reported" in check.detail


@pytest.mark.parametrize(("fact", "stale"), [
    (digest_fact("cd" * 32), True), (digest_fact("sha256:" + DIGEST.upper()), False),
    # A replaced model can stay loaded beside the new one; the order of the two means nothing.
    (digest_fact("cd" * 32, DIGEST), True), (digest_fact(DIGEST, "cd" * 32), True),
    (digest_fact(DIGEST, DIGEST), False), (digest_fact(), False)])
def test_model_replaced_after_the_reading_makes_it_stale(fact, stale):
    # What was loaded before the run's first request does not matter.
    check = evaluate(reading("gpu", digest=DIGEST), start=[digest_fact("ab" * 32)], facts=[fact])
    if stale:
        assert_unverified(check, "identity_mismatch", "the runtime listed another digest for this model at the end of the run.")
        assert f"Digest at the end of the run: {'cd' * 32}" in check.detail
    else:
        assert check.status == "pass"


# --- Configuration ------------------------------------------------------------------------------

def test_unset_expectation_adds_no_configuration_key():
    assert "expected_placement" not in Deployment(discovery="ollama").model_dump(mode="json")
    assert Deployment(discovery="ollama", expected_placement="cpu").model_dump()["expected_placement"] == "cpu"


def test_expectation_needs_a_placement_source():
    with pytest.raises(ValidationError) as error:
        config(discovery="none")
    row, = error.value.errors()
    assert row["loc"] == ("targets", 0, "deployment")
    assert row["msg"] == ("Value error, Expected model placement needs a model server that reports it: choose Ollama or "
                          "llama.cpp (deployment.discovery, --runtime-discovery ollama or llamacpp).")
    assert config(discovery="vllm").targets[0].deployment.expected_placement == "gpu"
    with pytest.raises(ValidationError, match="expected_placement"):
        config(expected="mixed")


def test_cli_flags_edit_only_the_first_target():
    argv = ["run", "--url", "http://server/v1", "--model", "tiny", "--expected-placement", "partial",
            "--runtime-discovery=llamacpp"]
    deployment = configuration(parser().parse_args(argv)).targets[0].deployment
    assert (deployment.expected_placement, deployment.discovery) == ("partial", "llamacpp")
    assert cli_invocation(argv)["argv"] == argv
    target = {"name": "one", "url": "http://one/v1", "model": "tiny",
              "deployment": {"discovery": "ollama", "expected_placement": "gpu", "model": {"digest": DIGEST}}}
    saved = {"config_version": 2, "targets": [target, target | {"name": "two"}]}
    args = parser().parse_args(["run", "--from", "previous", "--expected-placement", "cpu"])
    one, two = configuration(args, saved=saved).targets
    assert (one.deployment.expected_placement, two.deployment.expected_placement) == ("cpu", "gpu")
    assert one.deployment.discovery == "ollama" and one.deployment.model == {"digest": DIGEST}
    with pytest.raises(ValueError, match="deployment must be an object"):
        configuration(args, saved={"config_version": 2, "targets": [target | {"deployment": 42}]})


def test_yaml_round_trip_keeps_the_expectation(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config("partial").model_dump(mode="json")))
    loaded = configuration(parser().parse_args(["run", "--config", str(path)]))
    assert loaded.targets[0].deployment.expected_placement == "partial"


def test_try_example_drops_the_expectation_with_its_source():
    values = judged_config()
    values["targets"][0]["deployment"] = {"discovery": "ollama", "expected_placement": "gpu"}
    selected = try_example_config(ConfigDraft.model_validate(values), "refund", "local").targets[0].deployment
    assert (selected.discovery, selected.expected_placement) == ("none", None)


# --- Runs ---------------------------------------------------------------------------------------

def ollama_server(size=10, vram=10, *, name="fake-model", digests=(DIGEST,), versions=("0.12.5",), status=200):
    """Discovery replies; each list is stepped through by one reading, and its last item repeats.

    A tuple of digests lists the model as loaded once for each.
    """
    seen = {"digest": 0, "version": 0, "paths": []}

    def step(kind, values):
        value = values[min(seen[kind], len(values) - 1)]
        seen[kind] += 1
        return value

    async def respond(request, endpoint):
        path = request.url.path
        seen["paths"].append(path)
        if path == "/api/version":
            return httpx.Response(200, json={"version": step("version", versions)})
        if path == "/api/show":
            return httpx.Response(200, json={"details": {}})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if path == "/api/ps" and status == 200:
            listed = ollama(size, vram, name=name)
            loaded = step("digest", digests)
            listed["models"] = [listed["models"][0] | {"digest": digest}
                                for digest in (loaded if isinstance(loaded, tuple) else (loaded,))]
            return httpx.Response(200, json=listed)
        return httpx.Response(status if path == "/api/ps" else 404, json={})
    respond.seen = seen
    return respond


def run(monkeypatch, respond, expected="gpu", discovery="ollama", deployment=None, **extra):
    settings = {**({"expected_placement": expected} if expected else {}), **(deployment or {})}
    with monkeypatch.context() as patch:
        return _virtual_run(patch, discovery, respond, declared=settings, **extra)


def row(report, target="local"):
    found, = [check for check in report.checks if check.id == states.CHECK_ID_PLACEMENT and check.target == target]
    return found


@RUN
@pytest.mark.parametrize(("vram", "expected", "status"), [
    (0, "gpu", "fail"), (0, "cpu", "pass"), (10, "gpu", "pass"), (10, "cpu", "fail"),
    (6, "gpu", "fail"), (6, "partial", "pass")])
def test_run_outcome_follows_the_placement(monkeypatch, vram, expected, status):
    report, _, calls = run(monkeypatch, ollama_server(vram=vram), expected)
    assert calls == ["local"] and row(report).status == status and report.overall == status
    assert {check.id: check.status for check in report.checks if check.id != "placement"}["correctness"] == "pass"


@RUN
def test_run_without_an_expectation_is_unchanged(monkeypatch):
    plain_server, checked_server = ollama_server(vram=0), ollama_server(vram=0)
    plain, plain_requests, _ = run(monkeypatch, plain_server, expected=None)
    checked, checked_requests, _ = run(monkeypatch, checked_server)
    assert plain.overall == "pass" and checked.overall == "fail"
    assert [check.id for check in checked.checks] == [*(check.id for check in plain.checks), "placement"]
    assert len(plain_requests) == len(checked_requests)
    assert sorted(plain_server.seen["paths"]) == sorted(checked_server.seen["paths"])
    before, after = (report.observations["targets"]["local"]["deployment"] for report in (plain, checked))
    assert set(after["model_placement"]) - set(before["model_placement"]) == {"digest"}
    assert set(before["fields"]) == set(after["fields"])
    assert "expected_placement" not in json.dumps(plain.model_dump(mode="json"))
    # Names are kept for the verdict alone.
    assert not any(record._named for record in plain.requests) and all(record._named for record in checked.requests)


@RUN
@pytest.mark.parametrize(("case", "why"), [
    ("unloaded", "Requested model was not loaded when placement was observed."),
    ("http_500", "Runtime placement inventory unavailable or invalid."),
    ("no_success", "No inference request succeeded, so placement was not observed.")])
def test_run_without_placement_evidence_is_inconclusive(monkeypatch, case, why):
    server = ollama_server(name="other" if case == "unloaded" else "fake-model",
                           status=500 if case == "http_500" else 200)
    extra = {"endpoint_kwargs": {"mode": "http_error"}} if case == "no_success" else {}
    report, _, _ = run(monkeypatch, server, **extra)
    assert_unverified(row(report), "not_observed", why)
    assert report.overall == "inconclusive"


@RUN
def test_other_runtimes_stay_explicit(monkeypatch):
    async def respond(request, endpoint):
        if request.url.path == "/get_server_info":
            return httpx.Response(200, json=sglang(model="fake-model"))
        if request.url.path == "/models":
            return httpx.Response(200, json=llamacpp([device("device", "CUDA0", 90), device("host", "Host", 10)],
                                                     model_id="fake-model"))
        return httpx.Response(404, json={})
    report, _, _ = run(monkeypatch, respond, discovery="sglang")
    assert_unverified(row(report), "not_observed", "SGLang reports device memory for the model but not a CPU/GPU split.")
    report, _, _ = run(monkeypatch, respond, discovery="tgi")
    assert_unverified(row(report), "not_observed", UNSUPPORTED["tgi"])
    report, _, _ = run(monkeypatch, respond, "partial", discovery="llamacpp")
    assert row(report).status == report.overall == "pass"


@RUN
def test_untagged_model_replaced_during_the_run_is_stale(monkeypatch):
    # /api/ps is read for residency (twice), the first snapshot and the placement, then by the end snapshot.
    server = ollama_server(name="fake-model:latest", digests=(*[DIGEST] * 4, "cd" * 32))
    report, _, _ = run(monkeypatch, server)
    assert server.seen["paths"].count("/api/ps") == 5
    assert_unverified(row(report), "identity_mismatch", "the runtime listed another digest for this model at the end of the run.")
    observation = report.observations["targets"]["local"]
    assert "model.digest" not in observation["deployment"]["fields"]
    plain, _, _ = run(monkeypatch, ollama_server(name="fake-model:latest"), expected=None)
    assert "model.digest" not in plain.observations["targets"]["local"]["deployment_history"][-1]["fields"]


@RUN
@pytest.mark.parametrize("vram", [0, 10])
@pytest.mark.parametrize("loaded", [("cd" * 32, DIGEST), (DIGEST, "cd" * 32)])
def test_replaced_model_still_loaded_beside_the_new_one_is_stale(monkeypatch, loaded, vram):
    # Ollama does this when a tag is pulled again and used while the old model is still loaded.
    report, _, _ = run(monkeypatch, ollama_server(vram=vram, digests=(*[DIGEST] * 4, loaded)))
    assert_unverified(row(report), "identity_mismatch", "the runtime listed another digest for this model at the end of the run.")
    assert f"Digest at the end of the run: {'cd' * 32}" in row(report).detail


@RUN
@pytest.mark.parametrize("vram", [0, 10])
@pytest.mark.parametrize("last", [DIGEST, "cd" * 32])
def test_slow_placement_answer_cannot_hide_a_replaced_model(monkeypatch, last, vram):
    # The placement reading runs beside the requests: here its answer arrives after the whole end snapshot.
    from giraffe import deployment
    server, snapshot, ended = ollama_server(vram=vram, digests=(*[DIGEST] * 4, last)), deployment.snapshot, asyncio.Event()

    async def observed_snapshot(*args, **kwargs):
        result = await snapshot(*args, **kwargs)
        if server.seen["digest"] == 5:
            ended.set()
        return result
    monkeypatch.setattr(deployment, "snapshot", observed_snapshot)

    async def respond(request, endpoint):
        response = await server(request, endpoint)
        if request.url.path == "/api/ps" and server.seen["digest"] == 4:
            await ended.wait()
        return response
    report, _, _ = run(monkeypatch, respond)
    assert ended.is_set()
    if last == DIGEST:
        assert row(report).status == ("pass" if vram else "fail")
    else:
        assert_unverified(row(report), "identity_mismatch",
                          "the runtime listed another digest for this model at the end of the run.")


@RUN
@pytest.mark.parametrize("replaced", [True, False])
def test_collector_metadata_never_stands_in_for_the_runtime_identity(monkeypatch, replaced):
    # A collector adds one more snapshot before the placement reading.
    server = ollama_server(digests=(*[DIGEST] * 5, "cd" * 32 if replaced else DIGEST))

    async def respond(request, endpoint):
        if request.url.host == "collector":
            return httpx.Response(200, json={"model": {"digest": DIGEST if replaced else "cd" * 32},
                                             "runtime": {"version": "collector"}})
        return await server(request, endpoint)
    report, _, _ = run(monkeypatch, respond, deployment={"collector_url": "http://collector/metadata"})
    end = report.observations["targets"]["local"]["deployment_history"][-1]
    assert end["fields"]["model.digest"]["reported"]["provenance"] == "configured-collector"
    if replaced:
        assert_unverified(row(report), "identity_mismatch", "the runtime listed another digest for this model at the end of the run.")
    else:
        assert row(report).status == "pass"
    assert "Runtime: ollama, version 0.12.5" in row(report).detail


@RUN
@pytest.mark.parametrize(("headers", "cached"), [
    ({"Age": "86400", "Cache-Control": "max-age=60"}, True), ({"Age": "86400, 60"}, True),
    ({"Age": "0"}, False), ({"Age": "0, 0"}, False), ({}, False)])
def test_cached_reading_is_stale(monkeypatch, headers, cached):
    server = ollama_server()

    async def respond(request, endpoint):
        response = await server(request, endpoint)
        response.headers.update(headers)
        return response
    report, _, _ = run(monkeypatch, respond)
    if cached:
        assert_unverified(row(report), "not_observed",
                          "Runtime placement came from an HTTP cache, so it may predate this run.")
    else:
        assert row(report).status == "pass"


@RUN
@pytest.mark.parametrize(("answered", "read", "passes"), [
    ([ids("a")], ids("b"), False), ([ids("a")], ids("a"), True),
    ([ids("sk-worker-1"), ids("sk-worker-2")], {}, False), ([ids("sk-worker-1")], ids("sk-worker-2"), False),
    ([ids("pool", "a")], ids("pool", "b"), False), ([ids("pool", "a")], ids("pool", "a"), True),
    # A balancer that names the server behind each reply but merges every server's models into one unnamed list.
    ([ids("a")], {}, False), ([{}], {}, True), ([{}], ids("a"), False),
    # The same balancer behind a proxy that puts one ID on everything.
    ([ids("worker", "edge")], ids(replica="edge"), False),
    # Two proxies in a row can each add the header: that is one path, not two replicas.
    ([{"x-backend-id": ["edge", "a"]}], {"x-backend-id": ["edge", "a"]}, True),
    ([{"x-backend-id": ["edge", "a"]}], {"x-backend-id": ["edge", "b"]}, False)])
def test_run_compares_the_servers_that_named_themselves(monkeypatch, answered, read, passes):
    from tests import fake_endpoint
    server, head, turns = ollama_server(), fake_endpoint._head, itertools.cycle(answered)

    def headers(named):
        return [(source, name) for source, names in named.items() for name in names]
    monkeypatch.setattr(fake_endpoint, "_head", lambda status, sent: head(status, [*sent, *headers(next(turns))]))

    async def respond(request, endpoint):
        response = await server(request, endpoint)
        response.headers.update(headers(read))
        return response
    report, _, _ = run(monkeypatch, respond)
    if passes:
        assert row(report).status == "pass"
    else:
        assert_unverified(row(report), "replicas_unresolved", REPLICAS)
    assert "_named" not in report.model_dump_json()


@RUN
@pytest.mark.parametrize(("opening", "passes"), [("other-model", False), ("fake-model:latest", True)])
def test_model_named_only_by_an_early_chunk_still_counts(monkeypatch, opening, passes):
    report, _, _ = run(monkeypatch, ollama_server(),
                       endpoint_kwargs={"initial_completion_metadata": {"model": opening}})
    assert {r.observed_model for r in report.requests if r.stream} == {"fake-model"}
    if passes:
        assert row(report).status == "pass"
    else:
        assert_unverified(row(report), "identity_mismatch",
                          "responses named a different model than the one whose placement was read.")


@RUN
@pytest.mark.parametrize("size", [1 << 63, 10 ** 36, 10 ** 400], ids=["int64", "decimal", "float"])
def test_impossible_size_never_loses_the_report(monkeypatch, tmp_path, size):
    report, _, _ = run(monkeypatch, ollama_server(size=size, vram=size))
    assert_unverified(row(report), "not_observed", "Runtime reported invalid placement values.")
    from giraffe.reporting import write_report
    write_report(report, tmp_path)
    assert json.loads((tmp_path / "report.json").read_text())["overall"] == "inconclusive"


@RUN
@pytest.mark.parametrize(("headers", "used"), [
    ({"X-Backend-ID": "b"}, False), ({}, False), ({"X-Backend-ID": "a", "Age": "86400"}, False),
    ({"X-Backend-ID": "a"}, True)])
def test_end_of_run_facts_count_only_fresh_and_from_the_same_server(monkeypatch, headers, used):
    from tests import fake_endpoint
    head = fake_endpoint._head
    monkeypatch.setattr(fake_endpoint, "_head", lambda status, sent: head(status, [*sent, ("X-Backend-ID", "a")]))
    # The end snapshot alone sees the second version and digest.
    server = ollama_server(digests=(*[DIGEST] * 4, "cd" * 32), versions=("0.12.5", "0.12.6"))

    async def respond(request, endpoint):
        response = await server(request, endpoint)
        response.headers.update(headers if server.seen["version"] > 1 else {"X-Backend-ID": "a"})
        return response
    report, _, _ = run(monkeypatch, respond)
    assert row(report).metrics["runtime_version"] == ("0.12.6" if used else "0.12.5")
    if used:
        assert_unverified(row(report), "identity_mismatch", "the runtime listed another digest for this model at the end of the run.")
    else:
        assert row(report).status == "pass"


@RUN
def test_version_after_a_restart_is_the_one_shown(monkeypatch):
    report, _, _ = run(monkeypatch, ollama_server(versions=("0.12.5", "0.12.6")))
    assert row(report).metrics["runtime_version"] == "0.12.6"
    assert "Runtime: ollama, version 0.12.6" in row(report).detail


@RUN
def test_a_run_out_of_time_still_shows_the_runtime_version(monkeypatch):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual
    server = ollama_server()

    async def respond(request):
        return await server(request, None)
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(respond)))

    async def scenario():
        with SimEndpoint(response_delay=lambda payload: 1) as endpoint:
            return await runner.run_suite(RunConfig.model_validate({
                "targets": [{"name": "local", "url": endpoint.url, "model": "fake-model",
                             "deployment": {"discovery": "ollama", "expected_placement": "gpu"}}],
                "checks": ["correctness"], "concurrency": 1, "max_duration_seconds": 2.5}))
    report = run_virtual(monkeypatch, scenario())
    assert report.abort_reason
    assert row(report).status == "pass"
    assert "Runtime: ollama, version 0.12.5" in row(report).detail


@RUN
@pytest.mark.parametrize("source", ["inline", "metadata_file"])
def test_declared_digest_counts_from_every_source(monkeypatch, tmp_path, source):
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps({"model": {"digest": "cd" * 32}}))
    declared = {"metadata_file": str(path)} if source == "metadata_file" else {"model": {"digest": "cd" * 32}}
    report, _, _ = run(monkeypatch, ollama_server(), deployment=declared)
    assert_unverified(row(report), "identity_mismatch", "the loaded model's digest differs from the declared one.")


@RUN
def test_snapshot_failure_leaves_the_expectation_unverified(monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("snapshot failed")
    monkeypatch.setattr("giraffe.deployment.snapshot", broken)
    report, _, _ = run(monkeypatch, ollama_server())
    assert_unverified(row(report), "not_observed", "Placement was not read for this target.")


@RUN
def test_only_the_target_that_declares_it_gets_a_row(monkeypatch):
    real = RunConfig.model_validate

    def with_expectation(values):
        if isinstance(values, dict) and len(values.get("targets", ())) == 2:
            values["targets"][1]["deployment"]["expected_placement"] = "gpu"
        return real(values)
    monkeypatch.setattr(RunConfig, "model_validate", with_expectation)
    report, _, _ = _stop_during_collection(monkeypatch, targets=("one", "two"), finished=("one",))
    assert [check.target for check in report.checks if check.id == "placement"] == ["two"]
    assert_unverified(row(report, "two"), "not_observed", "Run stopped before placement could be observed.")


@RUN
def test_target_that_never_started_is_unverified(monkeypatch):
    from giraffe import runner
    from tests.sim_endpoint import SimEndpoint
    from tests.virtual_clock import run_virtual
    server = ollama_server()

    async def respond(request):
        return await server(request, None)
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(respond)))

    async def scenario():
        with SimEndpoint(response_delay=lambda payload: 30) as first, SimEndpoint() as second:
            report = await runner.run_suite(RunConfig.model_validate({
                "targets": [{"name": name, "url": endpoint.url, "model": "fake-model",
                             "deployment": {"discovery": "ollama", "expected_placement": "gpu"}}
                            for name, endpoint in (("first", first), ("second", second))],
                "checks": ["correctness"], "max_duration_seconds": 2, "request_timeout_seconds": 60}))
            assert second.requests == []
            return report
    report = run_virtual(monkeypatch, scenario())
    assert_unverified(row(report, "first"), "not_observed",
                      "No inference request succeeded, so placement was not observed.")
    assert_unverified(row(report, "second"), "not_observed", "Placement was not read for this target.")
    assert report.overall == "inconclusive"


@RUN
def test_run_stopped_before_it_started_still_reports(monkeypatch):
    from giraffe import runner
    from tests.virtual_clock import run_virtual

    async def scenario():
        stop = asyncio.Event()
        stop.set()
        return await runner.run_suite(config(), stop_event=stop)
    assert_unverified(row(run_virtual(monkeypatch, scenario())), "not_observed", "Placement was not read for this target.")


def test_run_blocked_before_traffic_still_lists_the_expectation():
    from giraffe.check_finalization import blocked_before_checks
    plain = {"name": "plain", "model": "tiny", "url": "http://other/v1"}
    rows = blocked_before_checks(config(others=[plain]), "GPU memory was in use.")
    assert [(check.target, check.id, check.title, check.status) for check in rows] == [
        ("local", "correctness", "Answer correctness", "blocked"), ("local", "placement", "Expected placement", "blocked"),
        ("plain", "correctness", "Answer correctness", "blocked")]


def test_cli_blocked_by_its_connection_check_still_lists_the_expectation(tmp_path, monkeypatch):
    async def unreachable(target, config):
        raise PreflightError("Could not reach the model.")
    monkeypatch.setattr("giraffe.preflight.check_target", unreachable)

    async def no_residency(config):
        return {}
    monkeypatch.setattr("giraffe.deployment.preparation_residency", no_residency)
    junit = tmp_path / "junit.xml"
    assert main(["run", "--url", "http://127.0.0.1:9/v1", "--model", "tiny", "--checks", "access", "--runtime-discovery",
                 "ollama", "--expected-placement", "gpu", "--output", str(tmp_path / "run"), "--junit", str(junit)]) == 3
    assert "Expected placement" in junit.read_text()


def test_recovered_run_still_lists_the_expectation(tmp_path):
    from giraffe.evidence import recover_evidence
    from giraffe.models import CURRENT_SCHEMA
    manifest = {"config": config().model_dump(mode="json")}
    (tmp_path / "evidence.jsonl").write_text(json.dumps(
        {"type": "header", "schema_version": CURRENT_SCHEMA, "run_id": "killed", "manifest": manifest}) + "\n")
    report = recover_evidence(tmp_path, {"manifest": manifest})
    assert (row(report).title, row(report).status) == ("Expected placement", "inconclusive")
    assert "Giraffe stopped before this run finished" in row(report).summary


# --- Reports, baselines and the command line ----------------------------------------------------

@RUN
def test_new_expectation_stays_comparable_with_an_older_baseline(monkeypatch):
    from giraffe.reporting import compare_baseline
    tagged = {"name": "fake-model:latest", "vram": 0}
    baseline, _, _ = run(monkeypatch, ollama_server(**tagged), expected=None)
    control, _, _ = run(monkeypatch, ollama_server(**tagged), expected=None)
    checked, _, _ = run(monkeypatch, ollama_server(**tagged))
    plain, failing = (compare_baseline(report, baseline) for report in (control, checked))
    old, new = (result.baseline["targets"][0] for result in (plain, failing))
    assert new["comparability"] == old["comparability"] == "comparable"
    for key in ("status", "reasons", "reason_details", "configuration_diff"):
        if key == "configuration_diff":
            assert [(item["field"], item["change"]) for item in new[key]["fields"]] == [
                (item["field"], item["change"]) for item in old[key]["fields"]]
        else:
            assert new[key] == old[key], key
    assert (plain.overall, failing.overall) == (plain.baseline["status"], "fail")
    assert row(failing).status == "fail"


@RUN
def test_every_report_shows_the_expectation_and_the_evidence(monkeypatch, tmp_path):
    import io

    from giraffe.ci_output import write_junit, write_summary_md
    from giraffe.cli_parser import load_report
    from giraffe.report_html import write_report_html
    from giraffe.reporting import write_report
    from giraffe.terminal_summary import print_run_summary
    from tests.test_report_export import export_text
    report, _, _ = run(monkeypatch, ollama_server(vram=0), retention="none")
    path = write_report(report, tmp_path)
    assert write_report_html(tmp_path).status == "written"
    saved = load_report(path)
    assert row(saved).model_dump() == row(report).model_dump()
    rerun = configuration(parser().parse_args(["run", "--from", str(tmp_path)]))
    assert rerun.targets[0].deployment.expected_placement == "gpu"
    write_junit(saved, tmp_path / "junit.xml")
    write_summary_md(saved, tmp_path / "summary.md")
    terminal = io.StringIO()
    print_run_summary(saved, path, None, stream=terminal, verbose=True)
    texts = {"junit": (tmp_path / "junit.xml").read_text(), "markdown": (tmp_path / "summary.md").read_text(),
             "terminal": terminal.getvalue(), "html": export_text(tmp_path)}
    for name, text in texts.items():
        flat = " ".join(text.split())
        for fact in ("Expected placement", "Expected full GPU placement; the runtime reported CPU.",
                     "Observed: CPU", "version 0.12.5", "ollama /api/ps"):
            assert fact in flat, (name, fact)


@pytest.mark.realtime(reason="runs the CLI against a socket FakeEndpoint")
@RUN
@pytest.mark.parametrize(("vram", "expected", "code"), [(10, "gpu", 0), (0, "gpu", 1), (11, "gpu", 2)])
def test_cli_exit_code_follows_the_expectation(monkeypatch, tmp_path, vram, expected, code):
    from tests.fake_endpoint import FakeEndpoint
    server = ollama_server(vram=vram)

    async def respond(request):
        return await server(request, None)
    monkeypatch.setattr("giraffe.deployment._discovery_client",
                        lambda *_: httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    with FakeEndpoint() as endpoint:
        assert main(["run", "--url", endpoint.url, "--model", "fake-model", "--checks", "access",
                     "--runtime-discovery", "ollama", "--expected-placement", expected,
                     "--output", str(tmp_path / "run")]) == code


def test_cli_expectation_without_a_source_is_a_usage_error(tmp_path, capsys):
    assert main(["run", "--url", "http://server/v1", "--model", "tiny", "--expected-placement", "gpu",
                 "--output", str(tmp_path / "run")]) == states.EXIT_CODE_USAGE
    assert "Expected model placement needs a model server that reports it" in capsys.readouterr().err
