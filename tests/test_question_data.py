import json
from importlib import resources

import pytest

from giraffe import question_data
from giraffe.caps import MAX_REQUEST_PACK_BYTES
from giraffe.fixtures import score_response, short_fixtures
from giraffe.models import RequestRecord, RunConfig
from giraffe.request_pack import load_request_pack, pack_specs


@pytest.fixture
def questions_directory(tmp_path, monkeypatch):
    directory = tmp_path / "data" / "questions"
    directory.mkdir(parents=True)
    monkeypatch.setattr(question_data.resources, "files", lambda package: tmp_path)
    yield directory
    question_data._text.cache_clear()
    question_data._data.cache_clear()
    question_data._pack.cache_clear()


def test_bundled_short_pack_and_local_pack_keep_distinct_scoring():
    path = resources.files("giraffe").joinpath("data", "questions", "short.json")
    with resources.as_file(path) as local_path:
        local_pack = load_request_pack(local_path)
    built_in_pack = question_data.pack("short.json")
    assert local_pack == built_in_pack
    assert [case.fixture_id for case in built_in_pack.cases] == ["short.code.v2", "short.copy.v2"]
    case = question_data.case("short.json", "short.code.v2")
    assert case.expected == "K7P4"
    assert case.messages[0].content == "The box label is K7P4. Reply with the box label only."

    config = RunConfig(
        targets=[{"name": "local", "url": "http://localhost", "model": "test"}],
        checks=["correctness"],
    )
    builtin = short_fixtures(config)[0]
    local_config = RunConfig.model_validate(config.model_dump() | {
        "request_source": "request_pack", "request_pack": local_pack.model_dump(),
    })
    local = pack_specs(local_config)[0]
    assert builtin.messages == local.messages
    assert builtin.fixture_id == "short.code.v2"
    assert local.fixture_id == "pack:short.code.v2"
    record = RequestRecord(
        id="one", target="local", fixture_id=builtin.fixture_id, scenario=builtin.scenario,
        check_ids=builtin.check_ids, started_at="2026-10-04T00:00:00Z", status="completed",
        valid=True, output="K7P4.",
    )
    assert score_response(builtin, record).score is True
    assert score_response(local, record).score is False


def test_loads_isolate_nested_mutation_and_preserve_answer_presence(questions_directory):
    name = "example.json"
    message = {"role": "user", "content": "Return a value."}
    cases = [
        {"fixture_id": "object", "messages": [message], "scorer": "json",
         "schema": {"properties": {"items": {"type": "array"}}}, "expected": {"items": [1]},
         "options": {"stop": ["END"]}},
        {"fixture_id": "null", "messages": [message], "scorer": "json",
         "schema": {"type": "null"}, "expected": None},
        {"fixture_id": "absent", "messages": [message], "scorer": "none"},
    ]
    value = {"version": 1, "cases": cases}
    path = questions_directory / name
    path.write_text(json.dumps(value), encoding="utf-8")

    parsed = question_data.data(name)
    parsed["cases"][0]["messages"][0]["content"] = "Changed"
    first = question_data.case(name, "object")
    first.messages[0].content = "Changed"
    first.schema_["properties"].clear()
    first.options["stop"].append("MORE")
    first.expected["items"].append(2)
    question_data.pack(name).cases.clear()
    path.unlink()

    assert question_data.data(name) == value
    pack = question_data.pack(name)
    assert [case.fixture_id for case in pack.cases] == ["object", "null", "absent"]
    assert pack.cases[0].model_dump(exclude_defaults=True) == cases[0]
    assert question_data.case(name, "object") == pack.cases[0]
    assert "expected" in pack.cases[1].model_fields_set
    assert "expected" not in pack.cases[2].model_fields_set
    with pytest.raises(ValueError, match="example.json.*no case.*missing"):
        question_data.case(name, "missing")


@pytest.mark.parametrize("name", ["../example.json", "/example.json", "sub\\example.json", "example"])
def test_rejects_names_outside_question_directory(name):
    with pytest.raises(ValueError, match="Invalid built-in question file name"):
        question_data.text(name)


def test_bundled_text_preserves_unicode_and_line_endings(questions_directory):
    original = "one\r\ntwó\n"
    (questions_directory / "example.txt").write_bytes(original.encode("utf-8"))
    assert question_data.text("example.txt") == original


@pytest.mark.parametrize(("content", "match"), [
    (None, "Cannot read.*example.json"),
    (b"\xff", "Cannot read.*example.json"),
    (b"{", "Invalid request pack.*example.json"),
    (b" " * (MAX_REQUEST_PACK_BYTES + 1), "example.json.*exceeds 1 MiB"),
    (b'{"version":1,"cases":[]}', "Invalid request pack.*example.json"),
])
def test_rejects_bad_builtin_packs(questions_directory, content, match):
    if content is not None:
        (questions_directory / "example.json").write_bytes(content)
    with pytest.raises(ValueError, match=match):
        question_data.pack("example.json")


def test_unrendered_question_data_is_not_a_runnable_pack(questions_directory):
    path = questions_directory / "template.json"
    value = {"prompt": "The label is {expected}."}
    path.write_text(json.dumps(value), encoding="utf-8")
    assert question_data.data("template.json") == value
    with pytest.raises(ValueError, match="cases"):
        load_request_pack(path)
    with pytest.raises(ValueError, match="template.json"):
        question_data.pack("template.json")
