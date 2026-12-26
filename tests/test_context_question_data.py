import pytest

from giraffe import fixtures
from giraffe.models import RunConfig
from giraffe.question_data import data


@pytest.fixture
def load_context_data(monkeypatch):
    def replace(value):
        fixtures._context_questions.cache_clear()
        monkeypatch.setattr(fixtures, "question_data", lambda _: value)

    yield replace
    fixtures._context_questions.cache_clear()


@pytest.mark.parametrize("fact", ["The box label is missing.", "The box label is {code}.",
                                  "{expected} {unknown}", "{{expected}}", "{expected} and {expected}"])
def test_context_fact_requires_one_supported_placeholder(load_context_data, fact):
    load_context_data(data("context.json") | {"fact": fact})

    with pytest.raises(ValueError, match="exactly the \\{expected\\} placeholder"):
        fixtures._context_questions()


@pytest.mark.parametrize("update", [{"context.long.end.v2": None}, {"context.long.end.v2": 123456},
                                    {"context.long.extra.v2": "012345"}])
def test_context_requires_string_labels_for_exactly_the_supported_positions(load_context_data, update):
    content = data("context.json")
    for fixture_id, value in update.items():
        if value is None:
            content["expected"].pop(fixture_id)
        else:
            content["expected"][fixture_id] = value
    load_context_data(content)

    with pytest.raises(ValueError, match="six-character label for each size and position"):
        fixtures._context_questions()


def test_context_alternate_changes_only_the_suffix_and_input_length(load_context_data):
    source = data("context.json")
    source["expected"]["context.long.middle.v2"] = "012345"
    load_context_data(source)
    config = RunConfig.model_validate({
        "targets": [{"name": "local", "url": "http://endpoint.invalid/v1", "model": "m"}],
        "checks": ["context"],
        "context_limit": 2048,
        "max_output_tokens": 409,
        "request_options": {"temperature": .43},
    })

    ordinary = fixtures._context_request(config, "long", "middle")
    alternate = fixtures._context_request(config, "long", "middle", alternate_suffix=True)
    body = ordinary.messages[0]["content"].removesuffix("\nReply with the box label only.")
    assert "The box label is 012345." in body
    assert alternate.messages == [
        {"role": "user", "content": body + "\nReply with the box label only, no other text."},
    ]
    assert alternate.input_chars == len(alternate.messages[0]["content"])
    assert ordinary.input_chars == len(ordinary.messages[0]["content"])
    assert alternate.expected == ordinary.expected == "012345"
    assert alternate.options == ordinary.options == {}
    assert alternate.workload == ordinary.workload
