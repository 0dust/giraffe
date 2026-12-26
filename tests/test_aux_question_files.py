import pytest

from giraffe.probe_questions import probe_messages
from giraffe.tool_checks import default_tool_fixture


@pytest.mark.parametrize(("fixture_id", "prompt"), [
    ("performance-evidence", "Reply with 1."),
    ("connection", "Reply with OK."),
    ("gateway-policy-v1", "Reply with exactly the word OK."),
])
def test_probe_messages_preserve_content_and_are_fresh(fixture_id, prompt):
    messages = probe_messages(fixture_id)
    assert messages == [{"role": "user", "content": prompt}]
    messages[0]["content"] = "changed"
    assert probe_messages(fixture_id) == [{"role": "user", "content": prompt}]


def test_default_tool_fixture_copies_message_schema_and_expected_arguments():
    fixture = default_tool_fixture()
    assert fixture.fixture_id == "weather"
    assert fixture.messages[0].content == "Use get_weather to check the weather in Delhi."
    assert fixture.tools[0]["function"]["name"] == fixture.expected_calls[0].name == "get_weather"
    assert fixture.expected_calls[0].arguments == {"city": "Delhi"}

    fixture.messages[0].content = "changed"
    fixture.tools[0]["function"]["parameters"]["properties"]["city"]["type"] = "number"
    fixture.expected_calls[0].arguments["city"] = "changed"

    fresh = default_tool_fixture()
    assert fresh.messages[0].content == "Use get_weather to check the weather in Delhi."
    assert fresh.tools[0]["function"]["parameters"]["properties"]["city"] == {"type": "string"}
    assert fresh.expected_calls[0].arguments == {"city": "Delhi"}
