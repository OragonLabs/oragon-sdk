"""A tool call the caller could not run never reaches the caller.

A small model offered tools sometimes names one that was never declared, or
leaves out an argument the declaration requires. Either one moves our problem
into the caller's code: they parse the arguments, hit a KeyError or call a
function that does not exist, and the traceback is theirs.

The rule already existed for the recheck round, which refuses to promote an
undeclared name however well formed it is. These hold it for every round.
"""

import json

import pytest

from oragon.local.tools import keep_runnable, parse_tool_calls, runnable_calls

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "required": ["city"],
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        },
    },
}
TOOLS = [WEATHER]


def call(name, arguments):
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_a_call_matching_its_declaration_is_kept():
    calls = [call("get_weather", {"city": "Lagos"})]
    assert runnable_calls(calls, TOOLS) == calls


def test_an_optional_argument_is_allowed_through():
    calls = [call("get_weather", {"city": "Lagos", "days": 3})]
    assert runnable_calls(calls, TOOLS) == calls


def test_a_tool_nobody_declared_is_dropped():
    assert runnable_calls([call("launch_rocket", {})], TOOLS) == []


def test_a_missing_required_argument_drops_the_call():
    """Rather than reach the caller's code and raise a KeyError there."""
    assert runnable_calls([call("get_weather", {})], TOOLS) == []


def test_an_argument_of_the_wrong_type_drops_the_call():
    assert runnable_calls([call("get_weather", {"city": 42})], TOOLS) == []
    assert runnable_calls([call("get_weather", {"city": "Lagos", "days": "three"})], TOOLS) == []


def test_true_is_not_a_number():
    """A bool is an int in Python, and that must not satisfy `integer` here."""
    assert runnable_calls([call("get_weather", {"city": "Lagos", "days": True})], TOOLS) == []


def test_arguments_that_are_not_an_object_drop_the_call():
    broken = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps(["Lagos"])},
    }
    assert runnable_calls([broken], TOOLS) == []


def test_arguments_that_are_not_json_drop_the_call():
    broken = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{city: Lagos"},
    }
    assert runnable_calls([broken], TOOLS) == []


def test_a_schema_that_declares_nothing_accepts_anything():
    """The declaration is the contract; a loose one is the caller's choice."""
    loose = [{"type": "function", "function": {"name": "anything"}}]
    calls = [call("anything", {"whatever": [1, 2, 3]})]
    assert runnable_calls(calls, loose) == calls


def test_without_declarations_nothing_is_judged():
    calls = [call("get_weather", {})]
    assert runnable_calls(calls, None) == calls


@pytest.mark.parametrize("tools", [TOOLS, None])
def test_a_good_reply_is_untouched(tools):
    text = 'Sure.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lagos"}}\n</tool_call>'
    content, calls = keep_runnable(*parse_tool_calls(text), tools, text)
    assert content == "Sure."
    assert [c["function"]["name"] for c in calls] == ["get_weather"]


def test_a_dropped_call_does_not_leave_an_empty_answer():
    """The model said nothing but an unusable call, so the caller sees the
    words rather than a blank reply with nothing to act on."""
    text = '<tool_call>\n{"name": "launch_rocket", "arguments": {}}\n</tool_call>'
    content, calls = keep_runnable(*parse_tool_calls(text), TOOLS, text)
    assert calls == []
    assert content == text.strip()


def test_words_beside_a_dropped_call_are_kept():
    text = 'I will check.\n<tool_call>\n{"name": "nope", "arguments": {}}\n</tool_call>'
    content, calls = keep_runnable(*parse_tool_calls(text), TOOLS, text)
    assert calls == []
    assert content == "I will check."


def test_one_good_call_survives_a_bad_one():
    text = (
        '<tool_call>\n{"name": "nope", "arguments": {}}\n</tool_call>'
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Abuja"}}\n</tool_call>'
    )
    _, calls = keep_runnable(*parse_tool_calls(text), TOOLS, text)
    assert [c["function"]["name"] for c in calls] == ["get_weather"]
