"""Checked JSON on servers that are not Oragon's engine: which way each is
asked (json_schema, the tool channel, json_object, the prompt), the step
down when one is refused, and the rule that a cut answer is never retried."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import Oragon, user  # noqa: E402
from oragon.local.errors import TruncatedError  # noqa: E402
from oragon.remote import _json_strategy as js  # noqa: E402
from oragon.runtimes import Capabilities, _profiles, profile  # noqa: E402

SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}, "required": ["total"]}
REFUSED = {"error": {"message": "response_format json_schema is not supported for this model"}}


def caps(**kw):
    return Capabilities(runtime="x", model="m", **kw)


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    monkeypatch.delenv("ORAGON_SERVER_URL", raising=False)
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def ollama():
    fake = FakeServer(flavor="ollama", loaded=[{"name": "tiny-model", "context_length": 8192}])
    yield fake
    fake.close()


def _call(**extra):
    return {"id": "c1", "type": "function", "function": {"name": js.CHANNEL_TOOL, "arguments": json.dumps(extra)}}


# -- choosing --------------------------------------------------------------


@pytest.mark.parametrize("known,tool_channel,mode", [
    ({}, True, "json_schema"),
    ({"json_schema": True}, True, "json_schema"),
    ({"json_schema": False, "tools": True}, True, "tools"),
    ({"json_schema": False, "tools": None}, True, "json_object"),
    ({"json_schema": False, "tools": True}, False, "json_object"),
    ({"json_schema": False, "tools": False, "json_object": False}, True, "prompt"),
])
def test_the_best_way_the_server_offers_is_chosen(known, tool_channel, mode):
    assert js.choose(SCHEMA, caps(**known), None, tool_channel) == mode


def test_no_schema_means_json_object_or_the_prompt():
    assert js.choose(None, caps(tools=True), None, True) == "json_object"
    assert js.choose({}, caps(json_object=False), None, True) == "prompt"


def test_a_remembered_step_is_never_climbed_back():
    assert js.choose(SCHEMA, caps(json_schema=True, tools=True), "tools", True) == "tools"
    assert js.choose(SCHEMA, caps(tools=True), "tools", False) == "json_object"
    assert js.choose(SCHEMA, caps(), "prompt", True) == "prompt"


def test_the_channel_forces_its_tool_only_where_tool_choice_is_honoured():
    honoured, ignored = {}, {}
    js.apply(honoured, "tools", SCHEMA, caps(tool_choice=None))
    js.apply(ignored, "tools", SCHEMA, caps(tool_choice=False))
    assert honoured["tool_choice"] == {"type": "function", "function": {"name": js.CHANNEL_TOOL}}
    assert "tool_choice" not in ignored
    assert ignored["tools"][0]["function"]["parameters"] == SCHEMA
    assert "response_format" not in ignored


def test_step_down_goes_schema_then_channel_then_json_object_then_prompt():
    known = caps(tools=True)
    payload = {"messages": [], "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA}}}
    lower, mode = js.step_down(payload, known)
    assert mode == "tools" and js.uses_channel(lower) and "response_format" not in lower
    lower, mode = js.step_down(lower, known)
    assert mode == "json_object" and lower["response_format"] == {"type": "json_object"} and "tools" not in lower
    lower, mode = js.step_down(lower, known)
    assert mode == "prompt" and "response_format" not in lower
    assert js.step_down(lower, known) == (None, "prompt")


def test_step_down_skips_the_channel_beside_the_callers_own_tools():
    payload = {"tools": [{"type": "function", "function": {"name": "lookup"}}],
               "response_format": {"type": "json_schema", "json_schema": {"schema": SCHEMA}}}
    lower, mode = js.step_down(payload, caps(tools=True))
    assert mode == "json_object" and lower["tools"] == payload["tools"]


# -- reading the reply -----------------------------------------------------


def _body(message, finish="tool_calls"):
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": {"completion_tokens": 3}}


def test_the_channel_call_becomes_the_text():
    payload = {"tools": [js.channel_tool(SCHEMA)]}
    body = js.read_reply(_body({"content": None, "tool_calls": [_call(total=4)]}), payload, None)
    first = body["choices"][0]
    assert json.loads(first["message"]["content"]) == {"total": 4}
    assert first["message"]["tool_calls"] is None and first["finish_reason"] == "stop"


def test_a_non_object_schema_is_carried_in_value_and_unwrapped():
    schema = {"type": "array", "items": {"type": "string"}}
    tool = js.channel_tool(schema)
    assert tool["function"]["parameters"]["required"] == ["value"]
    call = {"function": {"name": js.CHANNEL_TOOL, "arguments": {"value": ["a", "b"]}}}
    body = js.read_reply(_body({"tool_calls": [call]}), {"tools": [tool]}, None)
    assert json.loads(body["choices"][0]["message"]["content"]) == ["a", "b"]


def test_an_object_schema_with_a_value_field_is_not_unwrapped():
    schema = {"type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]}
    call = {"function": {"name": js.CHANNEL_TOOL, "arguments": '{"value": 3}'}}
    body = js.read_reply(_body({"tool_calls": [call]}), {"tools": [js.channel_tool(schema)]}, None)
    assert json.loads(body["choices"][0]["message"]["content"]) == {"value": 3}


def test_a_text_answer_on_the_channel_is_left_as_text():
    payload = {"tools": [js.channel_tool(SCHEMA)]}
    body = js.read_reply(_body({"content": '{"total": 1}'}, "stop"), payload, None)
    assert body["choices"][0]["message"]["content"] == '{"total": 1}'


@pytest.mark.parametrize("body", [None, [], {"choices": "x"}, {"choices": []}, {"choices": [3]},
                                  {"choices": [{"message": "x"}]}, {"choices": [{"message": {"tool_calls": "x"}}]}])
def test_replies_of_the_wrong_shape_pass_through_untouched(body):
    assert js.read_reply(body, {"tools": [js.channel_tool(SCHEMA)]}, profile("generic")) == body


def test_a_budget_spent_on_a_runtime_that_says_stop_is_marked_cut():
    old = profile("ollama").for_version("0.30.0")
    new = profile("ollama").for_version("0.40.19")
    spent = {"choices": [{"message": {"content": "{"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 8}}
    assert js.read_reply(spent, {"max_tokens": 8}, old)["choices"][0]["finish_reason"] == "length"
    assert js.read_reply(spent, {"max_tokens": 9}, old)["choices"][0]["finish_reason"] == "stop"
    assert js.read_reply(spent, {}, old)["choices"][0]["finish_reason"] == "stop"
    assert js.read_reply(spent, {"max_tokens": 8}, new)["choices"][0]["finish_reason"] == "stop"


# -- end to end, against a stand-in Ollama -----------------------------------


def test_a_refused_schema_is_asked_for_through_the_tool_channel(ollama):
    ollama.fail(400, REFUSED)
    ollama.reply(None, tool_calls=[_call(total=7)], finish_reason="tool_calls")
    client = Oragon(base_url=ollama.root)
    assert client.chat.generate(messages=[user("total?")], response_schema=SCHEMA) == {"total": 7}
    second = ollama.requests[1]["body"]
    assert second["tools"][0]["function"]["name"] == js.CHANNEL_TOOL
    assert "tool_choice" not in second  # Ollama ignores it
    assert "response_format" not in second

    # The step is remembered: the next call goes straight to the channel.
    ollama.reply(None, tool_calls=[_call(total=8)], finish_reason="tool_calls")
    assert client.chat.generate(messages=[user("again?")], response_schema=SCHEMA) == {"total": 8}
    assert ollama.requests[2]["body"]["tools"][0]["function"]["name"] == js.CHANNEL_TOOL
    assert len(ollama.requests) == 3


def test_a_wrong_document_on_the_channel_gets_one_corrective_round(ollama):
    ollama.fail(400, REFUSED)
    ollama.reply(None, tool_calls=[_call(amount=7)], finish_reason="tool_calls")
    ollama.reply(None, tool_calls=[_call(total=7)], finish_reason="tool_calls")
    data = Oragon(base_url=ollama.root).chat.generate(messages=[user("total?")], response_schema=SCHEMA)
    assert data == {"total": 7}
    retry = ollama.requests[2]["body"]
    assert retry["tools"][0]["function"]["name"] == js.CHANNEL_TOOL
    assert "did not match" in retry["messages"][-1]["content"]


def test_a_refused_channel_steps_down_to_json_mode(ollama):
    ollama.fail(400, REFUSED)
    ollama.fail(400, {"error": "registry/tiny-model does not support tools"})
    ollama.reply('{"total": 2}')
    assert Oragon(base_url=ollama.root).chat.generate(messages=[user("x")], response_schema=SCHEMA) == {"total": 2}
    assert ollama.requests[2]["body"]["response_format"] == {"type": "json_object"}
    assert "tools" not in ollama.requests[2]["body"]


def test_a_cut_answer_on_the_channel_is_reported_not_retried(ollama):
    ollama.fail(400, REFUSED)
    ollama.reply(None, tool_calls=[_call(total=7)], finish_reason="length")
    with pytest.raises(TruncatedError):
        Oragon(base_url=ollama.root).chat.generate(messages=[user("x")], response_schema=SCHEMA)
    assert len(ollama.requests) == 2


def test_the_callers_tools_keep_the_channel_out(ollama):
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}]
    ollama.fail(400, REFUSED)
    ollama.reply('{"total": 3}')
    data = Oragon(base_url=ollama.root).chat.generate(messages=[user("x")], response_schema=SCHEMA, tools=tools)
    assert data == {"total": 3}
    second = ollama.requests[1]["body"]
    assert [t["function"]["name"] for t in second["tools"]] == ["lookup"]
    assert second["response_format"] == {"type": "json_object"}


def test_a_model_without_tools_never_gets_the_channel():
    fake = FakeServer(flavor="ollama", capabilities=["completion"],
                      loaded=[{"name": "tiny-model", "context_length": 8192}])
    try:
        fake.fail(400, REFUSED)
        fake.reply('{"total": 1}')
        assert Oragon(base_url=fake.root).chat.generate(messages=[user("x")], response_schema=SCHEMA) == {"total": 1}
        assert fake.requests[1]["body"]["response_format"] == {"type": "json_object"}
    finally:
        fake.close()


def test_streaming_json_never_uses_the_channel(ollama):
    client = Oragon(base_url=ollama.root)
    client.chat._json_mode = "tools"
    ollama.stream([{"content": '{"total": 5}'}, {"finish_reason": "stop"}])
    items = list(client.chat.generate(messages=[user("x")], response_schema=SCHEMA, stream=True))
    assert items[-1] == {"total": 5}
    assert "tools" not in ollama.requests[0]["body"]
