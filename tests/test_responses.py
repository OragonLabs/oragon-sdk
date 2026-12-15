"""The Responses API on any server: passed through where the server serves
it, translated to chat completions where it does not."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import Oragon  # noqa: E402
from oragon.local.errors import FeatureUnsupportedError  # noqa: E402
from oragon.remote.responses import RemoteResponsesClient  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def server(request):
    fake = FakeServer(**(getattr(request, "param", None) or {}))
    yield fake
    fake.close()


def _responses(fake):
    client = Oragon(base_url=fake.root)
    return RemoteResponsesClient(client._transport, client.chat)


def _last(fake, suffix):
    return [r for r in fake.requests if r["path"].endswith(suffix)][-1]["body"]


WEATHER = {
    "type": "function", "name": "get_weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


def test_text_in_text_out_through_chat(server):
    server.reply("Paris")
    response = _responses(server).create(input="Capital of France?", instructions="One word.")
    assert response["object"] == "response" and response["status"] == "completed"
    assert response["output_text"] == "Paris"
    (item,) = response["output"]
    assert item["type"] == "message" and item["role"] == "assistant"
    assert item["content"][0] == {"type": "output_text", "text": "Paris", "annotations": []}
    assert response["usage"]["input_tokens"] == 5
    sent = _last(server, "/chat/completions")["messages"]
    assert sent[0] == {"role": "system", "content": "One word."}
    assert sent[1] == {"role": "user", "content": "Capital of France?"}


def test_function_tools_and_calls_translate_both_ways(server):
    server.reply(None, tool_calls=[{"id": "call_1", "type": "function",
                                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Lagos\"}"}}])
    response = _responses(server).create(input="Weather in Lagos?", tools=[WEATHER], tool_choice="auto")
    tools = _last(server, "/chat/completions")["tools"]
    assert tools[0]["function"]["name"] == "get_weather"
    assert tools[0]["function"]["parameters"]["required"] == ["city"]
    calls = [item for item in response["output"] if item["type"] == "function_call"]
    assert len(calls) == 1
    assert calls[0]["call_id"] == "call_1" and calls[0]["name"] == "get_weather"
    assert json.loads(calls[0]["arguments"]) == {"city": "Lagos"}
    assert response["output_text"] == ""


def test_tool_results_go_back_as_tool_messages(server):
    server.reply("It is 31 degrees in Lagos.")
    response = _responses(server).create(
        input=[
            {"role": "user", "content": [{"type": "input_text", "text": "Weather in Lagos?"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\": \"Lagos\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "{\"temp\": 31}"},
        ],
        tools=[WEATHER],
    )
    assert response["output_text"] == "It is 31 degrees in Lagos."
    sent = _last(server, "/chat/completions")["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"][0]["id"] == "call_1"
    assert sent[2] == {"role": "tool", "content": "{\"temp\": 31}", "tool_call_id": "call_1"}


def test_structured_output_comes_back_as_json_text(server):
    server.reply("{\"city\": \"Abuja\"}")
    response = _responses(server).create(
        input="Capital of Nigeria as JSON",
        text={"format": {"type": "json_schema", "name": "c", "schema": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    )
    assert json.loads(response["output_text"]) == {"city": "Abuja"}


def test_a_cut_answer_is_incomplete(server):
    server.reply("Once upon a", finish_reason="length")
    response = _responses(server).create(input="Tell a story", max_output_tokens=3)
    assert response["status"] == "incomplete"
    assert response["incomplete_details"] == {"reason": "max_output_tokens"}
    assert _last(server, "/chat/completions")["max_tokens"] == 3


def test_what_chat_cannot_carry_is_refused_clearly(server):
    client = _responses(server)
    with pytest.raises(FeatureUnsupportedError, match="previous_response_id"):
        client.create(input="hi", previous_response_id="resp_1")
    with pytest.raises(FeatureUnsupportedError, match="web_search"):
        client.create(input="hi", tools=[{"type": "web_search"}])
    assert not [r for r in server.requests if r["path"].endswith("/chat/completions")]


@pytest.mark.parametrize("server", [{"flavor": "ollama"}], indirect=True)
def test_a_server_with_the_responses_api_gets_the_request_as_is(server):
    server.fail(200, {
        "id": "resp_9", "object": "response", "status": "completed", "model": "tiny-model",
        "output": [{"type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello", "annotations": []}]}],
    })
    response = _responses(server).create(input="hi", instructions="Be kind.", tools=[WEATHER])
    sent = _last(server, "/responses")
    assert sent == {"model": "tiny-model", "input": "hi", "instructions": "Be kind.", "tools": [WEATHER]}
    assert response["id"] == "resp_9" and response["output_text"] == "Hello"
    assert not [r for r in server.requests if r["path"].endswith("/chat/completions")]


@pytest.mark.parametrize("server", [{"flavor": "ollama"}], indirect=True)
def test_a_missing_responses_route_falls_back_to_chat(server):
    server.fail(404, {"error": "not found"})
    server.reply("Hi there")
    response = _responses(server).create(input="hi")
    assert response["output_text"] == "Hi there"
    assert [r["path"] for r in server.requests if r["path"].startswith("/v1/")][-2:] == ["/v1/responses", "/v1/chat/completions"]
