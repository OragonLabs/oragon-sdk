"""The SDK on the Anthropic Messages API, through the same chat contract.

Every test runs against `fake_anthropic_server.FakeAnthropic`, never the
real API. A profile folder points the shipped `anthropic` profile at the
stand-in's address, so what is tested is the shipped profile plus the
translation: requests in the Messages API's shape, replies in the SDK's.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_anthropic_server import FakeAnthropic  # noqa: E402

from oragon import Oragon, _proxy, user  # noqa: E402
from oragon.local.errors import (  # noqa: E402
    ContextOverflowError,
    EngineBusyError,
    EngineUnauthorizedError,
    MalformedRequestError,
    ModelNotFoundError,
    RateLimitedError,
)
from oragon.remote import _anthropic  # noqa: E402
from oragon.runtimes import _profiles, identify  # noqa: E402

SHIPPED = Path(_profiles.__file__).parent / "profiles" / "anthropic.json"
TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "Look a word up.",
    "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
}}]


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def api(tmp_path, monkeypatch):
    fake = FakeAnthropic()
    folder = tmp_path / "profiles"
    folder.mkdir()
    shipped = json.loads(SHIPPED.read_text())
    (folder / "anthropic.json").write_text(json.dumps({**shipped, "hosts": ["127.0.0.1"]}))
    monkeypatch.setenv("ORAGON_RUNTIME_PROFILES", str(folder))
    _profiles._reset_for_tests()
    yield fake
    fake.close()


def _client(fake, **kw):
    client = Oragon(base_url=fake.root, api_key=fake.key, **kw)
    client._transport._retries = 0
    return client


def test_the_shipped_profile_says_anthropic():
    profile = _profiles.profile("anthropic")
    assert profile.api_style == "anthropic" and "api.anthropic.com" in profile.hosts
    assert _profiles.profile("ollama").api_style == "openai"


def test_api_style_is_read_defensively(tmp_path, monkeypatch):
    (tmp_path / "odd.json").write_text(json.dumps({"id": "odd", "api_style": 7}))
    (tmp_path / "odd2.json").write_text(json.dumps({"id": "odd2", "api_style": "telepathy"}))
    monkeypatch.setenv("ORAGON_RUNTIME_PROFILES", str(tmp_path))
    _profiles._reset_for_tests()
    assert _profiles.profile("odd").api_style == "openai"
    assert _profiles.profile("odd2").api_style == "openai"


def test_found_by_address_with_its_models_listed_by_key(api):
    server = identify(api.root, api_key=api.key)
    assert server.runtime == "anthropic" and server.models == ("test-model-a",)


def test_plain_chat_in_the_messages_shape(api):
    api.text("Hello there", usage={"input_tokens": 9, "output_tokens": 2, "cache_read_input_tokens": 4})
    reply = _client(api, model="test-model-b").chat.generate(
        messages=[{"role": "system", "content": "Be brief."}, user("hi")],
    )
    message = reply.choices[0].message
    assert message.content == "Hello there" and reply.choices[0].finish_reason == "stop"
    assert reply.usage["prompt_tokens"] == 13 and reply.usage["completion_tokens"] == 2
    sent = api.requests[-1]
    assert sent["body"]["model"] == "test-model-b"
    assert sent["body"]["system"] == "Be brief."
    assert sent["body"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert sent["body"]["max_tokens"] == _anthropic.DEFAULT_MAX_TOKENS
    assert sent["headers"]["x-api-key"] == api.key and sent["headers"]["anthropic-version"] == "2023-06-01"
    assert "authorization" not in sent["headers"]


def test_the_callers_budget_and_stop_words_are_sent(api):
    api.text("ok")
    _client(api).chat.generate(messages=[user("hi")], settings={"max_tokens": 77, "stop": ["END"], "temperature": 0.2})
    body = api.requests[-1]["body"]
    assert body["max_tokens"] == 77 and body["stop_sequences"] == ["END"] and body["temperature"] == 0.2
    assert body["model"] == "test-model-a"  # the first the API lists


def test_thinking_blocks_become_the_reasoning(api):
    api.reply([{"type": "thinking", "thinking": "two and two", "signature": "s"}, {"type": "text", "text": "4"}])
    message = _client(api).chat.generate(messages=[user("2+2?")]).choices[0].message
    assert message.content == "4" and message.reasoning == "two and two"


def test_tools_go_out_and_tool_use_comes_back_as_calls(api):
    api.reply([{"type": "text", "text": "Looking."},
               {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"word": "sun"}}], stop_reason="tool_use")
    reply = _client(api).chat.generate(messages=[user("define sun")], tools=TOOLS)
    sent = api.requests[-1]["body"]
    assert sent["tools"] == [{"name": "lookup", "input_schema": TOOLS[0]["function"]["parameters"],
                              "description": "Look a word up."}]
    assert "tool_choice" not in sent
    call = reply.choices[0].message.tool_calls[0]
    assert call.id == "toolu_1" and call.function.name == "lookup"
    assert json.loads(call.function.arguments) == {"word": "sun"}
    assert reply.choices[0].finish_reason == "tool_calls"


def test_a_tool_round_trip_becomes_tool_use_and_tool_result_blocks(api):
    api.text("The sun is a star.")
    history = [
        user("define sun"),
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "toolu_1", "type": "function", "function": {"name": "lookup", "arguments": '{"word": "sun"}'}},
            {"id": "toolu_2", "type": "function", "function": {"name": "lookup", "arguments": '{"word": "star"}'}},
        ]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "a star"},
        {"role": "tool", "tool_call_id": "toolu_2", "content": "a ball of gas"},
    ]
    _client(api).chat.generate(messages=history, tools=TOOLS)
    messages = api.requests[-1]["body"]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"word": "sun"}},
        {"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {"word": "star"}},
    ]
    assert messages[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "a star"},
        {"type": "tool_result", "tool_use_id": "toolu_2", "content": "a ball of gas"},
    ]


def test_tool_choice_translation():
    base = {"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": TOOLS}
    assert _anthropic.to_request({**base, "tool_choice": "required"})["tool_choice"] == {"type": "any"}
    assert _anthropic.to_request({**base, "tool_choice": "none"})["tool_choice"] == {"type": "none"}
    named = {"type": "function", "function": {"name": "lookup"}}
    assert _anthropic.to_request({**base, "tool_choice": named})["tool_choice"] == {"type": "tool", "name": "lookup"}
    assert "tool_choice" not in _anthropic.to_request({**base, "tool_choice": "auto"})


def test_a_forced_tool_is_asked_for_in_words_and_checked(api):
    api.text("I would rather not.")
    api.reply([{"type": "tool_use", "id": "toolu_9", "name": "lookup", "input": {"word": "sun"}}], stop_reason="tool_use")
    reply = _client(api).chat.generate(messages=[user("x")], tools=TOOLS, tool_choice="lookup")
    assert "tool_choice" not in api.requests[0]["body"]  # some models refuse a forced choice
    assert reply.choices[0].message.tool_calls[0].function.name == "lookup"


def test_images_as_data_or_address():
    system, messages = _anthropic.to_messages([{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]}])
    blocks = messages[0]["content"]
    assert blocks[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    assert blocks[2] == {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    assert system == ""


def test_streaming_text_thinking_and_a_tool_call(api):
    api.stream([
        {"type": "message_start", "message": {"id": "msg_s", "model": "test-model-a", "usage": {"input_tokens": 11, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "x"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "ping"},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hel"}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "lo"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_3", "name": "lookup", "input": {}}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"wo'}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": 'rd": "sun"}'}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 6}},
        {"type": "message_stop"},
    ])
    items = list(_client(api).chat.generate(messages=[user("x")], tools=TOOLS, stream=True))
    assert "".join(i for i in items if isinstance(i, str)) == "Hello"
    final = items[-1]
    message = final.choices[0].message
    assert message.reasoning == "hm" and message.content == "Hello"
    assert json.loads(message.tool_calls[0].function.arguments) == {"word": "sun"}
    assert message.tool_calls[0].id == "toolu_3"
    assert final.choices[0].finish_reason == "tool_calls"
    assert final.usage["prompt_tokens"] == 11 and final.usage["completion_tokens"] == 6
    assert api.requests[-1]["body"]["stream"] is True


def test_stop_reasons_map_to_finish_reasons():
    assert _anthropic.finish_reason("end_turn") == "stop"
    assert _anthropic.finish_reason("max_tokens") == "length"
    assert _anthropic.finish_reason("tool_use") == "tool_calls"
    assert _anthropic.finish_reason("refusal") == "content_filter"
    assert _anthropic.finish_reason(None) is None


@pytest.mark.parametrize("status,kind,message,error", [
    (529, "overloaded_error", "Overloaded", EngineBusyError),
    (429, "rate_limit_error", "slow down", RateLimitedError),
    (401, "authentication_error", "invalid x-api-key", EngineUnauthorizedError),
    (404, "not_found_error", "model: nope", ModelNotFoundError),
    (400, "invalid_request_error", "prompt is too long: 300000 tokens > 200000 maximum", ContextOverflowError),
    (400, "invalid_request_error", "messages: roles must alternate", MalformedRequestError),
])
def test_errors_are_the_sdks_typed_errors(api, status, kind, message, error):
    api.fail(status, kind, message, headers={"retry-after": "3"} if status in (429, 529) else None)
    with pytest.raises(error) as caught:
        _client(api).chat.generate(messages=[user("x")])
    if status in (429, 529):
        assert caught.value.retryable and caught.value.retry_after == 3.0


def test_the_proxy_serves_the_messages_api_as_openai(api):
    httpd = _proxy.make_server(api.root, host="127.0.0.1", port=0, api_key=api.key)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    try:
        api.reply([{"type": "thinking", "thinking": "hm", "signature": "s"},
                   {"type": "tool_use", "id": "toolu_5", "name": "lookup", "input": {"word": "sun"}}], stop_reason="tool_use")
        body = httpx.post(url + "/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "tools": TOOLS}).json()
        message = body["choices"][0]["message"]
        assert message["reasoning"] == message["reasoning_content"] == "hm"
        assert message["tool_calls"][0]["id"] == "toolu_5" and body["choices"][0]["finish_reason"] == "tool_calls"
        assert [m["id"] for m in httpx.get(url + "/models").json()["data"]] == ["test-model-a"]
        api.fail(529, "overloaded_error", "Overloaded")
        busy = httpx.post(url + "/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
        assert busy.status_code == 503 and busy.headers["retry-after"]
        assert httpx.post(url + "/embeddings", json={"input": ["a"]}).status_code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        httpd.state.client.close()
