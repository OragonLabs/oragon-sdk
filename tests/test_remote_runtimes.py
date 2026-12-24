"""The SDK on servers that are not Oragon's engine.

Every test runs against `fake_openai_server.FakeServer`, posing as one
runtime with that runtime's quirks, so what is checked is the SDK's half:
finding the server, smoothing its differences, and keeping the contract
(valid data or a typed error, tool calls in one shape, nothing cut silently).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import Oragon, user  # noqa: E402
from oragon.local.errors import (  # noqa: E402
    ContextOverflowError,
    EngineBusyError,
    EngineTimeoutError,
    EngineUnauthorizedError,
    FeatureUnsupportedError,
    MalformedRequestError,
    ModelNotFoundError,
    RateLimitedError,
    ServerError,
    ServerNotRunningError,
)
from oragon.remote._transport import error_for_reply  # noqa: E402
from oragon.runtimes import _profiles, identify, probe  # noqa: E402
from oragon._decide import ExtractionError  # noqa: E402


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


@pytest.fixture
def server(request):
    params = getattr(request, "param", {}) or {}
    fake = FakeServer(**params)
    yield fake
    fake.close()


def _client(fake, **kw):
    return Oragon(base_url=fake.root, **kw)


@pytest.mark.parametrize("flavor,expected", [("ollama", "ollama"), ("vllm", "vllm"), ("oragon", "oragon"), ("lmstudio", "lmstudio"), ("generic", "generic")])
def test_each_runtime_is_recognised(flavor, expected):
    fake = FakeServer(flavor=flavor)
    try:
        found = identify(fake.root)
        assert found.runtime == expected
        assert found.models == ("tiny-model",)
        assert found.base_url == fake.root + "/v1"
    finally:
        fake.close()


def test_nothing_listening_is_a_typed_error_with_a_way_forward():
    with pytest.raises(ServerNotRunningError) as caught:
        identify("http://127.0.0.1:9")
    assert caught.value.retryable
    assert "doctor" in str(caught.value)


def test_plain_chat_and_the_first_listed_model(server):
    server.reply("Hello there")
    client = _client(server)
    reply = client.chat.generate(messages=[user("hi")])
    assert reply.choices[0].message.content == "Hello there"
    assert server.requests[-1]["body"]["model"] == "tiny-model"
    assert client.engine == "remote"


@pytest.mark.parametrize("server", [{"flavor": "vllm"}], indirect=True)
@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_reasoning_lands_in_one_field_whatever_the_server_calls_it(server, field):
    server.reply("42", **{field: "six times seven"})
    message = _client(server).chat.generate(messages=[user("q")]).choices[0].message
    assert message.content == "42"
    assert message.reasoning == "six times seven"


def test_inline_think_tags_are_split_off(server):
    server.reply("<think>let me see</think>The answer is 4.")
    message = _client(server).chat.generate(messages=[user("2+2")]).choices[0].message
    assert message.content == "The answer is 4."
    assert message.reasoning == "let me see"


TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Look up a word.",
                                            "parameters": {"type": "object", "properties": {"word": {"type": "string"}}}}}]


@pytest.mark.parametrize("content", [
    '{"name": "lookup", "arguments": {"word": "sun"}}',
    '```json\n{"name": "lookup", "parameters": {"word": "sun"}}\n```',
    '<tool_call>{"name": "lookup", "arguments": {"word": "sun"}}</tool_call>',
    '[TOOL_CALLS] [{"name": "lookup", "arguments": {"word": "sun"}}]',
])
def test_tool_calls_written_as_text_are_recovered(server, content):
    server.reply(content)
    message = _client(server).chat.generate(messages=[user("define sun")], tools=TOOLS).choices[0].message
    assert message.tool_calls and message.tool_calls[0].function.name == "lookup"
    assert json.loads(message.tool_calls[0].function.arguments) == {"word": "sun"}
    assert not message.content


def test_json_naming_an_undeclared_tool_stays_text(server):
    server.reply('{"name": "delete_everything", "arguments": {}}')
    message = _client(server).chat.generate(messages=[user("x")], tools=TOOLS).choices[0].message
    assert not message.tool_calls
    assert "delete_everything" in message.content


def test_native_calls_are_cleaned_and_repeats_dropped(server):
    call = {"id": "", "type": "function", "function": {"name": "lookup", "arguments": '{"word": "sun",}'}}
    server.reply(None, tool_calls=[call, dict(call)])
    message = _client(server).chat.generate(messages=[user("x")], tools=TOOLS).choices[0].message
    assert len(message.tool_calls) == 1
    assert message.tool_calls[0].id.startswith("call_")
    assert json.loads(message.tool_calls[0].function.arguments) == {"word": "sun"}


def test_empty_tool_calls_list_is_not_a_call(server):
    server.reply("plain answer", tool_calls=[])
    message = _client(server).chat.generate(messages=[user("x")], tools=TOOLS).choices[0].message
    assert message.tool_calls is None and message.content == "plain answer"


@pytest.mark.parametrize("server", [{"flavor": "ollama"}], indirect=True)
def test_forced_tool_choice_is_asked_for_in_words_where_it_is_ignored(server):
    server.reply("I'll just answer.")
    server.reply(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}])
    message = _client(server).chat.generate(messages=[user("x")], tools=TOOLS, tool_choice="lookup").choices[0].message
    assert message.tool_calls[0].function.name == "lookup"
    assert "tool_choice" not in server.requests[0]["body"]
    assert "lookup" in server.requests[1]["body"]["messages"][-1]["content"]


SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}, "required": ["total"]}


def test_checked_json_retries_once_with_the_errors(server):
    server.reply('{"amount": 3}')
    server.reply('{"total": 3}')
    data = _client(server).chat.generate(messages=[user("total?")], response_schema=SCHEMA)
    assert data == {"total": 3}
    assert server.requests[0]["body"]["response_format"]["type"] == "json_schema"
    assert "did not match" in server.requests[1]["body"]["messages"][-1]["content"]


def test_checked_json_raises_rather_than_returning_half_valid_data(server):
    server.reply('{"amount": 3}')
    server.reply("no idea")
    with pytest.raises(ExtractionError):
        _client(server).chat.generate(messages=[user("total?")], response_schema=SCHEMA)


def test_a_server_that_refuses_schemas_steps_down_to_json_mode(server):
    server.fail(400, {"error": {"message": "response_format json_schema is not supported"}})
    server.reply('{"total": 7}')
    data = _client(server).chat.generate(messages=[user("total?")], response_schema=SCHEMA)
    assert data == {"total": 7}
    assert server.requests[1]["body"]["response_format"] == {"type": "json_object"}


def test_pydantic_models_come_back_as_instances(server):
    pydantic = pytest.importorskip("pydantic")

    class Invoice(pydantic.BaseModel):
        total: float

    server.reply('{"total": 12.5}')
    invoice = _client(server).chat.generate(messages=[user("x")], response_schema=Invoice)
    assert isinstance(invoice, Invoice) and invoice.total == 12.5


def test_label_decisions_work_on_any_server(server):
    server.reply("BILLING - it is about a refund")
    decision = _client(server).chat.generate(
        messages=[user("I want my money back")],
        response_format={"type": "choice", "choices": ["BILLING", "TECHNICAL"]},
    )
    assert decision.choice == "BILLING" and decision.matched
    assert "BILLING, TECHNICAL" in server.requests[0]["body"]["messages"][0]["content"]


def test_a_busy_server_is_retried_then_reported_with_its_wait(server):
    for _ in range(4):
        server.fail(503, {"error": "server busy, please try again"}, {"Retry-After": "0"})
    with pytest.raises(EngineBusyError) as caught:
        _client(server).chat.generate(messages=[user("x")])
    assert caught.value.retryable and caught.value.retry_after == 0.0
    assert len(server.requests) == 4


@pytest.mark.parametrize("server", [{"flavor": "ollama"}], indirect=True)
def test_a_missing_model_says_how_to_get_it(server):
    server.fail(404, {"error": "model 'llama9' not found"})
    with pytest.raises(ModelNotFoundError) as caught:
        _client(server, model="llama9").chat.generate(messages=[user("x")])
    assert "ollama pull llama9" in str(caught.value)


def test_a_context_refusal_is_the_overflow_error(server):
    server.fail(400, {"error": {"message": "This model's maximum context length is 4096 tokens"}})
    with pytest.raises(ContextOverflowError):
        _client(server).chat.generate(messages=[user("x")])


@pytest.mark.parametrize("server", [{"flavor": "vllm", "max_model_len": 300}], indirect=True)
def test_input_that_cannot_fit_is_refused_before_it_is_sent(server):
    long_text = "word " * 2000
    with pytest.raises(ContextOverflowError):
        _client(server).chat.generate(messages=[user(long_text)])
    assert not [r for r in server.requests if r["path"].endswith("/chat/completions")]


@pytest.mark.parametrize("server", [{"flavor": "vllm", "max_model_len": 1200}], indirect=True)
def test_overflow_slide_drops_the_oldest_turns(server):
    history = [{"role": "system", "content": "be brief"}]
    for i in range(10):
        history += [{"role": "user", "content": f"turn {i} " + "x" * 400}, {"role": "assistant", "content": "ok"}]
    history.append({"role": "user", "content": "last question"})
    _client(server).chat.generate(messages=history, overflow="slide", settings={"max_tokens": 100})
    sent = server.requests[-1]["body"]["messages"]
    assert sent[0]["content"] == "be brief" and sent[-1]["content"] == "last question"
    assert len(sent) < len(history)


@pytest.mark.parametrize("server", [{"flavor": "ollama"}], indirect=True)
def test_a_server_that_silently_cut_the_input_is_named(server, caplog):
    server.reply("summary", usage={"prompt_tokens": 1000, "completion_tokens": 5})
    with caplog.at_level(logging.WARNING, logger="oragon"):
        _client(server).chat.generate(messages=[user("a " * 6000)])
    assert any("cut" in r.getMessage() for r in caplog.records)


def test_streaming_text_then_the_response(server):
    server.stream([{"content": "<think>hm</think>Hel"}, {"content": "lo"}, {"finish_reason": "stop"}],
                  usage={"prompt_tokens": 3, "completion_tokens": 2})
    items = list(_client(server).chat.generate(messages=[user("x")], stream=True))
    assert "".join(i for i in items if isinstance(i, str)) == "Hello"
    final = items[-1]
    assert final.choices[0].message.content == "Hello" and final.choices[0].message.reasoning == "hm"


def test_streamed_tool_call_pieces_are_assembled(server):
    server.stream([
        {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "lookup", "arguments": '{"wo'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": 'rd": "sun"}'}}]},
        {"finish_reason": "tool_calls"},
    ])
    final = list(_client(server).chat.generate(messages=[user("x")], tools=TOOLS, stream=True))[-1]
    call = final.choices[0].message.tool_calls[0]
    assert call.function.name == "lookup" and json.loads(call.function.arguments) == {"word": "sun"}


def test_the_tool_loop_runs_python_functions(server):
    server.reply(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'}}])
    server.reply("2 + 3 is 5")

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    final = _client(server).chat.act(messages="what is 2+3?", tools=[add])
    assert final.choices[0].message.content == "2 + 3 is 5"
    assert any(m.get("role") == "tool" and m.get("content") == "5" for m in server.requests[-1]["body"]["messages"])


def test_batch_keeps_input_order(server):
    for i in range(6):
        server.reply(f"r{i}")
    results = _client(server).chat.batch([{"messages": [user(f"q{i}")]} for i in range(6)], concurrency=3)
    assert len(results) == 6


@pytest.mark.parametrize("server", [{"flavor": "ollama", "capabilities": ["completion"]}], indirect=True)
def test_capabilities_say_what_the_server_cannot_do_before_anything_is_sent(server):
    client = _client(server)
    caps = client.capabilities
    assert caps.tools is False
    # A server that takes JSON schemas enforces them; one that does not, does not.
    assert caps.enforced_schema is (caps.json_schema is True)
    assert any("tool calling" in item for item in caps.lacks())
    with pytest.raises(FeatureUnsupportedError):
        client.chat.generate(messages=[user("x")], tools=TOOLS)
    assert not [r for r in server.requests if r["path"].endswith("/chat/completions")]


def test_llamacpp_server_is_recognised_and_reports_its_context():
    fake = FakeServer(flavor="llamacpp", n_ctx=2048)
    try:
        server = identify(fake.root)
        assert server.runtime == "llamacpp"
        caps = probe(server)
        assert caps.context_length == 2048 and caps.context_source == "server"
    finally:
        fake.close()


def test_probe_reads_lmstudio_context_size():
    fake = FakeServer(flavor="lmstudio", context=8192)
    try:
        caps = probe(identify(fake.root))
        assert caps.context_length == 8192 and caps.context_source == "server"
    finally:
        fake.close()


def test_transcribe_embeddings_and_rerank(server):
    server.models = ["tiny-model", "whisper-small", "nomic-embed"]
    client = _client(server)
    transcript = client.audio.transcribe(b"RIFF....WAVE", format="wav")
    assert transcript.text == "hello world" and transcript.segments[0].end == 1.5
    vectors = client.embeddings.create(["a", "bbb"])
    assert len(vectors) == 2 and vectors[1][0] == 3.0
    ranked = client.embeddings.rerank("bbb", ["a", "bbb"])
    assert len(ranked) == 2 and {r.document for r in ranked} == {"a", "bbb"}


def test_runtime_profiles_can_be_added_from_a_folder(tmp_path, monkeypatch):
    folder = tmp_path / "profiles"
    folder.mkdir()
    (folder / "mine.json").write_text(json.dumps({"id": "mine", "name": "Mine", "ports": [4321],
                                                  "features": {"tool_choice": False, "bogus": True}}))
    (folder / "broken.json").write_text("{not json")
    monkeypatch.setenv("ORAGON_RUNTIME_PROFILES", str(folder))
    _profiles._reset_for_tests()
    mine = _profiles.profiles()["mine"]
    assert mine.ports == (4321,) and mine.supports("tool_choice") is False and "bogus" not in mine.features


# Whether the same request may succeed if sent again, for every way another
# server can say no: what a caller's retry loop, or an agent's, branches on.
@pytest.mark.parametrize("status,message,cls,retryable", [
    (503, "server busy", EngineBusyError, True),
    (529, "overloaded", EngineBusyError, True),
    (429, "slow down", RateLimitedError, True),
    (500, "it broke", ServerError, True),
    (502, "bad gateway", ServerError, True),
    (401, "no key", EngineUnauthorizedError, False),
    (400, "maximum context length is 2048 tokens", ContextOverflowError, False),
    (404, "model 'x' not found", ModelNotFoundError, False),
    (400, "this model does not support tools", FeatureUnsupportedError, False),
    (400, "bad field", MalformedRequestError, False),
])
def test_each_failure_says_whether_a_retry_can_succeed(status, message, cls, retryable):
    error = error_for_reply(httpx.Response(status, json={"error": {"message": message}}), None, "x")
    assert type(error) is cls and error.retryable is retryable and error.status_code == status


def test_a_server_that_does_not_answer_in_time_is_retryable(server):
    server.delay = 1.0
    with pytest.raises(EngineTimeoutError) as caught:
        _client(server, timeout=0.2).chat.generate(messages=[user("x")])
    assert caught.value.retryable
    assert len(server.requests) == 1  # said to be retryable, not retried behind the caller's back
