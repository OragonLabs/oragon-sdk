"""`oragon proxy`: the SDK's clean-up served as an OpenAI-compatible API.

The proxy runs in this process on a free port, in front of
`fake_openai_server.FakeServer`; requests go to it over HTTP as a tool that
is not Python would send them. No model, no network beyond 127.0.0.1.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import _proxy  # noqa: E402
from oragon.runtimes import _profiles  # noqa: E402

TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "Look a word up.",
    "parameters": {"type": "object", "properties": {"word": {"type": "string"}}},
}}]
HI = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def _private_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    yield
    _profiles._reset_for_tests()


class Running:
    def __init__(self, fake: FakeServer, **kw):
        self.fake = fake
        self.httpd = _proxy.make_server(fake.root, host="127.0.0.1", port=0, **kw)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.http = httpx.Client(timeout=10.0)

    def post(self, path, body, **kw):
        return self.http.post(self.url + path, json=body, **kw)

    def chat(self, **body):
        return self.post("/chat/completions", {"messages": HI, **body})

    def stream(self, **body):
        chunks = []
        with self.http.stream("POST", self.url + "/chat/completions", json={"messages": HI, "stream": True, **body}) as reply:
            assert reply.status_code == 200, reply.read()
            assert reply.headers["content-type"].startswith("text/event-stream")
            chunks.extend(line[6:] for line in reply.iter_lines() if line.startswith("data: "))
        assert chunks[-1] == "[DONE]"
        return [json.loads(c) for c in chunks[:-1]]

    def close(self):
        self.http.close()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd.state.client.close()


@pytest.fixture
def proxy(request):
    params = dict(getattr(request, "param", {}) or {})
    proxy_kw = params.pop("proxy", {})
    fake = FakeServer(**params)
    running = Running(fake, **proxy_kw)
    yield running
    running.close()
    fake.close()


def _content(chunks):
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))


def _reasoning(chunks):
    return "".join(c["choices"][0]["delta"].get("reasoning") or "" for c in chunks if c.get("choices"))


def _tool_calls(chunks):
    return [call for c in chunks if c.get("choices") for call in c["choices"][0]["delta"].get("tool_calls") or []]


def _finish(chunks):
    return [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"]]


# -- models and plain chat ---------------------------------------------------


def test_models_are_the_upstreams(proxy):
    reply = proxy.http.get(proxy.url + "/models")
    assert reply.status_code == 200
    assert [m["id"] for m in reply.json()["data"]] == ["tiny-model"]


def test_plain_chat_names_the_first_model_and_keeps_the_upstream_fields(proxy):
    proxy.fake.reply("Hello there", reply_id="chatcmpl-up")
    body = proxy.chat(temperature=0.1).json()
    assert body["id"] == "chatcmpl-up" and body["usage"]["prompt_tokens"] == 5
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello there"}
    sent = proxy.fake.requests[-1]["body"]
    assert sent["model"] == "tiny-model" and sent["temperature"] == 0.1 and "stream" not in sent


def test_reasoning_is_in_one_field_under_both_names(proxy):
    proxy.fake.reply("4", reasoning_content="two and two")
    message = proxy.chat().json()["choices"][0]["message"]
    assert message["reasoning"] == message["reasoning_content"] == "two and two"
    proxy.fake.reply("<think>inline</think>5", thinking=None)
    message = proxy.chat().json()["choices"][0]["message"]
    assert message["content"] == "5" and message["reasoning"] == message["reasoning_content"] == "inline"
    assert "thinking" not in message


def test_a_tool_call_written_as_text_becomes_a_call(proxy):
    proxy.fake.reply('{"name": "lookup", "arguments": {"word": "sun"}}')
    choice = proxy.chat(tools=TOOLS).json()["choices"][0]
    call = choice["message"]["tool_calls"][0]
    assert call["function"] == {"name": "lookup", "arguments": '{"word":"sun"}'} and call["id"]
    assert choice["message"]["content"] is None and choice["finish_reason"] == "tool_calls"


def test_a_tagged_tool_call_becomes_a_call(proxy):
    proxy.fake.reply('Let me look.<tool_call>{"name": "lookup", "arguments": {"word": "moon"}}</tool_call>')
    message = proxy.chat(tools=TOOLS).json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "lookup"
    assert "<tool_call>" not in (message["content"] or "")


def test_empty_tool_calls_are_removed(proxy):
    proxy.fake.reply("plain", tool_calls=[])
    message = proxy.chat(tools=TOOLS).json()["choices"][0]["message"]
    assert "tool_calls" not in message and message["content"] == "plain"


# -- streaming -----------------------------------------------------------------


def test_streamed_reasoning_and_text(proxy):
    proxy.fake.stream([{"role": "assistant", "content": ""}, {"reasoning_content": "hm "}, {"content": "<think>more</think>Hel"},
                       {"content": "lo"}, {"finish_reason": "stop"}], usage={"prompt_tokens": 3, "completion_tokens": 2})
    chunks = proxy.stream(stream_options={"include_usage": True})
    assert _content(chunks) == "Hello"
    assert _reasoning(chunks) == "hm more"
    assert all(c["choices"][0]["delta"].get("reasoning") == c["choices"][0]["delta"].get("reasoning_content")
               for c in chunks if c.get("choices"))
    assert _finish(chunks) == ["stop"]
    assert chunks[-1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 2}


def test_usage_is_sent_only_when_asked(proxy):
    proxy.fake.stream([{"content": "x"}, {"finish_reason": "stop"}], usage={"prompt_tokens": 1, "completion_tokens": 1})
    assert all("usage" not in c for c in proxy.stream())


def test_streamed_tool_call_pieces_are_sent_whole(proxy):
    proxy.fake.stream([
        {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "lookup", "arguments": '{"wo'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": 'rd": "sun"}'}}]},
        {"finish_reason": "tool_calls"},
    ])
    chunks = proxy.stream(tools=TOOLS)
    calls = _tool_calls(chunks)
    assert len(calls) == 1
    assert calls[0]["id"] == "c1" and calls[0]["index"] == 0
    assert json.loads(calls[0]["function"]["arguments"]) == {"word": "sun"}
    assert _finish(chunks) == ["tool_calls"]


def test_a_streamed_call_written_as_text_becomes_a_call(proxy):
    proxy.fake.stream([{"content": '  {"name": "look'}, {"content": 'up", "arguments": {"word": "sun"}}'}, {"finish_reason": "stop"}])
    chunks = proxy.stream(tools=TOOLS)
    assert _content(chunks) == ""
    assert _tool_calls(chunks)[0]["function"]["name"] == "lookup"
    assert _finish(chunks) == ["tool_calls"]


def test_streamed_text_that_only_looks_like_json_still_arrives(proxy):
    proxy.fake.stream([{"content": "[1, 2"}, {"content": ", 3]"}, {"finish_reason": "stop"}])
    chunks = proxy.stream(tools=TOOLS)
    assert _content(chunks) == "[1, 2, 3]" and not _tool_calls(chunks)


# -- refusals and errors ---------------------------------------------------------


@pytest.mark.parametrize("proxy", [{"flavor": "vllm", "max_model_len": 300}], indirect=True)
def test_input_that_cannot_fit_is_refused_before_it_is_sent(proxy):
    reply = proxy.post("/chat/completions", {"messages": [{"role": "user", "content": "word " * 2000}]})
    assert reply.status_code == 400
    assert reply.json()["error"]["code"] == "context_length_exceeded"
    assert reply.json()["error"]["type"] == "invalid_request_error"
    assert not [r for r in proxy.fake.requests if r["path"].endswith("/chat/completions")]


@pytest.mark.parametrize("status,expected", [(503, 503), (429, 429)])
def test_a_busy_upstream_is_busy_with_retry_after(proxy, status, expected):
    proxy.fake.fail(status, {"error": {"message": "busy"}}, {"Retry-After": "2"})
    reply = proxy.chat()
    assert reply.status_code == expected and reply.headers["retry-after"] == "2"
    assert reply.json()["error"]["message"]


def test_a_busy_upstream_before_a_stream_is_a_plain_http_error(proxy):
    proxy.fake.fail(503, {"error": {"message": "busy"}})
    reply = proxy.chat(stream=True)
    assert reply.status_code == 503 and reply.headers["retry-after"] == "1"


def test_other_upstream_errors_are_in_openais_shape(proxy):
    proxy.fake.fail(404, {"error": {"message": "model 'nope' not found"}})
    reply = proxy.chat(model="nope")
    assert reply.status_code == 404
    error = reply.json()["error"]
    assert set(error) == {"message", "type", "param", "code"} and error["code"] == "model_not_found"
    proxy.fake.fail(500, {"error": {"message": "kaput"}})
    assert proxy.chat().status_code == 502


def test_a_request_that_is_not_json_is_refused(proxy):
    reply = proxy.http.post(proxy.url + "/chat/completions", content=b"{nope", headers={"Content-Type": "application/json"})
    assert reply.status_code == 400 and reply.json()["error"]["type"] == "invalid_request_error"
    assert proxy.post("/chat/completions", {"messages": []}).status_code == 400
    assert proxy.http.get(proxy.url + "/nowhere").status_code == 404


# -- pass-through routes -----------------------------------------------------------


def test_embeddings_pass_through(proxy):
    reply = proxy.post("/embeddings", {"model": "tiny-model", "input": ["ab", "abc"]})
    assert reply.status_code == 200
    assert [d["embedding"][0] for d in reply.json()["data"]] == [2.0, 3.0]


def test_transcriptions_pass_through(proxy):
    reply = proxy.http.post(proxy.url + "/audio/transcriptions", data={"model": "whisper"},
                            files={"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")})
    assert reply.status_code == 200 and reply.json()["text"].strip() == "hello world"
    assert proxy.fake.files and proxy.fake.files[-1]["headers"]["Content-Type"].startswith("multipart/form-data")


@pytest.mark.parametrize("proxy", [{"speech": True}], indirect=True)
def test_speech_passes_through_as_audio(proxy):
    reply = proxy.http.post(proxy.url + "/audio/speech",
                            json={"model": "kokoro", "input": "hello", "response_format": "wav"})
    assert reply.status_code == 200 and reply.content[:4] == b"RIFF"


# -- access and limits -------------------------------------------------------------


def test_another_address_needs_a_token():
    with pytest.raises(ValueError, match="auth-token"):
        _proxy.make_server("http://127.0.0.1:9", host="0.0.0.0", port=0)
    assert _proxy.is_loopback("127.0.0.1") and _proxy.is_loopback("::1") and _proxy.is_loopback("localhost")
    assert not _proxy.is_loopback("0.0.0.0") and not _proxy.is_loopback("192.168.1.4")


@pytest.mark.parametrize("headers", [
    {"Host": "rebind.attacker.test:11500"},  # a DNS-rebound page
    {"Origin": "http://evil.example"},  # a cross-site form post
    {"Origin": "null"},  # a sandboxed frame or a local file
    {"Sec-Fetch-Site": "cross-site"},
])
def test_without_a_token_web_pages_and_other_names_are_refused(proxy, headers):
    text = {"Content-Type": "text/plain;charset=UTF-8", **headers}
    assert proxy.http.get(proxy.url + "/models", headers=headers).status_code == 403
    for path, body in (("/chat/completions", b'{"messages":[{"role":"user","content":"hi"}]}'),
                       ("/embeddings", b'{"model":"tiny-model","input":"hi"}')):
        reply = proxy.http.post(proxy.url + path, content=body, headers=text)
        assert reply.status_code == 403 and reply.json()["error"]["code"] == "forbidden"
    assert not proxy.fake.requests, "nothing reaches the upstream"


@pytest.mark.parametrize("headers", [
    {"Host": "localhost:11500"}, {"Host": "[::1]:11500"}, {"Host": "127.0.0.1"},
    {"Origin": "http://localhost:3000", "Sec-Fetch-Site": "same-site"},
])
def test_without_a_token_this_machine_is_served(proxy, headers):
    assert proxy.http.get(proxy.url + "/models", headers=headers).status_code == 200


@pytest.mark.parametrize("proxy", [{"proxy": {"auth_token": "s3cret"}}], indirect=True)
def test_with_a_token_other_host_names_are_served(proxy):
    reply = proxy.http.get(proxy.url + "/models", headers={"Host": "proxy.internal:11500",
                                                           "Authorization": "Bearer s3cret"})
    assert reply.status_code == 200


@pytest.mark.parametrize("proxy", [{"proxy": {"auth_token": "s3cret"}}], indirect=True)
def test_a_token_is_checked_on_every_route(proxy):
    assert proxy.http.get(proxy.url + "/models").status_code == 401
    reply = proxy.post("/chat/completions", {"messages": HI}, headers={"Authorization": "Bearer wrong"})
    assert reply.status_code == 401 and reply.json()["error"]["code"] == "invalid_api_key"
    ok = proxy.post("/chat/completions", {"messages": HI}, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200


@pytest.mark.parametrize("proxy", [{"proxy": {"auth_token": "s3cret"}}], indirect=True)
def test_a_refusal_says_the_connection_closes(proxy):
    reply = proxy.post("/chat/completions", {"messages": HI}, headers={"Authorization": "Bearer wrong"})
    assert reply.status_code == 401 and reply.headers.get("connection", "").lower() == "close"


@pytest.mark.parametrize("proxy", [{"proxy": {"concurrency": 1}}], indirect=True)
def test_past_the_request_limit_the_answer_is_429_at_once(proxy):
    proxy.fake.delay = 1.0
    first = {}
    worker = threading.Thread(target=lambda: first.update(reply=proxy.chat()))
    worker.start()
    deadline = time.monotonic() + 5
    while not proxy.fake.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    started = time.monotonic()
    second = httpx.post(proxy.url + "/chat/completions", json={"messages": HI}, timeout=5)
    assert time.monotonic() - started < 0.5
    assert second.status_code == 429 and second.headers["retry-after"] == "1"
    assert second.json()["error"]["code"] == "proxy_busy"
    worker.join()
    assert first["reply"].status_code == 200
    proxy.fake.delay = 0.0
    assert proxy.chat().status_code == 200  # the slot came back


# -- the command -------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _args(upstream, **kw):
    values = {"upstream": upstream, "host": "127.0.0.1", "port": _free_port(), "model": None, "api_key": None,
              "auth_token": None, "concurrency": 4, "timeout": 30.0}
    return argparse.Namespace(**{**values, **kw})


def test_the_command_refuses_an_open_address_without_a_token():
    assert _proxy.run(_args("http://127.0.0.1:9", host="0.0.0.0")) == 2


def test_the_command_says_so_when_the_upstream_is_not_there():
    assert _proxy.run(_args("http://127.0.0.1:9")) == 1


def test_the_command_serves_until_sigterm(caplog):
    fake = FakeServer()
    args = _args(fake.root)
    seen = {}

    def drive():
        url = f"http://127.0.0.1:{args.port}/v1/models"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                seen["models"] = httpx.get(url, timeout=1).status_code
                break
            except httpx.HTTPError:
                time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=drive, daemon=True).start()
    try:
        with caplog.at_level("INFO", logger="oragon"):
            assert _proxy.run(args) == 0
    finally:
        fake.close()
    assert seen.get("models") == 200
    started = [r.getMessage() for r in caplog.records if "proxy on" in r.getMessage()]
    assert started and f"127.0.0.1:{args.port}/v1" in started[0] and fake.root in started[0]
