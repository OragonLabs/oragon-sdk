"""`oragon proxy`: the SDK's clean-up of any model server, for tools that are
not Python.

Serves an OpenAI-compatible API on this machine and forwards each request to
an upstream server (Ollama, LM Studio, vLLM, the Anthropic API, ...). The
replies come back in one shape whatever the upstream does: reasoning in one
field, tool calls the model wrote as text turned into real calls, empty
`tool_calls` removed, streamed tool calls sent whole, input that cannot fit
refused before it is sent, and failures as OpenAI-style errors that say
whether to retry. Point VS Code, opencode or Continue at
http://127.0.0.1:11500/v1.

    oragon proxy --upstream auto
    oragon proxy --upstream http://127.0.0.1:11434/v1 --model qwen2.5:1.5b

Requests run in a fixed number of slots; past it the proxy answers 429 with
Retry-After at once rather than queueing without a limit. Binding an
address other than this machine's needs --auth-token, so a model is never
left open to the network by accident.
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import itertools
import json
import math
import os
import signal
import socket
import threading
import time
import typing
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from ._logging import logger as _root_logger
from .local.errors import (
    ContextOverflowError,
    EngineBusyError,
    EngineTimeoutError,
    EngineUnauthorizedError,
    FeatureUnsupportedError,
    LocalEngineError,
    MalformedRequestError,
    ModelNotFoundError,
    RateLimitedError,
    ServerError,
    ServerNotRunningError,
)
from .local.tools import StreamThinkFilter, StreamToolParser

log = _root_logger.getChild("proxy")

DEFAULT_PORT = 11500
DEFAULT_CONCURRENCY = 16
#: The largest request body read, in bytes (a recording for speech to text
#: is the big case). Anything larger is refused with 413 before it is read.
MAX_BODY = 32 * 1024 * 1024
#: Seconds an idle kept-alive connection is held before it is closed.
_IDLE_SECONDS = 120
_REASONING_KEYS = ("reasoning", "reasoning_content", "thinking")


# --------------------------------------------------------------------------
# Errors in the OpenAI shape
# --------------------------------------------------------------------------


class _Reply(Exception):
    """A reply the proxy decided on itself (a refusal, a missing route)."""

    def __init__(self, status: int, message: str, kind: str, code: typing.Optional[str] = None,
                 retry_after: typing.Optional[float] = None):
        super().__init__(message)
        self.status, self.message, self.kind, self.code, self.retry_after = status, message, kind, code, retry_after


def _error_body(message: str, kind: str, code: typing.Optional[str]) -> typing.Dict[str, typing.Any]:
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def _as_reply(exc: BaseException) -> _Reply:
    """The HTTP reply for a failure, in OpenAI's error shape."""
    if isinstance(exc, _Reply):
        return exc
    message = str(exc)
    retry = getattr(exc, "retry_after", None)
    if isinstance(exc, ContextOverflowError):
        return _Reply(400, message, "invalid_request_error", "context_length_exceeded")
    if isinstance(exc, EngineBusyError):
        return _Reply(503, message, "server_error", "upstream_busy", retry if retry is not None else 1.0)
    if isinstance(exc, RateLimitedError):
        return _Reply(429, message, "rate_limit_exceeded", "rate_limit_exceeded", retry if retry is not None else 1.0)
    if isinstance(exc, EngineUnauthorizedError):
        return _Reply(502, message + " (the proxy's upstream key: start it with --api-key)",
                      "server_error", "upstream_unauthorized")
    if isinstance(exc, ModelNotFoundError):
        return _Reply(404, message, "invalid_request_error", "model_not_found")
    if isinstance(exc, FeatureUnsupportedError):
        return _Reply(400, message, "invalid_request_error", "unsupported")
    if isinstance(exc, MalformedRequestError):
        return _Reply(400, message, "invalid_request_error", None)
    if isinstance(exc, ServerNotRunningError):
        return _Reply(502, message, "server_error", "upstream_unreachable", 1.0)
    if isinstance(exc, EngineTimeoutError):
        return _Reply(504, message, "server_error", "upstream_timeout")
    if isinstance(exc, ServerError):
        return _Reply(502, message, "server_error", "upstream_error")
    if isinstance(exc, LocalEngineError):
        status = getattr(exc, "status_code", None)
        return _Reply(status if isinstance(status, int) and 400 <= status < 600 else 500,
                      message, "server_error", getattr(exc, "error_code", None))
    log.exception("the proxy failed on a request")
    return _Reply(500, "the proxy failed on this request; see its log", "server_error", None)


# --------------------------------------------------------------------------
# Replies in one shape
# --------------------------------------------------------------------------


def _tools_for_recovery(body: typing.Mapping[str, typing.Any]) -> typing.Optional[typing.List[typing.Any]]:
    tools = body.get("tools")
    if not isinstance(tools, list) or not tools or body.get("tool_choice") == "none":
        return None
    return tools


def normalise_message(
    message: typing.Mapping[str, typing.Any], fields: typing.Sequence[str], tools: typing.Any
) -> typing.Tuple[typing.Dict[str, typing.Any], bool]:
    """(message, has_calls): one reply message in the one shape."""
    from .remote import _wire

    reasoning, answer = _wire.take_reasoning(message, fields)
    content, calls, recovered = _wire.normalize_tool_calls(answer, message.get("tool_calls"), tools)
    if recovered:
        log.debug("recovered %d tool call(s) written as text", len(calls))
    out = {k: v for k, v in message.items() if k not in ("content", "tool_calls", *_REASONING_KEYS)}
    out["role"] = "assistant"
    out["content"] = content if (content or not calls) else None
    if calls:
        out["tool_calls"] = calls
    if reasoning:
        out["reasoning"] = out["reasoning_content"] = reasoning
    return out, bool(calls)


def normalise_completion(body: typing.Any, fields: typing.Sequence[str], tools: typing.Any) -> typing.Dict[str, typing.Any]:
    """An upstream chat completion with every choice in the one shape."""
    if not isinstance(body, dict) or not isinstance(body.get("choices"), list):
        raise ServerError(body="the upstream server answered without a choice")
    choices = []
    for choice in body["choices"]:
        if not isinstance(choice, dict):
            continue
        raw = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        message, has_calls = normalise_message(raw, fields, tools)
        choices.append({**choice, "message": message,
                        "finish_reason": "tool_calls" if has_calls else choice.get("finish_reason")})
    return {**body, "choices": choices}


class _StreamShaper:
    """Turns upstream stream chunks into chunks in the one shape.

    Text passes through as it comes, without `<think>` spans (they go to the
    reasoning fields) and without `<tool_call>` spans. Tool-call pieces are
    put together and sent whole at the end. With tools declared, an answer
    that starts like JSON is held to the end, since it may be a call the
    model wrote as text; if it is, it is sent as a call instead.
    """

    def __init__(self, fields: typing.Sequence[str], tools: typing.Any, want_usage: bool):
        self.fields, self.tools, self.want_usage = fields, tools, want_usage
        self.think = StreamThinkFilter()
        self.tool_text = StreamToolParser() if tools else None
        self.calls: typing.Dict[int, typing.Dict[str, typing.Any]] = {}
        self.finish: typing.Optional[str] = None
        self.usage: typing.Optional[typing.Dict[str, typing.Any]] = None
        self.head: typing.Dict[str, typing.Any] = {
            "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk", "created": int(time.time()),
        }
        self._reasoning_sent = 0
        # None: not decided yet (only whitespace so far); True: holding text
        # that may be a call; False: streaming text as it comes.
        self._holding: typing.Optional[bool] = None if tools else False
        self._held: typing.List[str] = []

    def _chunk(self, delta: typing.Dict[str, typing.Any], finish: typing.Optional[str] = None,
               index: int = 0) -> typing.Dict[str, typing.Any]:
        return {**self.head, "choices": [{"index": index, "delta": delta, "finish_reason": finish}]}

    def _visible(self, text: str) -> str:
        if self.tool_text is not None:
            text = self.tool_text.push(text)
        if self._holding is None:
            self._held.append(text)
            lead = "".join(self._held).lstrip()
            if not lead:
                return ""
            self._holding = lead[0] in "{[`"
            if self._holding:
                return ""
            text, self._held = "".join(self._held), []
            return text
        if self._holding:
            self._held.append(text)
            return ""
        return text

    def feed(self, event: typing.Mapping[str, typing.Any]) -> typing.Iterator[typing.Dict[str, typing.Any]]:
        for key in ("id", "model", "created", "system_fingerprint"):
            if event.get(key) is not None:
                self.head[key] = event[key]
        if isinstance(event.get("usage"), dict):
            self.usage = event["usage"]
        choices = event.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return
        choice = choices[0]
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        if choice.get("finish_reason"):
            self.finish = choice["finish_reason"]
        out: typing.Dict[str, typing.Any] = {}
        if isinstance(delta.get("role"), str):
            out["role"] = delta["role"]
        reasoning = ""
        for field in self.fields:
            piece = delta.get(field)
            if isinstance(piece, str) and piece:
                reasoning = piece
                break
        for raw in delta.get("tool_calls") or []:
            if not isinstance(raw, dict):
                continue
            index = raw.get("index") if isinstance(raw.get("index"), int) else len(self.calls)
            slot = self.calls.setdefault(index, {"function": {"name": "", "arguments": ""}})
            if isinstance(raw.get("id"), str) and raw["id"]:
                slot["id"] = raw["id"]
            fn = raw.get("function") if isinstance(raw.get("function"), dict) else {}
            if isinstance(fn.get("name"), str) and fn["name"]:
                slot["function"]["name"] = fn["name"]
            if isinstance(fn.get("arguments"), str):
                slot["function"]["arguments"] += fn["arguments"]
            elif isinstance(fn.get("arguments"), dict):
                slot["function"]["arguments"] = json.dumps(fn["arguments"])
        text = delta.get("content")
        if isinstance(text, str) and text:
            visible = self.think.push(text)
            inline = self.think.withheld[self._reasoning_sent:]
            if inline:
                self._reasoning_sent = len(self.think.withheld)
                reasoning += inline
            visible = self._visible(visible)
            if visible:
                out["content"] = visible
        if reasoning:
            out["reasoning"] = out["reasoning_content"] = reasoning
        if out:
            yield self._chunk(out)

    def close(self) -> typing.Iterator[typing.Dict[str, typing.Any]]:
        from .remote import _wire

        tail = self.think.flush()
        inline = self.think.withheld[self._reasoning_sent:]
        if inline:
            # Reasoning cut off before its closing tag: still reasoning.
            yield self._chunk({"reasoning": inline, "reasoning_content": inline})
        if self.tool_text is not None:
            tail = self.tool_text.push(tail) + self.tool_text.flush()
        held = "".join(self._held) + tail if self._holding is not False else ""
        if self._holding is False and tail:
            yield self._chunk({"content": tail})
        _, answer = _wire.take_reasoning({"content": self.think.full}, ())
        content, calls, recovered = _wire.normalize_tool_calls(
            answer, [self.calls[k] for k in sorted(self.calls)], self.tools
        )
        if held.strip() and not (recovered and content is None):
            # Held in case it was a call written as text, and it was not.
            yield self._chunk({"content": held})
        if calls:
            yield self._chunk({"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]})
        yield self._chunk({}, "tool_calls" if calls else (self.finish or "stop"))
        if self.want_usage and self.usage is not None:
            yield {**self.head, "choices": [], "usage": self.usage}


# --------------------------------------------------------------------------
# The server
# --------------------------------------------------------------------------


class _State:
    """What every request handler shares."""

    def __init__(self, client: typing.Any, default_model: typing.Optional[str],
                 auth_token: typing.Optional[str], concurrency: int, api_key: typing.Optional[str]):
        self.client = client
        self.chat = client.chat
        self.transport = client._transport
        self.default_model = default_model
        self.auth_token = auth_token
        self.api_key = api_key
        self.concurrency = concurrency
        self.slots = threading.BoundedSemaphore(concurrency)


def is_loopback(host: str) -> bool:
    """Whether `host` is only reachable from this machine."""
    if host.lower() in ("localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _hostname(authority: str) -> str:
    """The host part of a Host header or an origin's authority: `[::1]:8` is `::1`."""
    authority = authority.strip()
    if authority.startswith("["):
        return authority[1:].split("]", 1)[0]
    if authority.count(":") == 1:
        return authority.split(":", 1)[0]
    return authority


class ProxyServer(ThreadingHTTPServer):
    """A threaded HTTP server with a cap on open connections.

    A connection past the cap is answered 429 and closed at once, so a flood
    of clients costs a refused socket each, never a thread each.
    """

    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address: typing.Tuple[str, int], state: _State, max_connections: int):
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        self.state = state
        self._connections = threading.BoundedSemaphore(max_connections)
        super().__init__(address, _Handler)

    def process_request(self, request: typing.Any, client_address: typing.Any) -> None:
        if not self._connections.acquire(blocking=False):
            body = json.dumps(_error_body("the proxy has too many open connections; retry shortly",
                                          "server_error", "proxy_busy")).encode()
            try:
                request.sendall(
                    b"HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 1\r\n"
                    b"Connection: close\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
                )
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request: typing.Any, client_address: typing.Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = _IDLE_SECONDS
    server: ProxyServer

    def log_message(self, fmt: str, *args: typing.Any) -> None:
        log.debug("%s %s", self.address_string(), fmt % args)

    # -- writing ---------------------------------------------------------

    def _send_json(self, status: int, body: typing.Any, headers: typing.Optional[typing.Dict[str, str]] = None) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        if self.close_connection:
            # Say so: a client that keeps the connection for its next request
            # would otherwise send it into a socket this side has closed.
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _send_error_reply(self, reply: _Reply) -> None:
        headers = {}
        if reply.retry_after is not None:
            headers["Retry-After"] = str(max(1, math.ceil(reply.retry_after)))
        self._send_json(reply.status, _error_body(reply.message, reply.kind, reply.code), headers)

    # -- routing ---------------------------------------------------------

    def do_GET(self) -> None:
        self._route("GET")

    def do_POST(self) -> None:
        self._route("POST")

    def _route(self, method: str) -> None:
        state = self.server.state
        path = self.path.split("?", 1)[0].rstrip("/")
        if path.startswith("/v1/"):
            path = path[3:]
        raw = b""
        try:
            self._check_caller(state)
            self._authorise(state)
            if method == "POST":
                raw = self._body()
            if not state.slots.acquire(blocking=False):
                raise _Reply(429, f"the proxy is running its limit of {state.concurrency} requests; retry shortly",
                             "rate_limit_exceeded", "proxy_busy", 1.0)
        except _Reply as reply:
            if method == "POST" and not raw:
                self._drain()
            self.close_connection = True
            return self._send_error_reply(reply)
        try:
            if method == "GET" and path == "/models":
                return self._models(state)
            if method == "POST" and path == "/chat/completions":
                return self._chat(state, raw)
            if method == "POST" and path == "/embeddings":
                return self._forward(state, "/embeddings", raw, "embeddings")
            if method == "POST" and path == "/audio/transcriptions":
                return self._forward(state, "/audio/transcriptions", raw, "transcription")
            if method == "POST" and path == "/audio/speech":
                return self._forward(state, "/audio/speech", raw, "speech_out")
            raise _Reply(404, f"no route {method} {self.path}; the proxy serves /v1/models, /v1/chat/completions, "
                         "/v1/embeddings, /v1/audio/transcriptions and /v1/audio/speech", "invalid_request_error", "not_found")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            self._send_error_reply(_as_reply(exc))
        finally:
            state.slots.release()

    def _drain(self) -> None:
        """Read a refused request's body before answering. Closing a socket
        with unread data resets it on Linux, and the client then never sees
        the answer (a 401 reads as "server disconnected")."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if 0 < length <= MAX_BODY:
            try:
                self.rfile.read(length)
            except OSError:
                pass

    def _check_caller(self, state: _State) -> None:
        # Without a token, loopback is the only guard, and a browser can cross
        # it: a page's form post reaches 127.0.0.1, and a DNS-rebound name
        # reaches it as the page's own origin. Both carry headers a local tool
        # never sends (a foreign Host, a foreign Origin, Sec-Fetch-Site:
        # cross-site), so refuse those. With a token, a browser cannot send
        # it without a CORS preflight the proxy never answers.
        if state.auth_token:
            return
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if ((host is not None and not is_loopback(_hostname(host)))
                or (origin is not None and not is_loopback(_hostname(origin.split("://", 1)[-1])))
                or (self.headers.get("Sec-Fetch-Site") or "").lower() == "cross-site"):
            raise _Reply(403, "the proxy without a token answers only programs on this machine, not web pages "
                         "or other host names; start it with --auth-token to accept those",
                         "invalid_request_error", "forbidden")

    def _authorise(self, state: _State) -> None:
        if not state.auth_token:
            return
        given = self.headers.get("Authorization") or ""
        token = given[7:].strip() if given[:7].lower() == "bearer " else ""
        if not hmac.compare_digest(token.encode(), state.auth_token.encode()):
            raise _Reply(401, "missing or wrong token: send Authorization: Bearer <the proxy's --auth-token>",
                         "invalid_request_error", "invalid_api_key")

    def _body(self) -> bytes:
        length = self.headers.get("Content-Length")
        if length is None:
            raise _Reply(411, "send a Content-Length header", "invalid_request_error", None)
        try:
            size = int(length)
        except ValueError:
            raise _Reply(400, "Content-Length is not a number", "invalid_request_error", None) from None
        if size < 0 or size > MAX_BODY:
            raise _Reply(413, f"the request is larger than the proxy accepts ({MAX_BODY} bytes)",
                         "invalid_request_error", None)
        return self.rfile.read(size)

    # -- routes ----------------------------------------------------------

    def _models(self, state: _State) -> None:
        server = state.transport.server
        try:
            body = state.transport.get_json("/models")
            data = body.get("data") if isinstance(body, dict) else None
            ids = [m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)] if isinstance(data, list) else []
        except LocalEngineError as exc:
            log.debug("could not list the upstream's models: %s", exc)
            ids = list(server.models)
        if state.default_model and state.default_model not in ids:
            ids.insert(0, state.default_model)
        self._send_json(200, {"object": "list", "data": [
            {"id": name, "object": "model", "created": 0, "owned_by": server.runtime} for name in ids
        ]})

    def _chat(self, state: _State, raw: bytes) -> None:
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            raise _Reply(400, "the request body is not JSON", "invalid_request_error", None) from None
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            raise _Reply(400, "the request needs a non-empty 'messages' list", "invalid_request_error", None)
        chat = state.chat
        model = body.get("model") if isinstance(body.get("model"), str) and body.get("model") else None
        model = chat._model(model or state.default_model)
        stream = body.get("stream") is True
        payload = {k: v for k, v in body.items() if k != "stream"}
        payload["model"] = model
        tools = _tools_for_recovery(body)
        caps = chat.capabilities(model)
        # Refused here, before a token is spent, rather than cut upstream.
        chat._guard_length(payload, caps, "error", payload.get("tools"))
        fields = chat.server.profile.reasoning_fields
        if not stream:
            reply = chat._post_chat(payload, model)
            return self._send_json(200, normalise_completion(reply, fields, tools))
        options = payload.get("stream_options")
        want_usage = isinstance(options, dict) and options.get("include_usage") is True
        if chat.server.profile.supports("stream_usage") is False:
            payload.pop("stream_options", None)
        payload["stream"] = True
        events = chat._chat_events(payload, model)
        try:
            # The first event is read before anything is written, so a busy
            # or failing upstream is a plain HTTP error, not a broken stream.
            first = next(iter(events), None)
            self._stream(events, first, _StreamShaper(fields, tools, want_usage))
        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()

    def _stream(self, events: typing.Iterator[typing.Dict[str, typing.Any]], first: typing.Any,
                shaper: _StreamShaper) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(chunk: typing.Any) -> None:
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

        try:
            for event in itertools.chain([first] if first is not None else [], events):
                for chunk in shaper.feed(event):
                    send(chunk)
            for chunk in shaper.close():
                send(chunk)
        except LocalEngineError as exc:
            reply = _as_reply(exc)
            send(_error_body(reply.message, reply.kind, reply.code))
            return
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _forward(self, state: _State, path: str, raw: bytes, feature: str) -> None:
        """Pass a request through to the upstream as it is."""
        from .remote._transport import auth_headers, error_for_reply

        transport = state.transport
        server = transport.server
        if server.profile.supports(feature) is False:
            raise _Reply(404, f"{server.name} does not serve {path[1:]}", "invalid_request_error", "unsupported")
        headers = auth_headers(state.api_key, server.profile.api_style)
        headers["Content-Type"] = self.headers.get("Content-Type") or "application/json"
        try:
            reply = transport._client.post(transport._url(path), content=raw, headers=headers)
        except httpx.ConnectError as exc:
            raise ServerNotRunningError(body=f"could not connect to {server.base_url}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise EngineTimeoutError(body=f"{server.name} did not answer in time: {exc}") from exc
        if reply.status_code >= 400:
            raise error_for_reply(reply, server, None)
        self.send_response(reply.status_code)
        self.send_header("Content-Type", reply.headers.get("content-type") or "application/json")
        self.send_header("Content-Length", str(len(reply.content)))
        self.end_headers()
        self.wfile.write(reply.content)


# --------------------------------------------------------------------------
# Starting and stopping
# --------------------------------------------------------------------------


def make_server(
    upstream: str,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    model: typing.Optional[str] = None,
    auth_token: typing.Optional[str] = None,
    api_key: typing.Optional[str] = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout: float = 600.0,
) -> ProxyServer:
    """A proxy bound and ready to `serve_forever()`; the upstream is found
    first, so a wrong address fails here with the SDK's typed error."""
    if not is_loopback(host) and not auth_token:
        raise ValueError(
            f"{host} is reachable from other machines: pass --auth-token (or set "
            "ORAGON_PROXY_AUTH_TOKEN) so the proxy checks a token, or bind 127.0.0.1"
        )
    if concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    from .client import Oragon

    client = Oragon(base_url=upstream, model=model, api_key=api_key, timeout=timeout)
    # Busy upstreams are answered at once with Retry-After; the tool on the
    # other side decides whether to wait, and no slot is held sleeping.
    client._transport._retries = 0
    _ = client._transport.server  # find the upstream now, not on the first request
    state = _State(client, model, auth_token, concurrency, api_key)
    return ProxyServer((host, port), state, max_connections=concurrency * 4 + 16)


def add_parser(subparsers: typing.Any) -> argparse.ArgumentParser:
    """Add `proxy` to the CLI's subcommands."""
    parser = subparsers.add_parser(
        "proxy",
        help="serve any model server through the SDK's clean-up, as an OpenAI-compatible API",
        description="Serve an OpenAI-compatible API on this machine that forwards to another server and "
        "returns its replies in one shape: reasoning in one field, tool calls recovered from text, input "
        "that cannot fit refused, typed errors with Retry-After.",
    )
    parser.add_argument("--upstream", default="auto",
                        help="the server to forward to, such as http://127.0.0.1:11434/v1, or 'auto' to find "
                        "one running on this machine (default: auto)")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port to listen on (default: {DEFAULT_PORT})")
    parser.add_argument("--model", default=None,
                        help="the model for requests that name none (default: the first the upstream lists)")
    parser.add_argument("--api-key", default=os.environ.get("ORAGON_PROXY_API_KEY"),
                        help="the upstream's API key (default: $ORAGON_PROXY_API_KEY)")
    parser.add_argument("--auth-token", default=os.environ.get("ORAGON_PROXY_AUTH_TOKEN"),
                        help="a token clients must send as 'Authorization: Bearer ...'; required off "
                        "this machine (default: $ORAGON_PROXY_AUTH_TOKEN)")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help=f"requests handled at once; more are answered 429 (default: {DEFAULT_CONCURRENCY})")
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="seconds to wait for the upstream's answer (default: 600)")
    parser.set_defaults(handler=run)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run `oragon proxy` until Ctrl-C or SIGTERM. 0 on a clean stop, 1 when
    the upstream cannot be used or the address cannot be bound, 2 when the
    arguments are wrong."""
    try:
        httpd = make_server(
            args.upstream, host=args.host, port=args.port, model=args.model, auth_token=args.auth_token,
            api_key=args.api_key, concurrency=args.concurrency, timeout=args.timeout,
        )
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    except LocalEngineError as exc:
        log.error("%s", exc)
        return 1
    except OSError as exc:
        log.error("could not listen on %s:%s: %s", args.host, args.port, exc)
        return 1
    upstream = httpd.state.transport.server
    host, port = httpd.server_address[0], httpd.server_address[1]
    shown = f"[{host}]" if ":" in str(host) else host
    log.info("proxy on http://%s:%d/v1 -> %s at %s (%d requests at once%s)", shown, port, upstream.name,
             upstream.base_url, httpd.state.concurrency, ", token required" if httpd.state.auth_token else "")

    def stop(signum: int, frame: typing.Any) -> None:
        # shutdown() waits for serve_forever to return, so it cannot run on
        # the thread serving; a short-lived thread asks for it.
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
    try:
        httpd.serve_forever(poll_interval=0.5)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        httpd.server_close()
        httpd.state.client.close()
        log.info("proxy stopped")
    return 0
